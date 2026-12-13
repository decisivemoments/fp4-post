# qat_distill.py
# QAT Distillation: bf16 teacher → fp4 student (Metis)
# Loss = KL(teacher || student) on teacher-generated responses

import os
import sys
import json
import copy
import re
import time
import tempfile
import math
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from types import MethodType
from typing import Optional
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    get_cosine_schedule_with_warmup,
)
from trl import (
    DatasetMixtureConfig,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_dataset,
)
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from Metis.Metis import BitLinear
from rollout_cuda_graph import generate_with_cuda_graph
from grpo import (   # 复用 grpo.py 里已有的工具函数
    MetisArgs,
    refresh_metis_weight_versions,
    replace_model_with_metis,
    print_and_save_args,
)

logger = get_logger(__name__)


def use_fp32_zero2_norm(engine, compare):
    """Keep ZeRO-2's gradient partitioning and calculate its L2 norm in FP32."""
    from deepspeed.runtime.zero.stage_1_and_2 import (
        DeepSpeedZeroOptimizer, dist, is_model_parallel_parameter,
    )

    zero_optimizer = engine.optimizer
    if not isinstance(zero_optimizer, DeepSpeedZeroOptimizer) or zero_optimizer.cpu_offload:
        raise RuntimeError("The PPU norm diagnostic requires ZeRO-2 without CPU offload.")
    original = zero_optimizer.get_grad_norm_direct

    def fp32_grad_norm(self, gradients, params, norm_type=2):
        if norm_type != 2:
            raise ValueError("The PPU gradient norm supports L2 only.")
        norms = [
            torch.linalg.vector_norm(gradient.detach(), dtype=torch.float32)
            for gradient, param in zip(gradients, params)
            if not getattr(param, "ds_pipe_replicated", False)
            and (is_model_parallel_parameter(param) or self.model_parallel_rank == 0)
        ]
        total = torch.stack(norms).square().sum() if norms else torch.zeros((), device=self.device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.dp_process_group)
        self._model_parallel_all_reduce(tensor=total, op=dist.ReduceOp.SUM)
        total = total.sqrt()
        if compare:
            baseline = original(gradients, params, norm_type)
            if dist.get_rank() == 0:
                print(f"QAD ZeRO-2 norm original={baseline.item():.8g} fp32={total.item():.8g}", flush=True)
        if not torch.isfinite(total).item():
            raise FloatingPointError("Nonfinite QAD reduced gradients before the ZeRO-2 update.")
        return total

    zero_optimizer.get_grad_norm_direct = MethodType(fp32_grad_norm, zero_optimizer)


# ─────────────────────────────────────────────
# 参数定义
# ─────────────────────────────────────────────

@dataclass
class QATScriptArguments(ScriptArguments):
    # ── 蒸馏超参 ──────────────────────────────
    num_responses_per_prompt: int = field(
        default=1,
        metadata={"help": "每个 prompt 由 teacher 生成多少条 response 用于蒸馏。"}
    )
    kl_temperature: float = field(
        default=1.0,
        metadata={"help": "KL 蒸馏温度，越大分布越平滑。"}
    )
    max_new_tokens: int = field(
        default=1024,
        metadata={"help": "Teacher 生成 response 的最大 token 数。"}
    )
    max_prompt_length: int = field(
        default=512,
        metadata={"help": "Prompt 截断长度。"}
    )

    # ── 训练控制 ──────────────────────────────
    num_train_epochs: int = field(
        default=1,
        metadata={"help": "训练轮数。"}
    )
    max_steps: int = field(
        default=-1,
        metadata={"help": "最大 optimizer step 数；>0 时优先于 num_train_epochs 提前停止。"}
    )
    seed: int = field(default=42, metadata={'help': 'Training and teacher sampling seed.'})
    keep_teacher_on_device: bool = field(
        default=False, metadata={'help': 'Keep the frozen teacher on the device between batches.'}
    )
    per_device_train_batch_size: int = field(
        default=1,
        metadata={"help": "每卡 batch size（prompt 数）。"}
    )
    gradient_accumulation_steps: int = field(
        default=8,
        metadata={"help": "梯度累积步数。"}
    )
    learning_rate: float = field(
        default=1e-6,
        metadata={"help": "学习率。"}
    )
    warmup_ratio: float = field(
        default=0.05,
        metadata={"help": "Warmup 比例。"}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "梯度裁剪阈值。"}
    )

    # ── 保存 & 日志 ───────────────────────────
    output_dir: str = field(
        default="qat_distill_output",
        metadata={"help": "输出目录。"}
    )
    tensorboard_log_dir: Optional[str] = field(
        default=None,
        metadata={"help": "TensorBoard 日志目录；不传时使用 output_dir/runs。"}
    )
    require_tensorboard: bool = field(default=False, metadata={"help": "Fail early if TensorBoard cannot be imported."})
    teacher_cuda_graph: bool = field(default=False, metadata={"help": "Capture the BF16 teacher's single-token Qwen decode."})
    save_steps: int = field(
        default=100,
        metadata={"help": "每隔多少步保存一次 checkpoint。"}
    )
    checkpoint_steps: str = field(
        default='', metadata={'help': 'Comma-separated optimizer steps to save instead of a fixed interval.'}
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "每隔多少步打印一次 loss。"}
    )
    resume_from_checkpoint: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "QAT checkpoint to resume from. Use a checkpoint path, checkpoint-N, "
                "`latest`, `true`, or leave empty to start fresh."
            )
        },
    )

    # ── Metis ─────────────────────────────────
    use_metis: bool = field(
        default=True,
        metadata={"help": "是否对 student 启用 Metis fp4 替换。"}
    )
    metis_mode: str = field(
        default="mean",
        metadata={"help": "Metis activation residual mode. Supported by BitLinear: `mean` or `svd`."}
    )
    metis_enable_forward_svd: bool = field(
        default=True,
        metadata={"help": "Whether Metis decomposes weights into low-rank plus low-bit residual."}
    )
    metis_enable_activation_svd: bool = field(
        default=True,
        metadata={"help": "Whether Metis applies activation residual quantization. Disable for vanilla direct FP4."}
    )
    metis_enable_backward_svd: bool = field(
        default=True,
        metadata={"help": "Whether Metis applies low-rank/residual quantization to backward output gradients."}
    )
    metis_qdq_bf16_backward: bool = field(default=False)
    teacher_cache_dir: Optional[str] = field(default=None)
    teacher_cache_read_only: bool = field(default=False)
    teacher_cache_rescore_full_vocab: bool = field(default=False)
    teacher_cache_wait_seconds: int = field(default=900)
    teacher_cache_source_microbatch: int = field(default=0)
    teacher_cache_source_world_size: int = field(default=0)
    resume_source_accumulation: int = field(default=0)
    check_finite_updates: bool = field(default=False)
    diagnostic_updates: int = field(default=0)
    fp32_topk_kl: bool = field(default=False)
    metis_fp32_forward_qdq: bool = field(default=False)
    metis_fp32_backward_gemm: bool = field(default=False)
    metis_trace_nonfinite_backward: bool = field(default=False)
    metis_forward_svd_rank: int = field(
        default=64,
        metadata={"help": "Metis forward weight low-rank rank. Use 0 with forward SVD disabled for direct FP4."}
    )
    metis_activation_lowrank_svd: int = field(
        default=64,
        metadata={"help": "Metis activation low-rank rank used when activation residual quantization is enabled."}
    )
    metis_backward_lowrank_svd: int = field(
        default=64,
        metadata={"help": "Metis backward low-rank rank used when backward residual quantization is enabled."}
    )
    metis_cache_quantized_weight: bool = field(
        default=False,
        metadata={"help": "Cache dequantized weights until the parameter version changes."}
    )
    metis_compile_qdq: bool = field(
        default=False,
        metadata={"help": "Compile the fused NVFP4 quantize-dequantize function with torch.compile."}
    )
    print_args: bool = field(
        default=True,
        metadata={"help": "是否在训练开始时打印所有参数。"}
    )
    
    kl_top_k: int = field(
        default=100,
        metadata={"help": "KL loss 只计算 top-k logits，-1 表示全量计算"}
    )


# ─────────────────────────────────────────────
# 数据 collator
# ─────────────────────────────────────────────

class QATCollator:
    """
    把一个 batch 的 prompt dict 整理成 tokenized 输入。
    支持 conversational（list of messages）和纯文本两种格式。
    """

    def __init__(self, tokenizer, max_prompt_length: int):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length

    def __call__(self, examples: list[dict]) -> dict:
        # 取出原始 prompt 字段（兼容 "prompt" / "messages" 两种 key）
        prompts = []
        for ex in examples:
            if "prompt" in ex:
                prompts.append(ex["prompt"])
            elif "messages" in ex:
                prompts.append(ex["messages"])
            else:
                raise KeyError(f"样本中找不到 'prompt' 或 'messages' 字段，keys={list(ex.keys())}")

        # 判断是否为对话格式
        is_conv = isinstance(prompts[0], list)

        if is_conv and self.tokenizer.chat_template:
            encoded = self.tokenizer.apply_chat_template(
                prompts,
                add_generation_prompt=True,
                tokenize=True,
                padding=True,
                padding_side="left",
                truncation=True,
                max_length=self.max_prompt_length,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            if is_conv:
                prompts = [format_plain_prompt(messages) for messages in prompts]
            encoded = self.tokenizer(
                prompts,
                padding=True,
                padding_side="left",
                truncation=True,
                max_length=self.max_prompt_length,
                return_tensors="pt",
                add_special_tokens=not is_conv,
            )

        return {
            "input_ids":      encoded["input_ids"],       # (B, S_p)
            "attention_mask": encoded["attention_mask"],  # (B, S_p)
        }


def format_plain_prompt(messages):
    return "\n\n".join(message["content"] for message in messages)


QAT_RESUME_STATE_NAME = "qat_resume_state.json"
ACCELERATOR_STATE_DIRNAME = "accelerator_state"


def _checkpoint_step(path: str | os.PathLike) -> int:
    match = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(match.group(1)) if match else -1


def resolve_qat_resume_checkpoint(resume_from_checkpoint: Optional[str], output_dir: str) -> Optional[str]:
    if resume_from_checkpoint is None:
        return None

    value = str(resume_from_checkpoint).strip()
    if value == "" or value.lower() in {"false", "none", "null"}:
        return None

    if value.lower() in {"true", "latest"}:
        candidates = [
            p for p in Path(output_dir).glob("checkpoint-*")
            if p.is_dir() and _checkpoint_step(p) >= 0
        ]
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* directories found under {output_dir}")
        return str(max(candidates, key=_checkpoint_step))

    path = Path(value)
    if not path.is_absolute() and not path.exists():
        path = Path(output_dir) / value
    if not path.exists():
        raise FileNotFoundError(f"QAT resume checkpoint not found: {path}")
    return str(path)


def load_qat_model_weights(model: torch.nn.Module, checkpoint_dir: str, accelerator: Accelerator):
    checkpoint = Path(checkpoint_dir)
    safetensor_index = checkpoint / "model.safetensors.index.json"
    bin_index = checkpoint / "pytorch_model.bin.index.json"
    single_safetensor = checkpoint / "model.safetensors"
    single_bin = checkpoint / "pytorch_model.bin"

    def load_weight_file(path: Path):
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(path), device="cpu")
        return torch.load(str(path), map_location="cpu")

    if safetensor_index.exists() or bin_index.exists():
        index_path = safetensor_index if safetensor_index.exists() else bin_index
        with index_path.open() as f:
            weight_map = json.load(f)["weight_map"]
        for shard_name in sorted(set(weight_map.values())):
            state_dict = load_weight_file(checkpoint / shard_name)
            incompatible = model.load_state_dict(state_dict, strict=False)
            if incompatible.unexpected_keys and accelerator.is_main_process:
                accelerator.print(
                    f"⚠️ Unexpected keys while loading {shard_name}: "
                    f"{len(incompatible.unexpected_keys)}"
                )
            del state_dict
        return

    if single_safetensor.exists():
        state_dict = load_weight_file(single_safetensor)
    elif single_bin.exists():
        state_dict = load_weight_file(single_bin)
    else:
        raise FileNotFoundError(
            f"No model.safetensors/pytorch_model.bin checkpoint weights found in {checkpoint_dir}"
        )

    incompatible = model.load_state_dict(state_dict, strict=False)
    if accelerator.is_main_process and (incompatible.missing_keys or incompatible.unexpected_keys):
        accelerator.print(
            "⚠️ Loaded model-only QAT checkpoint with "
            f"{len(incompatible.missing_keys)} missing and "
            f"{len(incompatible.unexpected_keys)} unexpected keys."
        )


def save_qat_checkpoint(
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    save_path: str,
    global_step: int,
    epoch: int,
    next_batch_in_epoch: int,
):
    accelerator.print(f"💾 Saving checkpoint to {save_path}")
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.save_pretrained(
        save_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(save_path)

    accelerator.wait_for_everyone()
    accelerator.save_state(os.path.join(save_path, ACCELERATOR_STATE_DIRNAME))
    if accelerator.is_main_process:
        with open(os.path.join(save_path, QAT_RESUME_STATE_NAME), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "next_batch_in_epoch": next_batch_in_epoch,
                },
                f,
                indent=2,
            )
    accelerator.wait_for_everyone()


# ─────────────────────────────────────────────
# KL Loss
# ─────────────────────────────────────────────

def compute_kl_loss(
    student_logits: torch.Tensor,   # (B, S_r, V)
    teacher_logits: torch.Tensor,   # (B, S_r, V)
    response_mask:  torch.Tensor,   # (B, S_r)  1=有效 token，0=pad
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    KL(teacher || student)，只在 response 有效 token 上计算均值。

    KL(P||Q) = sum P * (log P - log Q)
    这里 P = teacher（软标签），Q = student（被训练方）。
    """
    T = temperature

    # 缩放后的 log softmax
    student_log_probs = F.log_softmax(student_logits / T, dim=-1)  # (B, S_r, V)
    teacher_probs     = F.softmax(teacher_logits / T, dim=-1)      # (B, S_r, V)

    # 逐 token KL：sum over vocab
    kl_per_token = (teacher_probs * (teacher_probs.log() - student_log_probs)).sum(dim=-1)  # (B, S_r)

    # 只在有效 token 上平均
    masked_kl = (kl_per_token * response_mask).sum() / response_mask.sum().clamp(min=1)

    # 温度补偿（标准蒸馏做法）
    return masked_kl * (T ** 2)

class ChunkedFullVocabularyKL(torch.autograd.Function):
    """Exact masked KL with FP32 probability math and bounded softmax temporaries."""

    chunk_size = 512

    @staticmethod
    def forward(ctx, student, teacher, mask, temperature):
        ctx.save_for_backward(student, teacher, mask)
        ctx.temperature = temperature
        total = torch.zeros((), dtype=torch.float32, device=student.device)
        for sample in range(student.shape[0]):
            for start in range(0, student.shape[1], ChunkedFullVocabularyKL.chunk_size):
                part = slice(start, start + ChunkedFullVocabularyKL.chunk_size)
                p = F.log_softmax(teacher[sample, part].float() / temperature, dim=-1)
                q = F.log_softmax(student[sample, part].float() / temperature, dim=-1)
                per_token = (p.exp() * (p - q)).sum(dim=-1)
                total += torch.where(mask[sample, part].bool(), per_token, 0).sum()
        return total * (temperature ** 2) / mask.sum().clamp_min(1)

    @staticmethod
    def backward(ctx, grad_output):
        student, teacher, mask = ctx.saved_tensors
        temperature = ctx.temperature
        scale = grad_output.float() * temperature / mask.sum().clamp_min(1)
        gradient = torch.empty_like(student, memory_format=torch.contiguous_format)
        for sample in range(student.shape[0]):
            for start in range(0, student.shape[1], ChunkedFullVocabularyKL.chunk_size):
                part = slice(start, start + ChunkedFullVocabularyKL.chunk_size)
                p = F.softmax(teacher[sample, part].float() / temperature, dim=-1)
                q = F.softmax(student[sample, part].float() / temperature, dim=-1)
                values = torch.where(mask[sample, part, None].bool(), q - p, 0)
                gradient[sample, part] = values * scale
        return gradient, None, None, None


def compute_kl_loss_topk(
    student_logits: torch.Tensor,         # (B, S_r, V)
    teacher_topk_logits: torch.Tensor,    # (B, S_r, K) - 已经是 logits
    teacher_topk_indices: torch.Tensor,   # (B, S_r, K)
    response_mask: torch.Tensor,          # (B, S_r)
    temperature: float = 1.0,
    fp32: bool = False,
) -> torch.Tensor:
    """
    使用预计算的 top-k logits 计算 KL 散度
    """
    T = temperature
    if fp32:
        valid = response_mask.bool().unsqueeze(-1)
        teacher_masked = torch.where(valid, teacher_topk_logits.float(), 0.0)
        student_topk = torch.gather(student_logits, dim=-1, index=teacher_topk_indices)
        student_masked = torch.where(valid, student_topk.float(), 0.0)
        teacher_logp = F.log_softmax(teacher_masked / T, dim=-1)
        student_logp = F.log_softmax(student_masked / T, dim=-1)
        per_token = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)
        return (per_token * response_mask).sum() / response_mask.sum().clamp(min=1) * (T ** 2)
    B, S_r, K = teacher_topk_logits.shape
    
    # 1. Teacher top-k 的概率分布
    teacher_topk_probs = F.softmax(teacher_topk_logits / T, dim=-1)  # (B, S_r, K)
    
    # 2. 从 student 的全量 logits 中提取对应的 top-k 位置
    student_topk_logits = torch.gather(
        student_logits,
        dim=-1,
        index=teacher_topk_indices
    ) / T  # (B, S_r, K)
    
    # 3. Student 在 top-k 上的 log softmax（近似）
    student_topk_log_probs = F.log_softmax(student_topk_logits, dim=-1)
    teacher_topk_log_probs = teacher_topk_probs.log()
    
    # 4. KL(teacher || student)
    kl_per_token = (teacher_topk_probs * (teacher_topk_log_probs - student_topk_log_probs)).sum(dim=-1)
    
    masked_kl = (kl_per_token * response_mask).sum() / response_mask.sum().clamp(min=1)
    return masked_kl * (T ** 2)




# ─────────────────────────────────────────────
# Teacher 生成
# ─────────────────────────────────────────────

@torch.no_grad()
def teacher_generate(
    teacher_model,
    input_ids:      torch.Tensor,   # (B, S_p)
    attention_mask: torch.Tensor,   # (B, S_p)
    num_responses:  int,
    generation_config: GenerationConfig,
    graph_stats: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    用 teacher 对每个 prompt 生成 num_responses 条 response。

    返回：
        prompt_ids_rep   (B*N, S_p)   重复后的 prompt
        response_ids     (B*N, S_r)   生成的 response token
        response_mask    (B*N, S_r)   有效 token mask（EOS 之后置 0）
    """
    B, S_p = input_ids.shape
    N = num_responses
    
    # 把每个 prompt 重复 N 次
    input_ids_rep      = input_ids.repeat_interleave(N, dim=0)       # (B*N, S_p)
    attention_mask_rep = attention_mask.repeat_interleave(N, dim=0)  # (B*N, S_p)

    generate_kwargs = dict(
        input_ids=input_ids_rep,
        attention_mask=attention_mask_rep,
        generation_config=generation_config,
        return_dict_in_generate=False,   # 只要 sequences Tensor
    )
    if graph_stats is not None and not graph_stats["disabled"]:
        rng_state = torch.cuda.get_rng_state(input_ids.device)
        try:
            output = generate_with_cuda_graph(
                teacher_model, teacher_model.generate, graph_stats=graph_stats, **generate_kwargs
            )
        except (RuntimeError, NotImplementedError) as error:
            graph_stats["disabled"] = True
            graph_stats["failure"] = f"{type(error).__name__}: {error}"
        if graph_stats["disabled"]:
            torch.cuda.set_rng_state(rng_state, input_ids.device)
            output = teacher_model.generate(**generate_kwargs)
    else:
        output = teacher_model.generate(**generate_kwargs)

    response_ids_full = output[:, S_p:]   # (B*N, S_r)

    # 构造 response mask：EOS 之后（含 EOS）全部有效，EOS 之后置 0
    eos_token_id = generation_config.eos_token_id
    if isinstance(eos_token_id, list):
        is_eos = torch.zeros_like(response_ids_full, dtype=torch.bool)
        for eid in eos_token_id:
            is_eos |= (response_ids_full == eid)
    else:
        is_eos = (response_ids_full == eos_token_id)

    S_r = response_ids_full.size(1)
    eos_idx = torch.full((B * N,), S_r, dtype=torch.long, device=response_ids_full.device)
    has_eos = is_eos.any(dim=1)
    eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]

    seq_idx = torch.arange(S_r, device=response_ids_full.device).unsqueeze(0)  # (1, S_r)
    response_mask = (seq_idx <= eos_idx.unsqueeze(1)).long()                    # (B*N, S_r)

    return input_ids_rep, response_ids_full, response_mask


# ─────────────────────────────────────────────
# 主训练逻辑
# ─────────────────────────────────────────────

def main(args: QATScriptArguments, model_args: ModelConfig, dataset_args: DatasetMixtureConfig):

    if args.require_tensorboard and SummaryWriter is None:
        raise RuntimeError("TensorBoard is required for this run. Install it in the experiment environment.")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="bf16",
        step_scheduler_with_optimizer=False,
    )
    accumulation = args.gradient_accumulation_steps
    checkpoint_steps = {int(step) for step in args.checkpoint_steps.split(',')} if args.checkpoint_steps else set()
    if any(step <= 0 for step in checkpoint_steps) or (not checkpoint_steps and args.save_steps <= 0):
        raise ValueError('QAT checkpoint steps and save interval must be positive.')
    set_seed(args.seed)
    rescore_cached = args.teacher_cache_rescore_full_vocab
    if rescore_cached and (not args.teacher_cache_dir or args.kl_top_k > 0):
        raise ValueError("Full-vocabulary rescoring requires a teacher cache and nonpositive kl_top_k.")
    if args.teacher_cache_dir and args.kl_top_k <= 0 and not rescore_cached:
        raise ValueError("The shared teacher cache requires a positive kl_top_k.")
    if args.teacher_cache_read_only and (not args.teacher_cache_dir or args.teacher_cache_wait_seconds <= 0):
        raise ValueError("A read-only teacher cache needs a directory and a positive wait timeout.")
    microbatch = args.per_device_train_batch_size
    source_microbatch = args.teacher_cache_source_microbatch or microbatch
    source_world_size = args.teacher_cache_source_world_size or accelerator.num_processes
    if args.teacher_cache_source_world_size < 0 or (
        source_world_size != accelerator.num_processes and not args.teacher_cache_read_only
    ):
        raise ValueError("Changing a teacher cache's source world size requires a read-only cache.")
    if source_microbatch != microbatch and (
        not args.teacher_cache_read_only or microbatch < 1 or source_microbatch % microbatch
    ):
        raise ValueError("Splitting a teacher cache requires a read-only directory and divisible microbatches.")
    if args.diagnostic_updates < 0 or (args.diagnostic_updates and not args.check_finite_updates):
        raise ValueError("Diagnostic updates require finite checks and a nonnegative step limit.")

    if accumulation < 1 or args.per_device_train_batch_size < 1:
        raise ValueError("QAT batch size and gradient accumulation must be positive.")

    os.makedirs(args.output_dir, exist_ok=True)
    resume_checkpoint = resolve_qat_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    resume_has_accelerator_state = False
    resume_state = {}
    if resume_checkpoint is not None:
        resume_state_path = os.path.join(resume_checkpoint, QAT_RESUME_STATE_NAME)
        accelerator_state_path = os.path.join(resume_checkpoint, ACCELERATOR_STATE_DIRNAME)
        resume_has_accelerator_state = os.path.isdir(accelerator_state_path)
        if os.path.exists(resume_state_path):
            with open(resume_state_path, encoding="utf-8") as f:
                resume_state = json.load(f)
        accelerator.print(
            f"🔁 Resuming QAT from {resume_checkpoint} "
            f"({'full accelerator state' if resume_has_accelerator_state else 'model weights only'})"
        )

    if args.print_args and accelerator.is_main_process:
        print_and_save_args(args, "QAT Script Arguments", args.output_dir)
        print_and_save_args(model_args, "Model Arguments", args.output_dir)

    # ── Tokenizer ─────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
    )
    tokenizer.padding_side = "left" 
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── 加载 bf16 teacher（frozen） ────────────
    teacher_model = None
    teacher_graph_stats = None
    if args.teacher_cache_read_only:
        accelerator.print(f"Teacher cache read-only: {args.teacher_cache_dir}")
    if not args.teacher_cache_read_only or rescore_cached:
        accelerator.print("📦 Loading teacher model (bf16, frozen)...")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=model_args.trust_remote_code,
            attn_implementation=model_args.attn_implementation,
            device_map="cpu",
        )
        teacher_model.eval()
        if args.teacher_cuda_graph and not args.teacher_cache_read_only:
            if teacher_model.config.model_type not in {"qwen2", "qwen3"} or accelerator.device.type != "cuda":
                raise ValueError("Teacher CUDA Graph requires a Qwen2 or Qwen3 teacher on a CUDA-compatible device.")
            teacher_graph_stats = {"replays": 0, "disabled": False, "failure": None}
        accelerator.print(f"Teacher CUDA Graph={args.teacher_cuda_graph}")
        if args.keep_teacher_on_device:
            teacher_model.to(accelerator.device)
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    # ── 加载 fp4 student（Metis） ──────────────
    accelerator.print("📦 Loading student model (fp4 via Metis)...")
    student_model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
    )
    if args.use_metis:
        accelerator.print("🔧 Replacing student layers with Metis BitLinear (fp4)...")
        metis_args = MetisArgs(
            metis_mode=args.metis_mode,
            enable_forward_svd=args.metis_enable_forward_svd,
            enable_activation_svd=args.metis_enable_activation_svd,
            enable_backward_svd=args.metis_enable_backward_svd,
            forward_svd_rank=args.metis_forward_svd_rank,
            activation_lowrank_svd=args.metis_activation_lowrank_svd,
            backward_lowrank_svd=args.metis_backward_lowrank_svd,
            cache_quantized_weight=args.metis_cache_quantized_weight,
            compile_qdq=args.metis_compile_qdq,
        )
        if args.metis_qdq_bf16_backward and args.metis_enable_backward_svd:
            raise ValueError("BF16 backward and backward residual quantization are mutually exclusive.")
        metis_args.qdq_bf16_backward = args.metis_qdq_bf16_backward
        metis_args.fp32_forward_qdq = args.metis_fp32_forward_qdq
        metis_args.fp32_backward_gemm = args.metis_fp32_backward_gemm
        metis_args.trace_nonfinite_backward = args.metis_trace_nonfinite_backward
        student_model = replace_model_with_metis(student_model, metis_args)

    if resume_checkpoint is not None and not resume_has_accelerator_state:
        accelerator.print(
            "⚠️ This checkpoint has no accelerator_state; loading model weights only. "
            "Optimizer, scheduler, dataloader position, and RNG state will not be exactly restored."
        )
        load_qat_model_weights(student_model, resume_checkpoint, accelerator)

    student_model.gradient_checkpointing_enable()
    
    # ── Generation config ─────────────────────
    generation_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # ── 数据集 ────────────────────────────────
    accelerator.print("📂 Loading dataset...")
    if dataset_args.datasets:
        dataset = get_dataset(dataset_args)
    elif args.dataset_name:
        dataset = load_dataset(args.dataset_name, name=args.dataset_config)
    else:
        raise ValueError("必须提供 datasets 或 dataset_name。")

    train_dataset = dataset[args.dataset_train_split]

    collator = QATCollator(tokenizer, max_prompt_length=args.max_prompt_length)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed) if args.teacher_cache_dir else None,
        collate_fn=collator,
        drop_last=True,
    )

    # ── Optimizer & Scheduler ─────────────────
    optimizer = torch.optim.AdamW(
        student_model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    
    if accelerator.is_main_process and SummaryWriter is not None:
        writer = SummaryWriter(log_dir=args.tensorboard_log_dir or f"{args.output_dir}/runs")
    else:
        writer = None
        if accelerator.is_main_process:
            accelerator.print("TensorBoard unavailable. QAT progress is recorded in the training log.")

    # Accelerate shards whole microbatches across ranks. Use only complete
    # global accumulation windows so the last update has the same batch size.
    global_batch_size = accelerator.num_processes * args.per_device_train_batch_size * accumulation
    steps_per_epoch = len(train_dataset) // global_batch_size
    if steps_per_epoch == 0:
        raise ValueError(f"QAT needs at least {global_batch_size} prompts for one complete optimizer update.")
    batches_per_epoch = steps_per_epoch * accumulation
    total_steps = steps_per_epoch * args.num_train_epochs
    if args.max_steps and args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Accelerate 准备 ───────────────────────

    monitored_parameters = []
    if args.check_finite_updates:
        projected = [(name, p) for name, p in student_model.named_parameters()
                     if p.requires_grad and "q_proj" in name and name.endswith("weight")]
        monitored_parameters = projected[::max(1, len(projected) // 4)]

    student_model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        student_model, optimizer, train_dataloader, scheduler
    )
    zero_norm = os.environ.get("QAD_PPU_FP32_ZERO2_NORM")
    if zero_norm:
        use_fp32_zero2_norm(student_model, compare=zero_norm == "compare")
    if accelerator.gradient_accumulation_steps != accumulation:
        raise ValueError("DeepSpeed changed QAT gradient accumulation. Set gradient_accumulation_steps to auto or match the QAT training argument.")
    accelerator.print(
        f"QAT batch: devices={accelerator.num_processes}, "
        f"micro_batch={args.per_device_train_batch_size}, accumulation={accumulation}, "
        f"effective_global_batch={global_batch_size}, optimizer_steps_per_epoch={steps_per_epoch}"
    )

    global_step = 0
    start_epoch = 0
    skip_batches_in_epoch = 0
    if resume_checkpoint is not None and resume_has_accelerator_state:
        accelerator.load_state(os.path.join(resume_checkpoint, ACCELERATOR_STATE_DIRNAME))
        global_step = int(resume_state.get("global_step", _checkpoint_step(resume_checkpoint)))
        start_epoch = int(resume_state.get("epoch", 0))
        skip_batches_in_epoch = int(resume_state.get("next_batch_in_epoch", 0))
        if args.resume_source_accumulation:
            updates_in_epoch, remainder = divmod(skip_batches_in_epoch, args.resume_source_accumulation)
            if remainder:
                raise ValueError("The checkpoint is not on an optimizer update boundary.")
            skip_batches_in_epoch = updates_in_epoch * accumulation
        accelerator.print(
            f"🔁 Restored full QAT state: global_step={global_step}, "
            f"epoch={start_epoch}, skip_batches={skip_batches_in_epoch}"
        )
    elif resume_checkpoint is not None:
        global_step = max(0, _checkpoint_step(resume_checkpoint))
        for _ in range(global_step):
            scheduler.step()
        accelerator.print(
            f"🔁 Continuing from model weights at global_step={global_step}; "
            "optimizer history is fresh."
        )

    # ── 训练循环 ──────────────────────────────
    accelerator.print(f"🚀 Starting QAT distillation — total steps: {total_steps}")

    running_loss = 0.0
    logged_microbatches = 0

    response_tokens = torch.zeros((), device=accelerator.device, dtype=torch.long)
    cumulative_tokens = 0
    started = time.monotonic()
    previous_step_at = started
    initial_step = global_step

    for epoch in range(start_epoch, args.num_train_epochs):
        student_model.train()

        pbar = tqdm(
            islice(train_dataloader, batches_per_epoch),
            total=batches_per_epoch,
            desc=f"Epoch {epoch+1}/{args.num_train_epochs}",
            disable=not accelerator.is_main_process  # 只在主进程显示
        )
        # 在 main() 开头添加参数
        top_k = args.kl_top_k if hasattr(args, 'kl_top_k') else -1  # 从配置读取，默认 -1（全量）

        for step, batch in enumerate(pbar):
            if epoch == start_epoch and step < skip_batches_in_epoch:
                continue

            if args.max_steps and args.max_steps > 0 and global_step >= args.max_steps:
                break

            input_ids      = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            # Both short QAD jobs use the first complete teacher batch published for each rank.
            cache_path = None
            cache_rows = None
            if args.teacher_cache_dir:
                cache_step, cache_rank = step, accelerator.process_index
                if source_microbatch != microbatch or source_world_size != accelerator.num_processes:
                    start = (step * accelerator.num_processes + cache_rank) * microbatch
                    source_batch, first_row = divmod(start, source_microbatch)
                    cache_step, cache_rank = divmod(source_batch, source_world_size)
                    responses = args.num_responses_per_prompt
                    cache_rows = slice(first_row * responses, (first_row + microbatch) * responses)
                cache_path = Path(args.teacher_cache_dir) / f"e{epoch}-b{cache_step}-r{cache_rank}.pt"
            if args.teacher_cache_read_only and not cache_path.is_file():
                accelerator.print(f"Waiting for teacher batch {epoch}:{step} in {args.teacher_cache_dir}")
                deadline = time.monotonic() + args.teacher_cache_wait_seconds
                while not cache_path.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Teacher did not publish {cache_path} before timeout.")
                    time.sleep(2)
            if cache_path is None or not cache_path.is_file():
                with torch.no_grad():
                    if not args.keep_teacher_on_device:
                        teacher_model.to(accelerator.device)
                    previous_replays = teacher_graph_stats["replays"] if teacher_graph_stats is not None else 0
                    decode_start = time.perf_counter()
                    prompt_ids_rep, response_ids, response_mask = teacher_generate(
                        teacher_model=teacher_model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        num_responses=args.num_responses_per_prompt,
                        generation_config=generation_config,
                        graph_stats=teacher_graph_stats,
                    )
                    if teacher_graph_stats is not None:
                        if teacher_graph_stats["failure"] is not None:
                            print(f"Teacher CUDA Graph fallback rank={accelerator.process_index}: {teacher_graph_stats['failure']}", flush=True)
                            teacher_graph_stats["failure"] = None
                        accelerator.print(
                            f"Teacher decode batch={step + 1} seconds={time.perf_counter() - decode_start:.3f} "
                            f"graph_replays={teacher_graph_stats['replays'] - previous_replays}"
                        )

                    S_p = prompt_ids_rep.shape[1]
                    S_r     = response_ids.shape[1]

                    full_ids = torch.cat([prompt_ids_rep, response_ids], dim=1)
                    full_mask = torch.cat([
                        attention_mask.repeat_interleave(args.num_responses_per_prompt, dim=0),
                        response_mask,
                    ], dim=1)

                    if rescore_cached:
                        # Publish tokens and masks, then rescore the trajectory below.
                        teacher_topk_logits = full_ids.new_empty(0)
                        teacher_topk_indices = full_ids.new_empty(0)
                    else:
                        teacher_out = teacher_model(input_ids=full_ids, attention_mask=full_mask)
                        teacher_logits_full = teacher_out.logits[:, S_p - 1 : S_p + S_r - 1, :]
                        if top_k > 0:
                            teacher_topk_logits, teacher_topk_indices = teacher_logits_full.topk(top_k, dim=-1)
                            teacher_topk_logits = teacher_topk_logits.clone()
                            teacher_topk_indices = teacher_topk_indices.clone()
                            teacher_logits_full = None
                        else:
                            teacher_logits_full = teacher_logits_full.detach().clone()
                            teacher_topk_logits = None
                            teacher_topk_indices = None
                        del teacher_out

                    if not args.keep_teacher_on_device:
                        teacher_model.to("cpu")
                    if not args.keep_teacher_on_device:
                        torch.cuda.empty_cache()
                if cache_path is not None:
                    tensors = (full_ids, full_mask, response_mask, teacher_topk_logits, teacher_topk_indices)
                    with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as temporary:
                        temporary_path = Path(temporary.name)
                    try:
                        torch.save(tuple(t.cpu() for t in tensors), temporary_path)
                        try:
                            os.link(temporary_path, cache_path)
                        except FileExistsError:
                            pass
                    finally:
                        temporary_path.unlink()

            if cache_path is not None:
                cached = torch.load(cache_path, map_location="cpu", weights_only=True)
                if cache_rows is not None:
                    full_ids, full_mask, response_mask, scores, indices = (tensor[cache_rows] for tensor in cached)
                    old_prompt_width = full_ids.shape[1] - response_mask.shape[1]
                    drop_padding = old_prompt_width - input_ids.shape[1]
                    if drop_padding < 0 or full_mask[:, :drop_padding].any().item():
                        raise RuntimeError(f"Teacher cache has incompatible prompt padding: {cache_path}")
                    cached = (full_ids[:, drop_padding:], full_mask[:, drop_padding:], response_mask, scores, indices)
                full_ids, full_mask, response_mask = (tensor.to(input_ids.device) for tensor in cached[:3])
                if not rescore_cached:
                    teacher_topk_logits, teacher_topk_indices = (tensor.to(input_ids.device) for tensor in cached[3:])
                S_p = input_ids.shape[1]
                S_r = response_mask.shape[1]
                expected_ids = input_ids.repeat_interleave(args.num_responses_per_prompt, dim=0)
                expected_mask = attention_mask.repeat_interleave(args.num_responses_per_prompt, dim=0)
                if not torch.equal(full_ids[:, :S_p], expected_ids) or not torch.equal(full_mask[:, :S_p], expected_mask):
                    raise RuntimeError(f"Teacher cache prompt mismatch: {cache_path}")

            if rescore_cached:
                with torch.no_grad():
                    if not args.keep_teacher_on_device:
                        teacher_model.to(accelerator.device)
                    teacher_logits_full = teacher_model(
                        input_ids=full_ids, attention_mask=full_mask, use_cache=False, logits_to_keep=S_r + 1,
                    ).logits[:, :-1]
                    if not args.keep_teacher_on_device:
                        teacher_model.to("cpu")

            # ── Step 2: Student full-forward ──────
            with accelerator.accumulate(student_model):
                if rescore_cached:
                    student_logits = student_model(
                        input_ids=full_ids, attention_mask=full_mask, use_cache=False, logits_to_keep=S_r + 1,
                    ).logits[:, :-1]
                else:
                    student_out = student_model(input_ids=full_ids, attention_mask=full_mask)
                    student_logits = student_out.logits[:, S_p - 1 : S_p + S_r - 1, :]
                
                # ── 根据 top_k 选择 loss 函数 ──
                if top_k > 0:
                    loss = compute_kl_loss_topk(
                        student_logits=student_logits,
                        teacher_topk_logits=teacher_topk_logits,
                        teacher_topk_indices=teacher_topk_indices,
                        response_mask=response_mask,
                        temperature=args.kl_temperature,
                        fp32=args.fp32_topk_kl,
                    )
                elif rescore_cached:
                    loss = ChunkedFullVocabularyKL.apply(
                        student_logits, teacher_logits_full, response_mask, args.kl_temperature,
                    )
                else:
                    loss = compute_kl_loss(
                        student_logits=student_logits,
                        teacher_logits=teacher_logits_full,
                        response_mask=response_mask.float(),
                        temperature=args.kl_temperature,
                    )

                if args.check_finite_updates:
                    bad_loss = accelerator.gather((~torch.isfinite(loss.detach())).int().reshape(1))
                    if bad_loss.any().item():
                        local = loss.detach().item()
                        if not math.isfinite(local):
                            student_scores = student_logits if top_k <= 0 else torch.gather(student_logits, dim=-1, index=teacher_topk_indices)
                            teacher_scores = teacher_logits_full if top_k <= 0 else teacher_topk_logits
                            print(f"Nonfinite QAD loss rank={accelerator.process_index} update={global_step + 1} "
                                  f"microbatch={step} student_invalid={(~torch.isfinite(student_scores)).sum().item()} "
                                  f"teacher_invalid={(~torch.isfinite(teacher_scores)).sum().item()} "
                                  f"masked_student_invalid={((~torch.isfinite(student_scores)) & ~response_mask.bool().unsqueeze(-1)).sum().item()}",
                                  flush=True)
                        raise FloatingPointError(f"Nonfinite QAD loss before backward at update {global_step + 1}, microbatch {step}.")

                accelerator.backward(loss)
                if rescore_cached:
                    del student_logits, teacher_logits_full

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(student_model.parameters(), args.max_grad_norm)
                    if args.check_finite_updates:
                        if grad_norm is None and hasattr(student_model, "get_global_grad_norm"):
                            grad_norm = student_model.get_global_grad_norm()
                        if grad_norm is None:
                            raise RuntimeError("The training engine did not report a gradient norm.")
                        grad_norm = float(grad_norm)

                optimizer.step()
                if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                    if args.use_metis and args.metis_cache_quantized_weight and accelerator.state.deepspeed_plugin:
                        refresh_metis_weight_versions(student_model)
                    scheduler.step()
                optimizer.zero_grad()

                if args.check_finite_updates and accelerator.sync_gradients:
                    bad_weights = []
                    for name, parameter in monitored_parameters:
                        sample = parameter.detach().reshape(-1)[::max(1, parameter.numel() // 512)]
                        if not torch.isfinite(sample).all().item():
                            bad_weights.append(name)
                    invalid_norm = not math.isfinite(grad_norm) or grad_norm < 0
                    skipped = accelerator.optimizer_step_was_skipped
                    bad_update = torch.tensor([int(invalid_norm or skipped or bool(bad_weights))], device=accelerator.device)
                    flags = accelerator.gather(bad_update)
                    accelerator.print(f"QAD health update={global_step + 1} grad_norm={grad_norm:.6g} nonfinite_ranks={int(flags.sum().item())}")
                    if flags.any().item():
                        if bad_update.item():
                            print(f"Nonfinite QAD update rank={accelerator.process_index} grad_norm={grad_norm} "
                                  f"optimizer_skipped={skipped} weights={bad_weights}", flush=True)
                        raise FloatingPointError(f"Nonfinite QAD optimizer update {global_step + 1}.")

            # ── 日志 & 保存 ───────────────────────
            running_loss += loss.detach().item()
            logged_microbatches += 1
            response_tokens += response_mask.sum()

            if accelerator.sync_gradients:
                global_step += 1
                cumulative_tokens += accelerator.reduce(response_tokens, reduction='sum').item()
                response_tokens.zero_()
                lr_now   = scheduler.get_last_lr()[0]
                now = time.monotonic()
                elapsed = now - started
                step_seconds = now - previous_step_at
                previous_step_at = now
                eta_seconds = elapsed * (total_steps - global_step) / (global_step - initial_step)
                if writer is not None:
                    writer.add_scalar('train/loss', running_loss / logged_microbatches, global_step)
                    writer.add_scalar('train/learning_rate', lr_now, global_step)
                    writer.add_scalar('train/supervised_tokens_this_run', cumulative_tokens, global_step)
                    writer.add_scalar('time/step_seconds', step_seconds, global_step)
                    writer.add_scalar('time/elapsed_seconds', elapsed, global_step)
                    writer.add_scalar('time/eta_seconds', eta_seconds, global_step)
                pbar.set_postfix({
                    "loss": f"{running_loss / logged_microbatches:.4f}",
                    "lr": f"{lr_now:.2e}",
                    "step": f"{global_step}/{total_steps}"
                })

                if global_step % args.logging_steps == 0:
                    avg_loss = running_loss / logged_microbatches
                    accelerator.print(
                        f"[epoch {epoch+1} | step {global_step}/{total_steps}] "
                        f"loss={avg_loss:.4f}  lr={lr_now:.2e}  "
                        f"supervised_tokens_this_run={cumulative_tokens}  elapsed_s={elapsed:.1f}  "
                        f"step_s={step_seconds:.1f}  eta_s={eta_seconds:.1f}"
                    )
                    running_loss = 0.0
                    logged_microbatches = 0

                should_save = global_step in checkpoint_steps if checkpoint_steps else global_step % args.save_steps == 0
                if should_save:
                    if writer is not None:
                        writer.flush()
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    save_qat_checkpoint(
                        accelerator=accelerator,
                        model=student_model,
                        tokenizer=tokenizer,
                        save_path=save_path,
                        global_step=global_step,
                        epoch=epoch,
                        next_batch_in_epoch=step + 1,
                    )
                if args.diagnostic_updates and global_step - initial_step >= args.diagnostic_updates:
                    if writer is not None:
                        writer.close()
                    accelerator.print(f"QAD diagnostic passed {args.diagnostic_updates} finite updates.")
                    return

        skip_batches_in_epoch = 0

        if args.max_steps and args.max_steps > 0 and global_step >= args.max_steps:
            break

    # ── 最终保存 ──────────────────────────────
    accelerator.print("✅ Training complete.")
    final_path = os.path.join(args.output_dir, "final")
    unwrapped = accelerator.unwrap_model(student_model)
    unwrapped.save_pretrained(
        final_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(final_path)
    accelerator.print(f"💾 Final model saved to {final_path}")
    if writer is not None:
        writer.close()


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = TrlParser((QATScriptArguments, ModelConfig, DatasetMixtureConfig))
    args, model_args, dataset_args, _ = parser.parse_args_and_config(
        return_remaining_strings=True
    )
    main(args, model_args, dataset_args)
