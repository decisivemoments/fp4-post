# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "trl",
#     "peft",
#     "trackio",
#     "kernels",
# ]
# ///

import argparse
from collections import defaultdict
from hashlib import sha256
import importlib
import os
import sys
from dataclasses import dataclass, field

import torch
from accelerate import logging
from datasets import load_dataset
from transformers import AutoModelForCausalLM, GenerationConfig, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import (
    DatasetMixtureConfig,
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_dataset,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.rewards import accuracy_reward, get_soft_overlong_punishment, reasoning_accuracy_reward, think_format_reward
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pickle

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from Metis.Metis import BitLinear
from metis_monitor import MetisDiagnosticCallback, RolloutRewardWrapper, DiagnosticsAnalyzer, RolloutLogitsCapture
from rollout_quality import QualityConfig, QualityAnalyzer
from rollout_cuda_graph import generate_with_cuda_graph
from same_weight_logprobs import SameWeightLogprobs

class MetisArgs:
    """Metis 配置参数"""
    def __init__(
        self,
        metis_mode: str = "mean",
        enable_forward_svd: bool = True,
        enable_activation_svd: bool = True,
        enable_backward_svd: bool = True,
        forward_svd_rank: int = 64,
        activation_lowrank_svd: int = 64,
        backward_lowrank_svd: int = 64,
        cache_quantized_weight: bool = False,
        compile_qdq: bool = False,
        te_backward_sr: bool = False,
        enable_nv_recipe: bool = False,
        native_fp4: bool = False,
        native_bf16_backward: bool = False,
        hadamard_workspace_mb: int = 128,
        hadamard_tile_size: int = 16,
        hadamard_backend: str = "auto",
    ):
        self.native_fp4 = native_fp4
        self.native_bf16_backward = native_bf16_backward
        self.device = "cuda"
        self.enable_forward_svd = enable_forward_svd
        self.enable_lowbit = True
        self.enable_te = False
        
        self.q_forward_input = "nvfp4e2m1bnosr"  
        self.q_forward_weight = "nvfp4e2m1bnosr"
        self.q_backward_input = "nvfp4e2m1b"
        self.q_backward_weight = "nvfp4e2m1b"
        self.q_backward_outputgrad = "nvfp4e2m1b"
        if te_backward_sr:
            if native_fp4 or enable_backward_svd:
                raise ValueError("TE-style simulated SR requires non-native direct backward")
            self.q_backward_input = self.q_backward_outputgrad = "nvfp4_te_sr"
        
        self.enable_backward_svd = enable_backward_svd
        self.backward_lowrank_svd = backward_lowrank_svd
        self.backward_lowrank_niter = 2
        
        self.enable_activation_svd = enable_activation_svd
        self.activation_lowrank_svd = activation_lowrank_svd
        self.activation_lowrank_niter = 0
        
        self.activation_broadcast_dim = 0
        self.backward_broadcast_dim = -1
        
        self.enable_nv_recipe = enable_nv_recipe
        self.hadamard_workspace_mb = hadamard_workspace_mb
        self.hadamard_tile_size = hadamard_tile_size
        self.hadamard_backend = hadamard_backend
        
        self.gradacc_broadcast = False
        self.gradacc_broadcast_steps = 1
        
        self.forward_svd_warmup_steps = 50 #we will split manually after replace nn.linear with bitlinear
        self.forward_svd_rank = forward_svd_rank
        self.tp_simulation = False
        self.tp_parts = 4

        self.metis_mode = metis_mode  # 可选 "svd" 或 "mean"
        self.cache_quantized_weight = cache_quantized_weight
        self.compile_qdq = compile_qdq

def replace_linear_with_metis(model, dtype, metis_args, target_modules=None, compute_dtype=None):
    """
    递归替换模型中的 nn.Linear 为 BitLinear
    """
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        
    if compute_dtype is None:
        compute_dtype = torch.float32
    
    activation_groups = {}

    for name, module in list(model.named_modules()):  # ← list化防止替换时迭代器失效
        if name.split('.')[-1] not in target_modules:
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        
        # 获取父模块和子模块名
        if '.' in name:
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            child_name = name

        in_features = module.in_features
        out_features = module.out_features
        has_bias = module.bias is not None
        
        new_layer = BitLinear(
            in_features=in_features,
            out_features=out_features,
            args=metis_args,
            bias=has_bias,
            dtype=dtype,
            compute_dtype=compute_dtype
        )
        
        # 🔥 检查参数是否为空（Zero-3 的特征）
        if module.weight.numel() == 0:
            import deepspeed
            with deepspeed.zero.GatheredParameters([module.weight], modifier_rank=0):
                with torch.no_grad():
                    new_layer.warmup_linear.weight.copy_(module.weight)
                    if has_bias:
                        with deepspeed.zero.GatheredParameters([module.bias], modifier_rank=0):
                            new_layer.warmup_linear.bias.copy_(module.bias)
        else:
            with torch.no_grad():
                new_layer.warmup_linear.weight.copy_(module.weight)
                if has_bias:
                    new_layer.warmup_linear.bias.copy_(module.bias)
        
        new_layer.layer_name = name  # ← 赋全名，供 mean_cache key 使用
        projection_name = name.rsplit('.', 1)[-1]
        if projection_name in {"q_proj", "k_proj", "v_proj"}:
            group_name = f"{name.rsplit('.', 1)[0]}.qkv"
        elif projection_name in {"gate_proj", "up_proj"}:
            group_name = f"{name.rsplit('.', 1)[0]}.gate_up"
        else:
            group_name = None
        if group_name is not None:
            new_layer.activation_group = activation_groups.setdefault(
                group_name,
                {
                    "name": group_name,
                    "mean_cache": {},
                    "input_ref": None,
                    "quantized_input": None,
                },
            )
        if metis_args.enable_forward_svd:
            new_layer.split()
        setattr(parent, child_name, new_layer)
    
    return model


def replace_model_with_metis(model, metis_args = None):
    """替换指定层为 Metis 实现"""
    
    if metis_args is None:
        metis_args = MetisArgs()
    dtype = torch.bfloat16
    compute_dtype = torch.bfloat16
    # 替换目标层
    model = replace_linear_with_metis(
        model = model,
        dtype = dtype,
        metis_args = metis_args,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        compute_dtype=compute_dtype
    )
    
    return model


def _activation_profile_key(name):
    return name.replace(".k_proj", ".q_proj").replace(".v_proj", ".q_proj").replace(".up_proj", ".gate_proj")


def install_fixed_amax_qdq(model, path):
    """Attach raw activation peaks to unsplit QDQ projections; RHT leaves X unrotated."""
    profile = torch.load(path, map_location="cpu", weights_only=True)
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, BitLinear)]
    groups = {}
    for name, layer in targets:
        linear = layer.warmup_linear
        if layer.is_svd_quant or linear.native_fp4 or layer.native_moving_mean_width:
            raise ValueError(f"Expected unsplit direct QDQ: {name}")
        key = _activation_profile_key(name)
        mean, raw, _ = profile[key]
        if mean.shape != (linear.in_features,) or raw.numel() != 1:
            raise ValueError(f"Calibration shape mismatch: {name}")
        if key not in groups:
            peak = raw.to(layer.compute_dtype).reshape(())
            if not torch.isfinite(peak) or peak <= 0:
                raise ValueError(f"Invalid raw amax: {key}")
            groups[key] = peak
    layers = model.config.num_hidden_layers
    if not layers or len(targets) != 7 * layers or len(groups) != 4 * layers or set(groups) != set(profile):
        raise ValueError("Expected seven projections and four activation groups per layer")
    for name, layer in targets:
        key = _activation_profile_key(name)
        layer.qdq_peak = groups[key].to(layer.warmup_linear.weight.device)
        layer.qdq_center = torch.zeros_like(layer.qdq_peak)
        layer.cache_fixed_qdq_scale()
    print(f"Fixed QDQ amax=raw mean=none projections={len(targets)} groups={len(groups)} "
          f"sha256={sha256(Path(path).read_bytes()).hexdigest()}", flush=True)


def install_fixed_qdq_svd(model, path, *, cache_scale=False, aligned_backward=False, aligned_forward=False):
    return install_centered_qdq(model, path, split=True, cache_scale=cache_scale,
                                aligned_backward=aligned_backward, aligned_forward=aligned_forward)


def install_centered_qdq(model, path, *, split, aligned_backward, aligned_forward, cache_scale=False):
    """Install identical fixed mean and centered peak for split and direct weights."""
    if not split and not aligned_forward:
        raise ValueError("Mean-only requires aligned forward and backward")
    if aligned_forward and (not aligned_backward or cache_scale):
        raise ValueError("Aligned forward requires aligned backward and no legacy cached QDQ scale")
    profile = torch.load(path, map_location="cpu", weights_only=True)
    seen = set()
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, BitLinear)]
    for name, layer in targets:
        if (layer.is_svd_quant != split or (split and (layer.s.numel() != 64 or layer.vlinear.native_fp4))
                or layer.warmup_linear.native_fp4 or layer.native_moving_mean_width):
            raise ValueError(f"Expected split={split} centered QDQ without moving mean: {name}")
        key = _activation_profile_key(name)
        mean, _, peak = profile[key]
        mean, peak = mean.to(layer.compute_dtype), peak.to(layer.compute_dtype)
        if (mean.shape != (layer.warmup_linear.in_features,) or not mean.isfinite().all()
                or peak.numel() != 1 or not peak.isfinite().all() or peak.item() <= 0):
            raise ValueError(f"Invalid full-channel calibration for {name}")
        device = layer.warmup_linear.weight.device
        layer.aligned_backward = aligned_backward
        layer.aligned_forward = layer.warmup_linear.aligned_forward = aligned_forward
        if split:
            layer.vlinear.aligned_forward = aligned_forward
        layer.qdq_center = mean.to(device)
        layer.qdq_peak = peak.reshape(()).to(device)
        layer.qdq_scalar_unit = None
        if cache_scale:
            layer.cache_fixed_qdq_scale()
        seen.add(key)
    if len(targets) != 196 or len(seen) != 112 or seen != set(profile):
        raise ValueError("Expected all 196 projections and exactly 112 shared calibration groups")
    label = "W-SVD rank=64" if split else "Direct"
    print(f"Fixed QDQ {label} mean=all amax=centered projections={len(targets)} "
          f"groups={len(seen)} sha256={sha256(Path(path).read_bytes()).hexdigest()}", flush=True)


def set_native_fixed_profile(model, profiles, mode):
    """Attach offline calibration to each unsplit Native FP4 projection."""
    use_mean = mode == "fixed_mean_bias16"
    if mode not in ("fixed", "fixed_mean_bias16"):
        raise ValueError(f"Unknown fixed NVFP4 mode: {mode}")
    key = "bias16" if use_mean else None
    targets = {name: layer for name, layer in model.named_modules() if isinstance(layer, BitLinear)}
    if not targets or targets.keys() != profiles.keys():
        raise ValueError("Calibration and model must contain exactly the same Metis projections.")
    grouped = defaultdict(list)
    for name, layer in targets.items():
        if layer.is_svd_quant or not layer.warmup_linear.native_fp4:
            raise ValueError(f"Fixed NVFP4 calibration requires an unsplit Native projection: {name}")
        amax = profiles[name]["bounds"][key].to(dtype=layer.compute_dtype)
        mean = profiles[name]["means"][key].to(dtype=layer.compute_dtype) if use_mean else None
        if amax.ndim != 0 or not torch.isfinite(amax) or amax <= 0:
            raise ValueError(f"Invalid calibration amax for {name}")
        if mean is not None and (mean.shape != (layer.warmup_linear.in_features,)
                                 or not mean.isfinite().all() or mean.count_nonzero() > 16):
            raise ValueError(f"Invalid calibration mean16 for {name}")
        device = layer.warmup_linear.weight.device
        layer.native_fixed_amax = amax.to(device)
        layer.native_fixed_mean = None if mean is None else mean.to(device)
        if layer.activation_group is not None:
            grouped[layer.activation_group["name"]].append((layer, amax, mean))

    for group in grouped.values():
        _, amax, mean = group[0]
        for layer, layer_amax, layer_mean in group[1:]:
            if not torch.equal(layer_amax, amax) or (use_mean and not torch.equal(layer_mean, mean)):
                layer.activation_group = None

def refresh_metis_weight_versions(model):
    # ZeRO can update packed parameter storage without bumping each view's version.
    for parameter in model.parameters():
        if parameter.requires_grad:
            torch.autograd.graph.increment_version(parameter)


class _DeepSpeedMetisWeightVersions(TrainerCallback):
    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        refresh_metis_weight_versions(model)


logger = logging.get_logger(__name__)

# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")



from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify


def custom_accuracy_reward(completions: list[list[dict[str, str]]], solution: list[str], **kwargs) -> list[float | None]:
    r"""
    Reward function that checks if the completion matches the ground truth.
        - If both gold and prediction are parseable → use math verification.
        - If gold is not parseable → try simple answer matching (True/False/Yes/No).
        - If simple matching also fails → return `None` to skip the example.

    Args:
        completions (`list[list[dict[str, str]]]`):
            List of completions to be evaluated. Each completion must be a list of one message, i.e. a dictionary
            containing the key `"content"` with the value being the text of the completion.
        solution: (`list[str]`):
            List of the raw-text solutions to the questions/problems/prompts.
        **kwargs:
            Additional keyword arguments. This function does not use them, but they are required in the function
            signature to ensure compatibility with trainers like [`GRPOTrainer`].
    """

    contents = [completion[0]["content"] for completion in completions]
    rewards = []

    for content, sol in zip(contents, solution, strict=True):
        try:
            # ── 防御：content / sol 为空或非字符串时直接跳过 ──────────────────
            if not isinstance(content, str) or not isinstance(sol, str):
                rewards.append(0.0)
                continue

            content_stripped = content.strip()
            sol_stripped = sol.strip()

            # ── 首先尝试解析为数学表达式 ──────────────────────────────────────
            gold_parsed = parse(sol_stripped)

            if len(gold_parsed) != 0:
                # 数学表达式场景
                answer_parsed = parse(
                    content_stripped,
                    extraction_config=[
                        LatexExtractionConfig(
                            normalization_config=NormalizationConfig(units=True),
                            boxed_match_priority=0,
                            try_extract_without_anchor=False,
                        )
                    ],
                    extraction_mode="first_match",
                )
                reward = float(verify(gold_parsed, answer_parsed))

            else:
                # ── 非数学表达式场景：在句子末尾找独立词 ──────────────────────
                words = content_stripped.split()

                # 核心修复：空内容时无法提取答案，直接给 0 分（而非崩溃）
                if not words:
                    reward = 0.0
                else:
                    last_word = words[-1].rstrip('.,!?;:').lower()

                    if sol_stripped in ("True", "False", "Yes", "No"):
                        reward = 1.0 if last_word == sol_stripped.lower() else 0.0
                    else:
                        # 既不是数学表达式，也不是简单答案
                        reward = 0.0

        except Exception as e:
            # ── 兜底：任何未预期异常都记录并跳过，不中断训练 ─────────────────
            print(f"[custom_accuracy_reward] Unexpected error — skipping sample. "
                  f"sol={sol!r}, content_preview={content[:80]!r}, error={e}")
            reward = 0.0

        rewards.append(reward)

    return rewards

reward_funcs_registry = {
    "accuracy_reward": custom_accuracy_reward,
    "reasoning_accuracy_reward": reasoning_accuracy_reward,
    "think_format_reward": think_format_reward,
    "get_soft_overlong_punishment": get_soft_overlong_punishment(max_completion_len=1280, soft_punish_cache=256),
}


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_model_name_or_path (`str`, *optional*):
            Reward model id of a pretrained model hosted inside a model repo on huggingface.co or local path to a
            directory containing model weights saved using [`~transformers.PreTrainedModel.save_pretrained`].
        reward_funcs (`list[str]`, *optional*):
            Reward functions to use. Supported values are:
                - `"accuracy_reward"`
                - `"reasoning_accuracy_reward"`
                - `"think_format_reward"`
                - `"get_soft_overlong_punishment"` (used value are `max_completion_len=1280`, `soft_punish_cache=256`)
                - any dotted import path " (e.g., `'my_lib.rewards.custom_reward'`).
    """

    reward_model_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": "Reward model id of a pretrained model hosted inside a model repo on huggingface.co or "
            "local path to a directory containing model weights saved using `PreTrainedModel.save_pretrained`."
        },
    )
    reward_funcs: list[str] | None = field(
        default=None,
        metadata={
            "help": "Reward functions to use. Supported values are: `accuracy_reward`,  `reasoning_accuracy_reward`, `think_format_reward`, "
            "`get_soft_overlong_punishment` (used values are `max_completion_len=1280`, `soft_punish_cache=256`), or "
            "any dotted import path (e.g., `'my_lib.rewards.custom_reward'`)."
        },
    )

    use_custom_analysis: bool = field(
        default=False, # 默认值
        metadata={"help": "Whether to enable custom activation analysis using ActivationCapture."} # 帮助信息
    )
    
    analyze_rollout: bool = field(
        default=False,
        metadata={"help": "Record rollout text-quality and reward logs."}
    )

    collect_rollout_logits: bool = field(
        default=False,
        metadata={"help": "Capture rollout logits for experimental mismatch analysis (high memory cost)."}
    )

    plot_rollout_on_train_end: bool = field(
        default=False,
        metadata={"help": "Run the legacy per-run QualityAnalyzer when training exits normally."}
    )

    generation_use_cache: bool = field(
        default=True,
        metadata={"help": "Whether to force use_cache for rollout generation."}
    )

    generation_cuda_graph: bool = field(
        default=False,
        metadata={"help": "Capture Qwen single-token rollout forwards with static KV cache."},
    )

    repair_rollouts: bool = field(
        default=False,
        metadata={"help": "Replace flagged G8 answers using one same-prompt FP4 retry per flagged slot."},
    )

    use_metis: bool = field(
        default=False,
        metadata={"help": "Whether to use Metis to fp4 train."}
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
    metis_native_fp4: bool = field(
        default=False,
        metadata={"help": "Use packed NVFP4 GEMM for direct FP4 and moving mean."},
    )
    metis_native_bf16_backward: bool = field(
        default=False,
        metadata={"help": "Use BF16 activation, weight and gradient operands in Direct FP4 backward."},
    )
    metis_native_fixed_mode: str = field(
        default="direct",
        metadata={"choices": ["direct", "fixed", "fixed_mean_bias16", "dynamic_local_mean_16",
                              "moving_mean_16", "moving_mean_64_w_svd", "fixed_all_w_svd_qdq", "fixed_mean_qdq", "fixed_amax_qdq"]},
    )
    metis_native_calibration: str | None = field(
        default=None,
        metadata={"help": "Replay-inputs .pt containing per-projection calibration profiles."},
    )
    same_weight_logprob_steps: str = field(
        default="",
        metadata={"help": "Comma-separated optimizer steps at which to record the first rollout of each rank."},
    )
    align_position_ids: bool = field(
        default=False,
        metadata={"help": "Derive full-sequence positions from the attention mask, including BF16 controls."},
    )
    metis_aligned_forward: bool = field(
        default=False,
        metadata={"help": "Use matched sa forward with aligned fixed W-SVD backward."},
    )
    metis_aligned_backward: bool = field(
        default=False,
        metadata={"help": "Match Native operand directions, SR, GEMM and correction for fixed QDQ W-SVD."},
    )
    metis_te_backward_sr: bool = field(
        default=False,
        metadata={"help": "Use TE-style NVFP4 stochastic rounding for simulated backward operands."},
    )
    metis_compile_qdq: bool = field(
        default=False,
        metadata={"help": "Compile the fused NVFP4 quantize-dequantize function with torch.compile."}
    )
    metis_cache_fixed_qdq_scale: bool = field(
        default=False,
        metadata={"help": "Precompute the immutable tensor scale for eager fixed_all_w_svd_qdq."},
    )
    metis_enable_nv_recipe: bool = field(
        default=False,
        metadata={"help": "Apply NVIDIA-style tiled RHT only to Wgrad operands in direct FP4."}
    )
    metis_hadamard_workspace_mb: int = field(
        default=128,
        metadata={"help": "Maximum FP32 workspace (MiB) for chunked Hadamard preconditioning."}
    )
    metis_hadamard_tile_size: int = field(
        default=16,
        metadata={"help": "Power-of-two RHT tile width; NVIDIA NVFP4 uses 16."}
    )
    metis_hadamard_backend: str = field(
        default="auto",
        metadata={"help": "Hadamard backend: auto, dao_cuda, or torch_gemm."}
    )
    metis_merge_rollout_weights: bool = field(
        default=False,
        metadata={"help": "Merge W-SVD and residual weights into one cached GEMM during rollout only."}
    )

    print_args: bool = field(
        default=True,
        metadata={"help": "Whether to print all arguments at the start of training."}
    )


class ActivationCapture:
    def __init__(self, save_dir="activation_analysis", rank=0):
        self.save_dir = save_dir
        self.rank = rank
        os.makedirs(save_dir, exist_ok=True)

        self.hooks = []
        self.current_prefill_len = 0

        # layer_name -> 打开的文件句柄（二进制追加模式）
        self.layer_files = {}    # name -> file path
        self.layer_fds   = {}    # name -> file descriptor (open handle)

    # ------------------------------------------------------------------ #
    def _append_record(self, name, record: dict):
        """直接向已打开的文件句柄追加一条 pickle record，O(1) I/O"""
        fd = self.layer_fds[name]
        pickle.dump(record, fd)
        fd.flush()               # 确保每步都落盘，防止崩溃丢数据

    # ------------------------------------------------------------------ #
    # def capture_hook(self, name):
    #     def hook(module, input, output):
    #         if not (input and isinstance(input[0], torch.Tensor)):
    #             return

    #         x: torch.Tensor = input[0]
    #         seq_len = x.shape[1]

    #         # ① Prefill：seq_len > 1 且无梯度
    #         if seq_len > 1 and not x.requires_grad:
    #             self.current_prefill_len = seq_len

    #         # ② 训练阶段：有梯度
    #         elif x.requires_grad and module.training:
    #             record = {
    #                 'activation':  x.detach().cpu(),
    #                 'shape':       tuple(x.shape),
    #                 'seq_len':     seq_len,
    #                 'prefill_len': self.current_prefill_len,
    #                 'dtype':       str(x.dtype),
    #             }
    #             self._append_record(name, record)

    #     return hook
    
    def capture_hook(self, name):
        def hook(module, input, output):
            if not (input and isinstance(input[0], torch.Tensor)):
                return

            x: torch.Tensor = input[0]
            seq_len = x.shape[1]

            # ① Prefill：seq_len > 1 且无梯度
            if seq_len > 1 and not x.requires_grad:
                self.current_prefill_len = seq_len

            # ② 训练阶段：有梯度
            elif x.requires_grad and module.training:
                with torch.no_grad():
                    x_f = x.float()                          # bfloat16 → float32
                    b, s, h = x_f.shape

                    mean_full = x_f.reshape(-1, h).mean(dim=0).cpu()   # (h,)

                    pl = self.current_prefill_len
                    if pl > 0 and pl <= s:
                        mean_prefill = x_f[:, :pl, :].reshape(-1, h).mean(dim=0).cpu()  # (h,)
                    else:
                        mean_prefill = mean_full.clone()

                record = {
                    'mean_full':    mean_full,      # (h,) float32
                    'mean_prefill': mean_prefill,   # (h,) float32
                    'shape':        (b, s, h),
                    'prefill_len':  self.current_prefill_len,
                }
                self._append_record(name, record)

        return hook


    # ------------------------------------------------------------------ #
    def register_hooks(self, model, target_layers):
        if self.rank != 0:
            return
        for name, module in model.named_modules():
            if name not in target_layers:
                continue

            safe  = name.replace('.', '_')
            fpath = os.path.join(self.save_dir, f'layer_{safe}_rank{self.rank}.pkl')

            # 打开文件句柄，保持常开，追加写入
            fd = open(fpath, 'ab')
            self.layer_files[name] = fpath
            self.layer_fds[name]   = fd

            hook = module.register_forward_hook(self.capture_hook(name))
            self.hooks.append(hook)
            print(f"📌 Registered hook: {name}  →  {os.path.basename(fpath)}")

    # ------------------------------------------------------------------ #
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

        # 关闭所有文件句柄
        for name, fd in self.layer_fds.items():
            fd.close()
            fpath = self.layer_files[name]
            # 统计条数
            count = 0
            with open(fpath, 'rb') as f:
                while True:
                    try:
                        pickle.load(f)
                        count += 1
                    except EOFError:
                        break
            print(f"📊 {name}: {count} records  →  {fpath}")

        self.layer_fds.clear()
        print("✅ Done.")


# 指定要监控的层
target_layers = [
    'model.layers.0.self_attn.q_proj',
    'model.layers.0.self_attn.k_proj',
    'model.layers.0.self_attn.v_proj',
    'model.layers.0.self_attn.o_proj',
    'model.layers.0.mlp.up_proj',
    'model.layers.0.mlp.gate_proj',
    'model.layers.0.mlp.down_proj',
    'model.layers.11.self_attn.q_proj',
    'model.layers.11.self_attn.k_proj',
    'model.layers.11.self_attn.v_proj',
    'model.layers.11.self_attn.o_proj',
    'model.layers.11.mlp.up_proj',
    'model.layers.11.mlp.gate_proj',
    'model.layers.11.mlp.down_proj',
    'model.layers.23.self_attn.q_proj',
    'model.layers.23.self_attn.k_proj',
    'model.layers.23.self_attn.v_proj',
    'model.layers.23.self_attn.o_proj',
    'model.layers.23.mlp.up_proj',
    'model.layers.23.mlp.gate_proj',
    'model.layers.23.mlp.down_proj',
]



def main(script_args, training_args, model_args, dataset_args):
    # Get the reward models and functions
    reward_funcs = []
    if script_args.reward_model_name_or_path:
        reward_funcs.append(script_args.reward_model_name_or_path)

    if script_args.reward_funcs:
        for func_name in script_args.reward_funcs:
            if func_name in reward_funcs_registry:
                reward_funcs.append(reward_funcs_registry[func_name])
            elif "." in func_name:
                module_path, func_name = func_name.rsplit(".", 1)
                sys.path.insert(0, os.getcwd())
                module = importlib.import_module(module_path)
                reward_func = getattr(module, func_name)
                reward_funcs.append(reward_func)
            else:
                raise ValueError(
                    f"Could not load reward function '{func_name}'. Expected one of "
                    f"{list(reward_funcs_registry.keys())} or a valid import path."
                )
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)

    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)

    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    # training_args.model_init_kwargs = model_kwargs

    # Load the dataset
    if dataset_args.datasets and script_args.dataset_name:
        logger.warning(
            "Both `datasets` and `dataset_name` are provided. The `datasets` argument will be used to load the "
            "dataset and `dataset_name` will be ignored."
        )
        dataset = get_dataset(dataset_args)
    elif dataset_args.datasets and not script_args.dataset_name:
        dataset = get_dataset(dataset_args)
    elif not dataset_args.datasets and script_args.dataset_name:
        folder = Path(script_args.dataset_name)
        boxed = folder.name == "train-data" and (
            folder.parent.name in {"ppu-deepmath-boxed-1216", "ppu-32way-direct-and-grpo-2026-12-13"}
            or (folder / "manifest.json").is_file()
            and "zwhe99/DeepMath-103K" in (folder / "manifest.json").read_text()
        )
        if boxed:
            from boxed_guard import check_loaded, validate
            validate(folder)
            if script_args.reward_funcs != ["accuracy_reward"] or script_args.reward_model_name_or_path:
                raise ValueError("DeepMath boxed v1 requires accuracy_reward alone")
        dataset = load_dataset(
            script_args.dataset_name, name=script_args.dataset_config, streaming=script_args.dataset_streaming
        )
        if boxed:
            check_loaded(dataset[script_args.dataset_train_split], reward_funcs[0])
    else:
        raise ValueError("Either `datasets` or `dataset_name` must be provided.")

    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs)
    native_mode = script_args.metis_native_fixed_mode
    fixed_mode = native_mode in ("fixed", "fixed_mean_bias16")
    native_moving_width = {"moving_mean_16": 16, "moving_mean_64_w_svd": 64}.get(native_mode, 0)
    fixed_qdq = native_mode == "fixed_all_w_svd_qdq"
    mean_only = native_mode == "fixed_mean_qdq"
    if mean_only and (not script_args.metis_aligned_forward or script_args.metis_compile_qdq
                      or script_args.metis_merge_rollout_weights):
        raise ValueError("Mean-only requires aligned, eager, unmerged QDQ")
    raw_qdq = native_mode == "fixed_amax_qdq"
    if raw_qdq and (script_args.metis_native_fp4 or not script_args.metis_native_calibration
                    or script_args.metis_compile_qdq or script_args.metis_merge_rollout_weights):
        raise ValueError("fixed_amax_qdq requires eager unsplit QDQ and a raw kall.pt profile")
    if script_args.metis_aligned_forward and not script_args.metis_aligned_backward:
        raise ValueError("Enable aligned backward with aligned forward")
    if script_args.metis_aligned_backward and not (fixed_qdq or mean_only):
        raise ValueError("Aligned backward requires centered fixed QDQ")
    if script_args.metis_cache_fixed_qdq_scale and not fixed_qdq:
        raise ValueError("Cached QDQ scale requires fixed_all_w_svd_qdq")
    svd_mode = native_mode == "moving_mean_64_w_svd" or fixed_qdq
    if (fixed_qdq or mean_only) and (script_args.metis_native_fp4 or script_args.metis_enable_nv_recipe
                      or not script_args.metis_native_calibration):
        raise ValueError("Fixed centered QDQ requires kall.pt and non-native QDQ without Hadamard.")
    if native_mode != "direct":
        if not script_args.use_metis or (not script_args.metis_native_fp4 and not (svd_mode or raw_qdq or mean_only)):
            raise ValueError("This calibration mode requires Metis with native FP4 or supported fixed QDQ.")
        if fixed_mode and not script_args.metis_native_calibration:
            raise ValueError("Fixed NVFP4 requires a calibration file.")
        if (script_args.metis_enable_forward_svd != svd_mode or script_args.metis_enable_activation_svd
                or script_args.metis_enable_backward_svd or training_args.use_vllm):
            raise ValueError("Quantization mode and W-SVD settings must match with in-process rollout and direct G4.")
        if svd_mode and (script_args.metis_merge_rollout_weights or script_args.metis_forward_svd_rank != 64):
            raise ValueError("W-SVD requires rank 64 and unmerged rollout weights.")
    if script_args.metis_native_bf16_backward and not (
        script_args.use_metis and script_args.metis_native_fp4
        and not script_args.metis_enable_forward_svd
        and not script_args.metis_enable_activation_svd
        and not script_args.metis_enable_backward_svd
    ):
        raise ValueError("BF16 backward requires native Direct FP4 with residual paths disabled.")
    if script_args.use_metis:
        if native_mode == "moving_mean_64_w_svd" and not script_args.metis_native_fp4:
            print("Metis Moving Mean64 + rank-64 W-SVD uses FP4 QDQ with BF16 matmuls.")
        if script_args.metis_native_fp4:
            residual_options = (
                script_args.metis_enable_forward_svd,
                script_args.metis_enable_activation_svd,
                script_args.metis_enable_backward_svd,
            )
            moving_mean = (
                all(residual_options)
                and script_args.metis_mode == "mean"
                and script_args.metis_forward_svd_rank > 0
                and script_args.metis_activation_lowrank_svd > 0
                and script_args.metis_backward_lowrank_svd > 0
            )
            if (any(residual_options) and not (moving_mean or svd_mode)
                    or script_args.metis_enable_nv_recipe
                    or script_args.metis_merge_rollout_weights):
                raise ValueError("Native FP4 supports direct FP4 and moving mean with unmerged rollout weights.")
        print("use metis, we will replace layer with metis")
        metis_args = MetisArgs(
            metis_mode=script_args.metis_mode,
            enable_forward_svd=script_args.metis_enable_forward_svd,
            enable_activation_svd=script_args.metis_enable_activation_svd,
            enable_backward_svd=script_args.metis_enable_backward_svd,
            forward_svd_rank=script_args.metis_forward_svd_rank,
            activation_lowrank_svd=script_args.metis_activation_lowrank_svd,
            backward_lowrank_svd=script_args.metis_backward_lowrank_svd,
            cache_quantized_weight=script_args.metis_cache_quantized_weight,
            compile_qdq=script_args.metis_compile_qdq,
            te_backward_sr=script_args.metis_te_backward_sr or script_args.metis_aligned_backward,
            native_fp4=script_args.metis_native_fp4,
            native_bf16_backward=script_args.metis_native_bf16_backward,
            enable_nv_recipe=script_args.metis_enable_nv_recipe,
            hadamard_workspace_mb=script_args.metis_hadamard_workspace_mb,
            hadamard_tile_size=script_args.metis_hadamard_tile_size,
            hadamard_backend=script_args.metis_hadamard_backend,
        )
        model = replace_model_with_metis(model, metis_args)
        if raw_qdq:
            install_fixed_amax_qdq(model, script_args.metis_native_calibration)
            print("FIXED_AMAX_QDQ", "Hadamard" if script_args.metis_enable_nv_recipe else "Direct", flush=True)
        if fixed_qdq or mean_only:
            install_centered_qdq(model, script_args.metis_native_calibration, split=fixed_qdq,
                                  cache_scale=script_args.metis_cache_fixed_qdq_scale,
                                  aligned_backward=script_args.metis_aligned_backward,
                                  aligned_forward=script_args.metis_aligned_forward)
            if script_args.metis_aligned_forward:
                print("MATCHED_SA_ALIGNED_BACKWARD", flush=True)
        if native_mode == "dynamic_local_mean_16" or native_moving_width:
            for layer in model.modules():
                if isinstance(layer, BitLinear):
                    layer.native_local_mean16 = native_mode == "dynamic_local_mean_16"
                    layer.native_moving_mean_width = native_moving_width
        if fixed_mode:
            calibration = Path(script_args.metis_native_calibration)
            saved = torch.load(calibration, map_location="cpu", weights_only=True)
            set_native_fixed_profile(model, saved["profiles"], script_args.metis_native_fixed_mode)
            checksum = sha256()
            with calibration.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    checksum.update(chunk)
            digest = checksum.hexdigest()
            print(f"Native FP4 calibration: mode={script_args.metis_native_fixed_mode} "
                  f"path={calibration} sha256={digest}")

    if raw_qdq or script_args.metis_aligned_forward or script_args.align_position_ids:
        from qwen_protocol import align_positions
        model.register_forward_pre_hook(align_positions, with_kwargs=True)

    if training_args.gradient_checkpointing and hasattr(model, "config"):
        model.config.use_cache = False

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = script_args.generation_use_cache

    if script_args.generation_cuda_graph and (
        not script_args.generation_use_cache or training_args.use_vllm
        or model.config.model_type not in {"qwen2", "qwen3"}
        or (script_args.metis_enable_forward_svd and not svd_mode)
    ):
        raise ValueError("Rollout CUDA Graph requires Qwen2 or Qwen3, the Transformers KV cache, and a supported weight path.")
    if native_moving_width and not script_args.generation_cuda_graph:
        raise ValueError("Native sparse moving mean uses the CUDA Graph rollout phase callbacks.")

    original_generate = model.generate
    trace_steps = {int(step) for step in script_args.same_weight_logprob_steps.split(",") if step}
    trace = None
    if trace_steps:
        if training_args.use_vllm:
            raise ValueError("Same-weight log-prob capture requires in-process Transformers generation.")
        trace = SameWeightLogprobs(training_args.output_dir, rows=2, rank=training_args.process_index)

    def generate_with_cache(*args, **kwargs):
        if (q17 or raw_qdq or script_args.metis_aligned_forward) and not getattr(model, "_q17_prompt_checked", False):
            ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
            assert ids is not None and (not q17 or ids.shape[0] == 64), "Expected 64 sequences per rank"
            tails = trainer.processing_class.batch_decode(ids[:, -16:])
            suffix = "<|im_start|>assistant\n" if model.config.model_type == "qwen2" else "<think>\n\n</think>\n\n"
            assert all(t.endswith(suffix) for t in tails), "Unexpected rollout prompt suffix"
            model._q17_prompt_checked = True
            print("Q17_PROMPT_OK" if q17 else "NONTHINK_PROMPT_OK", ids.shape, flush=True)
        kwargs.setdefault("use_cache", script_args.generation_use_cache)
        was_gradient_checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
        previous_rollout_merge = BitLinear.rollout_merge_active
        BitLinear.rollout_merge_active = script_args.metis_merge_rollout_weights
        if was_gradient_checkpointing:
            model.gradient_checkpointing_disable()
        try:
            def generate(*generate_args, **generate_kwargs):
                if script_args.generation_cuda_graph:
                    def set_mean_phase(phase):
                        BitLinear.rollout_mean_phase = phase

                    return generate_with_cuda_graph(
                        model, original_generate, *generate_args,
                        set_mean_phase=set_mean_phase if native_moving_width else None,
                        **generate_kwargs,
                    )
                return original_generate(*generate_args, **generate_kwargs)

            if trace is not None and (step := trainer.state.global_step) in trace_steps and step not in trace.seen:
                return trace.record(model, generate, args, kwargs, step)
            return generate(*args, **kwargs)
        finally:
            BitLinear.rollout_merge_active = previous_rollout_merge
            if was_gradient_checkpointing:
                checkpointing_kwargs = training_args.gradient_checkpointing_kwargs
                if checkpointing_kwargs:
                    model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs=checkpointing_kwargs
                    )
                else:
                    model.gradient_checkpointing_enable()

    model.generate = generate_with_cache
    print(f"Rollout CUDA Graph={script_args.generation_cuda_graph}")
    print(f"Rollout generation use_cache={script_args.generation_use_cache}")
    print(f"Rollout merged W-SVD weight={script_args.metis_merge_rollout_weights}")
    print(
        f"Gradient checkpointing: train={training_args.gradient_checkpointing}, "
        f"rollout=disabled temporarily; train_use_cache={getattr(model.config, 'use_cache', None)}"
    )

    rollout_wrappers = []
    if script_args.analyze_rollout and len(reward_funcs) > 0 and callable(reward_funcs[0]):
        rollout_log_path = os.path.join(training_args.output_dir, "rollout.jsonl")
        quality_cfg = QualityConfig(
            min_char_len=8,
            repeat_2gram_ratio_thresh=0.30,
            mixed_lang_switch_thresh=4,
            enable_repetition=False,
            # 如果任务是纯中文推理，关闭 mixed_lang 检测
            # enable_mixed_lang=False,
        )

        wrapper = RolloutRewardWrapper(
            reward_funcs[0],
            log_path=rollout_log_path,
            quality_cfg=quality_cfg,
            group_size=getattr(training_args, "num_generations", None),
        )
        wrapper.set_model(model)
        reward_funcs[0] = wrapper
        rollout_wrappers.append(wrapper)
    trainer_class = GRPOTrainer
    repair_kwargs = {}
    if script_args.repair_rollouts:
        if script_args.reward_funcs != ["accuracy_reward"] or not script_args.metis_native_fp4:
            raise ValueError("Rollout repair requires Native FP4 and the binary accuracy reward.")
        from rollout_repair_trainer import RepairGRPOTrainer

        trainer_class = RepairGRPOTrainer
        repair_kwargs["repair_reward"] = custom_accuracy_reward
    q17 = os.environ.get("Q17_ROOT")
    if q17:
        assert fixed_qdq and model.config.hidden_size == 2048
        training_args.chat_template_kwargs = {"enable_thinking": False}

        def relative_positions(module, args, kwargs):
            if kwargs.get("past_key_values") is None and kwargs.get("position_ids") is None:
                mask = kwargs.get("attention_mask")
                if mask is not None and mask.ndim == 2:
                    kwargs["position_ids"] = (mask.long().cumsum(-1)-1).masked_fill(mask.eq(0), 1)
        model.register_forward_pre_hook(relative_positions, with_kwargs=True)
    dual_stop = model.config.model_type == "qwen3" and not training_args.use_vllm
    if dual_stop:
        from qwen_protocol import DualStopMixin, STOPS, check_tokens, configure
        configure(training_args)

        class QwenTrainer(DualStopMixin, trainer_class):
            pass

        trainer_class = QwenTrainer
    trainer = trainer_class(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        **repair_kwargs,
    )
    if dual_stop:
        check_tokens(trainer.processing_class)
        assert tuple(trainer.generation_config.eos_token_id) == STOPS
        print("Qwen3 non-thinking, dual EOS", STOPS, flush=True)
    if script_args.use_metis and training_args.deepspeed:
        trainer.add_callback(_DeepSpeedMetisWeightVersions())
    if script_args.analyze_rollout and script_args.collect_rollout_logits:
        capture = RolloutLogitsCapture()
        capture.attach(model)
    else:
        capture = None

    if script_args.analyze_rollout:
        diagnostic_cb = MetisDiagnosticCallback(
            model=trainer.model,
            output_dir=training_args.output_dir,
            log_every_steps=4,           # 每 4 步记录一次轻量统计
            rank_check_every_steps=10,    # 每 10 步计算一次有效秩
            saturation_alert_threshold=0.05,
            rollout_wrappers=rollout_wrappers,
            rollout_capture  = capture,
        )
        trainer.add_callback(diagnostic_cb)
    if script_args.use_custom_analysis:
        # 获取当前进程的rank
        rank = trainer.accelerator.process_index
        # 初始化时传入rank
        capture = ActivationCapture(save_dir=os.path.join(training_args.output_dir, "activation_analysis"), rank=rank)
        capture.register_hooks(trainer.model, target_layers)

    # Train the model
    resume_checkpoint = resolve_grpo_resume_checkpoint(
        training_args.resume_from_checkpoint,
        training_args.output_dir,
    )
    if resume_checkpoint:
        print_resume_checkpoint_diagnostics(resume_checkpoint)
    if q17:
        from q17_checkpoint import Q17State
        q17_state = Q17State(trainer, Path(q17), resume_checkpoint)
        trainer.add_callback(q17_state)
    probe = os.environ.get("MATH7_BATCH_PROBE") == "1"
    if probe:
        if resume_checkpoint or not Path(training_args.output_dir).parent.name.startswith("probe-"):
            raise ValueError("Batch probes require an isolated fresh output directory")

        class Probe(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                control.should_training_stop = True
                control.should_save = False

        trainer.add_callback(Probe())
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    if probe:
        assert trainer.state.global_step == 1 and trainer.state.max_steps == 1569
        torch.cuda.synchronize()
        device = torch.cuda.current_device()
        stats = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(),
                 torch.cuda.get_device_properties(device).total_memory]
        Path(training_args.output_dir, f"peak-{training_args.process_index}").write_text(" ".join(map(str, stats)))
        print("PROBE_STEP_OK", training_args.process_index, stats, flush=True)
        return
    if q17 and q17_state.pause:
        return

    # Log training complete
    trainer.accelerator.print("✅ Training completed.")

    if trainer.accelerator.is_main_process and script_args.plot_rollout_on_train_end:
        # analyzer = DiagnosticsAnalyzer(training_args.output_dir)
        # analyzer.print_summary()
        # analyzer.plot_all()
        analyzer = QualityAnalyzer(os.path.join(training_args.output_dir, "rollout_quality"))
        analyzer.plot_all()

    # Save and push to Hub
    trainer.save_model(training_args.output_dir)
    trainer.accelerator.print(f"💾 Model saved to {training_args.output_dir}.")

    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
        trainer.accelerator.print(f"🤗 Model pushed to the Hub in https://huggingface.co/{trainer.hub_model_id}.")


def make_parser(subparsers: argparse._SubParsersAction | None = None):
    dataclass_types = (GRPOScriptArguments, GRPOConfig, ModelConfig, DatasetMixtureConfig)
    if subparsers is not None:
        parser = subparsers.add_parser("grpo", help="Run the GRPO training script", dataclass_types=dataclass_types)
    else:
        parser = TrlParser(dataclass_types)
    return parser

def print_and_save_args(args, name, output_dir=None):
    args_dict = {}
    if hasattr(args, '__dict__'):
        for key, value in vars(args).items():
            # 处理不可序列化的对象
            try:
                json.dumps(value)
                args_dict[key] = value
            except (TypeError, ValueError):
                args_dict[key] = str(value)
    else:
        args_dict = str(args)
    
    # 保存到文件
    if output_dir:
        output_path = Path(output_dir) / f"{name.lower().replace(' ', '_')}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(args_dict, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved to: {output_path}")


def resolve_grpo_resume_checkpoint(resume_from_checkpoint, output_dir: str):
    if resume_from_checkpoint is None:
        return None

    if isinstance(resume_from_checkpoint, bool):
        if not resume_from_checkpoint:
            return False
        checkpoint = get_last_checkpoint(output_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint-* directory found in output_dir={output_dir}")
        return checkpoint

    value = str(resume_from_checkpoint).strip()
    if value == "" or value.lower() in {"false", "none", "null"}:
        return False
    if value.lower() in {"true", "latest"}:
        checkpoint = get_last_checkpoint(output_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint-* directory found in output_dir={output_dir}")
        return checkpoint

    path = Path(value)
    if not path.is_absolute() and not path.exists():
        path = Path(output_dir) / value
    if not path.exists():
        raise FileNotFoundError(f"GRPO resume checkpoint not found: {path}")
    return str(path)


def print_resume_checkpoint_diagnostics(checkpoint: str):
    path = Path(checkpoint)
    trainer_state_path = path / "trainer_state.json"
    expected = [
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    ]
    present = [name for name in expected if (path / name).exists()]
    missing = [name for name in expected if name not in present]
    deepspeed_state_dirs = sorted(p.name for p in path.glob("global_step*") if p.is_dir())
    print(f"🔁 Resolved GRPO resume checkpoint: {path}")
    print(f"🔁 Resume files present: {present}")
    if trainer_state_path.exists():
        with trainer_state_path.open() as f:
            trainer_state = json.load(f)
        print(
            "🔁 trainer_state: "
            f"global_step={trainer_state.get('global_step')}, "
            f"epoch={trainer_state.get('epoch')}, "
            f"max_steps={trainer_state.get('max_steps')}"
        )
    if deepspeed_state_dirs:
        print(f"🔁 DeepSpeed state dirs: {deepspeed_state_dirs[:3]}")
    if missing:
        print(
            "⚠️ Resume checkpoint is missing standard Trainer state files: "
            f"{missing}. If this is a DeepSpeed checkpoint, optimizer/scheduler "
            "state may be stored under global_step* instead."
        )

if __name__ == "__main__":
    parser = make_parser()
    # When using the trl cli, this script may be run with additional arguments, corresponding accelerate arguments.
    # To ensure that their parsing does not interfere with the script arguments, parse the arguments with
    # `return_remaining_strings=True`, then ignore the remaining strings.
    script_args, training_args, model_args, dataset_args, _ = parser.parse_args_and_config(
        return_remaining_strings=True
    )
    output_dir = getattr(training_args, 'output_dir', 'outputs/grpo/Qwen2_5-0.5B-grpo')
    
    if script_args.print_args:
        print_and_save_args(script_args, "Script Arguments", output_dir)
        print_and_save_args(training_args, "Training Arguments", output_dir)
        print_and_save_args(model_args, "Model Arguments", output_dir)
        print_and_save_args(dataset_args, "Dataset Arguments", output_dir)

    main(script_args, training_args, model_args, dataset_args)
