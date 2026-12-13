#PYTHONPATH=src pytest -q tests/test_metis_quant_cache.py

from types import SimpleNamespace

import pytest
import torch

from Metis.Metis.bitlinear import BitLinear, LinearLowbit, LinearLowbitFunction
from Metis.Metis.quant import (
    Cast2Fp32,
    Cast2NVFp4e2m1BlockNOSR,
    nvfp4_nosr_qdq_compile_status,
)
from grpo.grpo import MetisArgs, refresh_metis_weight_versions, replace_linear_with_metis


def test_quantize_dequantize_matches_existing_sequence():
    x = torch.randn(4, 32)
    scalar = Cast2NVFp4e2m1BlockNOSR.get_scalar(x)
    expected = Cast2NVFp4e2m1BlockNOSR.rquant(
        Cast2NVFp4e2m1BlockNOSR.quant(x, scalar), scalar
    )

    actual = Cast2NVFp4e2m1BlockNOSR.quantize_dequantize(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile NVFP4 test requires CUDA")
def test_compiled_qdq_matches_eager_fused_qdq():
    x = torch.randn(8, 16, 128, device="cuda", dtype=torch.bfloat16)
    Cast2NVFp4e2m1BlockNOSR.compile_quantize_dequantize = False
    expected = Cast2NVFp4e2m1BlockNOSR.quantize_dequantize(x)

    Cast2NVFp4e2m1BlockNOSR.compile_quantize_dequantize = True
    try:
        actual = Cast2NVFp4e2m1BlockNOSR.quantize_dequantize(x)
    finally:
        Cast2NVFp4e2m1BlockNOSR.compile_quantize_dequantize = False

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert nvfp4_nosr_qdq_compile_status() == "validated"


def test_weight_cache_reuses_then_invalidates_after_parameter_update():
    class CountingQuant(Cast2Fp32):
        calls = 0

        @classmethod
        def quantize_dequantize(cls, value):
            cls.calls += 1
            return value.detach().clone()

    args = SimpleNamespace(device="cpu", cache_quantized_weight=True)
    layer = LinearLowbit(16, 8, bias=False, args=args)
    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = Cast2Fp32
    LinearLowbitFunction.q_forward_weight = CountingQuant
    LinearLowbitFunction.enable_activation_svd = False
    LinearLowbitFunction.enable_nv_recipe = False

    x = torch.randn(2, 3, 16, requires_grad=True)
    layer(x).sum().backward()
    assert layer.weight.grad is not None

    layer(x.detach())
    assert CountingQuant.calls == 1

    with torch.no_grad():
        layer.weight.add_(0.1)
    layer(x.detach())
    assert CountingQuant.calls == 2

    # ZeRO writes through parameter storage without bumping the tensor version.
    layer.weight.data.add_(0.1)
    layer(x.detach())
    assert CountingQuant.calls == 2

    refresh_metis_weight_versions(layer)
    layer(x.detach())
    assert CountingQuant.calls == 3


def test_mean_activation_path_uses_quantize_dequantize():
    class CountingQuant(Cast2Fp32):
        calls = 0

        @classmethod
        def quantize_dequantize(cls, value):
            cls.calls += 1
            return value

        @classmethod
        def get_scalar(cls, value):
            raise AssertionError("mean activation path must use fused QDQ")

    x = torch.randn(2, 3, 16)
    output = LinearLowbitFunction.svd_quant(
        x,
        quant_func=CountingQuant,
        metis_mode="mean",
        mean_cache={},
        cache_key="test",
    )

    assert output.shape == x.shape
    assert CountingQuant.calls == 1


def test_block_hadamard_roundtrip_supports_non_power_of_two_hidden_size():
    x = torch.randn(2, 3, 1536)

    transformed = LinearLowbitFunction._apply_hadamard_blocks(x, inverse=False)
    actual = LinearLowbitFunction._apply_hadamard_blocks(transformed, inverse=True)

    torch.testing.assert_close(actual, x, rtol=1e-5, atol=1e-5)


def test_block_hadamard_roundtrip_respects_small_workspace_budget():
    # With 16-wide RHT tiles, a 1 MiB budget forces multiple fallback GEMM
    # chunks while preserving the exact inverse relation.
    x = torch.randn(64, 1536)
    original_budget = LinearLowbitFunction.hadamard_workspace_mb
    LinearLowbitFunction.hadamard_workspace_mb = 1
    try:
        transformed = LinearLowbitFunction._apply_hadamard_blocks(x, inverse=False)
        actual = LinearLowbitFunction._apply_hadamard_blocks(transformed, inverse=True)
    finally:
        LinearLowbitFunction.hadamard_workspace_mb = original_budget

    torch.testing.assert_close(actual, x, rtol=1e-5, atol=1e-5)


def test_direct_fp4_forward_path_remains_available_with_nv_rht_enabled():
    x = torch.randn(2, 3, 1536)
    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = Cast2Fp32
    LinearLowbitFunction.enable_activation_svd = False
    LinearLowbitFunction.enable_nv_recipe = True
    try:
        actual = LinearLowbitFunction.quantize_input(x)
    finally:
        LinearLowbitFunction.enable_nv_recipe = False

    torch.testing.assert_close(actual, x, rtol=1e-5, atol=1e-5)


def test_nv_rht_is_limited_to_wgrad_operands_and_preserves_identity_qdq():
    args = SimpleNamespace(device="cpu", cache_quantized_weight=False)
    layer = LinearLowbit(16, 16, bias=False, args=args)
    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = Cast2Fp32
    LinearLowbitFunction.q_forward_weight = Cast2Fp32
    LinearLowbitFunction.q_backward_input = Cast2Fp32
    LinearLowbitFunction.q_backward_outputgrad = Cast2Fp32
    LinearLowbitFunction.enable_activation_svd = False
    LinearLowbitFunction.enable_backward_svd = False
    LinearLowbitFunction.enable_nv_recipe = True
    LinearLowbitFunction.hadamard_backend = "torch_gemm"
    LinearLowbitFunction.hadamard_tile_size = 16

    x = torch.randn(2, 3, 16, requires_grad=True)
    try:
        layer(x).sum().backward()
    finally:
        LinearLowbitFunction.enable_nv_recipe = False

    expected_weight_grad = torch.ones(16, 1) @ x.detach().reshape(-1, 16).sum(dim=0, keepdim=True)
    torch.testing.assert_close(layer.weight.grad, expected_weight_grad, rtol=1e-5, atol=1e-5)


def test_replace_linear_does_not_split_when_forward_svd_disabled():
    model = torch.nn.Sequential(torch.nn.Linear(16, 8, bias=False))
    args = MetisArgs(enable_forward_svd=False)
    args.device = "cpu"

    replaced = replace_linear_with_metis(
        model,
        dtype=torch.float32,
        metis_args=args,
        target_modules=["0"],
        compute_dtype=torch.float32,
    )
    layer = replaced[0]

    assert isinstance(layer.warmup_linear, LinearLowbit)
    assert layer.vlinear is None
    assert layer.ulinear is None
    assert layer.s is None
    assert not layer.is_svd_quant


def test_bitlinear_svd_branches_share_one_quantized_activation():
    class CountingActivationQuant(Cast2Fp32):
        calls = 0

        @classmethod
        def quantize_dequantize(cls, value):
            cls.calls += 1
            return value

    args = SimpleNamespace(
        device="cpu",
        cache_quantized_weight=False,
        forward_svd_rank=4,
    )
    layer = BitLinear.__new__(BitLinear)
    torch.nn.Module.__init__(layer)
    layer.args = args
    layer.is_svd_quant = True
    layer.mean_cache = {}
    layer.activation_group = None
    layer.layer_name = "test.layer"
    layer.vlinear = LinearLowbit(16, 4, bias=False, args=args)
    layer.ulinear = torch.nn.Linear(4, 8, bias=False)
    layer.warmup_linear = LinearLowbit(16, 8, bias=False, args=args)
    layer.s = torch.nn.Parameter(torch.ones(4))

    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = CountingActivationQuant
    LinearLowbitFunction.q_forward_weight = Cast2Fp32
    LinearLowbitFunction.q_backward_outputgrad = Cast2Fp32
    LinearLowbitFunction.enable_activation_svd = True
    LinearLowbitFunction.activation_lowrank_svd = 4
    LinearLowbitFunction.activation_lowrank_niter = 0
    LinearLowbitFunction.activation_broadcast_dim = -1
    LinearLowbitFunction.tp_simulate = False
    LinearLowbitFunction.tp_parts = 1
    LinearLowbitFunction.metis_mode = "mean"
    LinearLowbitFunction.enable_nv_recipe = False
    LinearLowbitFunction.enable_backward_svd = False

    x = torch.randn(2, 3, 16, requires_grad=True)
    layer(x).sum().backward()

    assert CountingActivationQuant.calls == 1
    assert x.grad is not None
    assert layer.vlinear.weight.grad is not None
    assert layer.warmup_linear.weight.grad is not None


def test_projection_group_reuses_quantized_activation():
    class CountingActivationQuant(Cast2Fp32):
        calls = 0

        @classmethod
        def quantize_dequantize(cls, value):
            cls.calls += 1
            return value

    args = SimpleNamespace(
        device="cpu",
        cache_quantized_weight=False,
        forward_svd_rank=4,
    )
    group = {
        "name": "test.attention.qkv",
        "mean_cache": {},
        "input_ref": None,
        "quantized_input": None,
    }

    def make_layer(name):
        layer = BitLinear.__new__(BitLinear)
        torch.nn.Module.__init__(layer)
        layer.args = args
        layer.is_svd_quant = True
        layer.mean_cache = {}
        layer.activation_group = group
        layer.layer_name = name
        layer.vlinear = LinearLowbit(16, 4, bias=False, args=args)
        layer.ulinear = torch.nn.Linear(4, 8, bias=False)
        layer.warmup_linear = LinearLowbit(16, 8, bias=False, args=args)
        layer.s = torch.nn.Parameter(torch.ones(4))
        return layer

    q_proj = make_layer("test.attention.q_proj")
    k_proj = make_layer("test.attention.k_proj")
    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = CountingActivationQuant
    LinearLowbitFunction.q_forward_weight = Cast2Fp32
    LinearLowbitFunction.q_backward_outputgrad = Cast2Fp32
    LinearLowbitFunction.enable_activation_svd = True
    LinearLowbitFunction.activation_lowrank_svd = 4
    LinearLowbitFunction.activation_lowrank_niter = 0
    LinearLowbitFunction.activation_broadcast_dim = -1
    LinearLowbitFunction.tp_simulate = False
    LinearLowbitFunction.tp_parts = 1
    LinearLowbitFunction.metis_mode = "mean"
    LinearLowbitFunction.enable_nv_recipe = False
    LinearLowbitFunction.enable_backward_svd = False

    x = torch.randn(2, 3, 16, requires_grad=True)
    (q_proj(x).sum() + k_proj(x).sum()).backward()

    assert CountingActivationQuant.calls == 1
    assert x.grad is not None
    assert q_proj.vlinear.weight.grad is not None
    assert k_proj.vlinear.weight.grad is not None


def test_rollout_merged_weight_cache_reuses_and_invalidates():
    args = SimpleNamespace(
        device="cpu",
        cache_quantized_weight=True,
        forward_svd_rank=4,
    )
    layer = BitLinear.__new__(BitLinear)
    torch.nn.Module.__init__(layer)
    layer.args = args
    layer.is_svd_quant = True
    layer.mean_cache = {}
    layer.activation_group = None
    layer._merged_rollout_weight_cache = None
    layer.layer_name = "test.layer"
    layer.vlinear = LinearLowbit(16, 4, bias=False, args=args)
    layer.ulinear = torch.nn.Linear(4, 8, bias=False)
    layer.warmup_linear = LinearLowbit(16, 8, bias=True, args=args)
    layer.s = torch.nn.Parameter(torch.ones(4))

    LinearLowbitFunction.compute_dtype = torch.float32
    LinearLowbitFunction.q_forward_input = Cast2Fp32
    LinearLowbitFunction.q_forward_weight = Cast2Fp32
    LinearLowbitFunction.enable_activation_svd = True
    LinearLowbitFunction.activation_lowrank_svd = 4
    LinearLowbitFunction.activation_lowrank_niter = 0
    LinearLowbitFunction.activation_broadcast_dim = -1
    LinearLowbitFunction.tp_simulate = False
    LinearLowbitFunction.tp_parts = 1
    LinearLowbitFunction.metis_mode = "mean"
    LinearLowbitFunction.enable_nv_recipe = False

    x = torch.randn(2, 3, 16)
    try:
        with torch.no_grad():
            BitLinear.rollout_merge_active = False
            expected = layer(x)
            BitLinear.rollout_merge_active = True
            actual = layer(x)
            first_weight = layer._get_merged_rollout_weight(torch.float32)
            second_weight = layer._get_merged_rollout_weight(torch.float32)
            layer.s.add_(0.1)
            updated_weight = layer._get_merged_rollout_weight(torch.float32)
    finally:
        BitLinear.rollout_merge_active = False

    torch.testing.assert_close(actual, expected)
    assert first_weight is second_weight
    assert updated_weight is not first_weight
