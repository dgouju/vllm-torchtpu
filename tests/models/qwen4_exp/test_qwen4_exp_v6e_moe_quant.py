# Copyright 2026 Google LLC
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
"""Unit tests for v6e-native W8A8 INT8 and zero-copy W4A8 INT4 MoE support."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import pytest
import torch

from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8MoEMethodTPU,
    _get_moe_quant_config,
    _quantize_and_format_single_moe_weight,
    _requantize_expert_chunks,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.models.qwen4_exp.adapter.moe import (
    _merge_acc_dtype,
    _resolve_acc_dtype,
    _resolve_weight_quant_dtype,
)
from vllm_torchtpu.routing_moe_contract import RoutingMoEQuantMethod


def _unpack_fp4_carrier_as_signed_int4(w_f4: torch.Tensor) -> torch.Tensor:
    """Unpacks CPU float4_e2m1fn_x2 carrier [E, K, N//2] -> signed int8 [-8, 7] [E, K, N]."""
    raw = w_f4.view(torch.uint8)
    lo = (raw & 0x0F).to(torch.int8)
    hi = ((raw >> 4) & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack([lo, hi], dim=-1).reshape(*raw.shape[:-1], raw.shape[-1] * 2)


def _dummy_moe_config() -> SimpleNamespace:
    return SimpleNamespace(
        has_bias=False,
        intermediate_size=512,
        intermediate_size_per_partition=512,
        intermediate_size_per_partition_unpadded=512,
    )


def test_fp8_moe_method_implements_routing_moe_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = VllmFp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
    method = VllmFp8MoEMethodTPU(
        cfg, _dummy_moe_config(), prefix="model.layers.0.mlp.experts"
    )
    assert isinstance(method, RoutingMoEQuantMethod)
    assert method.routing_moe_scale_ndim == 4
    assert method.routing_moe_weight_quant_dtype is None
    assert method.routing_moe_acc_dtype is None

    method.enable_routing_moe_weight_carrier()

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "int8")
    assert method.routing_moe_weight_quant_dtype is None
    assert method.routing_moe_acc_dtype == "float32"

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "int4")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    assert method.routing_moe_weight_quant_dtype == "int4"
    assert method.routing_moe_acc_dtype == "float32"

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn")
    assert method.routing_moe_weight_quant_dtype is None
    assert method.routing_moe_acc_dtype is None


def test_mtp_prefix_stays_consistent_for_fp8_and_unquantized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "int4")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    monkeypatch.setenv("VLLM_TPU_MOE_REQUANT_MTP", "0")

    dtype_name, _, block_size = _get_moe_quant_config(
        "test", layer_prefix="mtp.layers.0.mlp.experts"
    )
    assert dtype_name == "float8_e4m3fn"
    assert block_size is None

    cfg = VllmFp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic")
    mtp_method = VllmFp8MoEMethodTPU(
        cfg, _dummy_moe_config(), prefix="mtp.layers.0.mlp.experts"
    )
    mtp_method.enable_routing_moe_weight_carrier()
    assert mtp_method.routing_moe_weight_quant_dtype is None
    assert mtp_method.routing_moe_acc_dtype is None

    monkeypatch.setenv("VLLM_TPU_MOE_REQUANT_MTP", "1")
    dtype_name_opt, _, block_size_opt = _get_moe_quant_config(
        "test", layer_prefix="mtp.layers.0.mlp.experts"
    )
    assert dtype_name_opt == "int4"
    assert block_size_opt == 256
    assert mtp_method.routing_moe_weight_quant_dtype == "int4"
    assert mtp_method.routing_moe_acc_dtype == "float32"


def test_unquantized_config_keeps_mtp_bf16_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    class _FakeRoutedExperts(RoutedExperts):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "experts")
    monkeypatch.setenv("VLLM_TPU_MOE_REQUANT_MTP", "0")

    unq_cfg = VllmUnquantizedConfig()
    monkeypatch.setattr(unq_cfg, "get_moe_config", lambda _layer: _dummy_moe_config())

    layer = _FakeRoutedExperts()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        main_method = unq_cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
        mtp_method = unq_cfg.get_quant_method(layer, "mtp.layers.0.mlp.experts")
        assert isinstance(main_method, VllmFp8MoEMethodTPU)
        assert main_method.prefix == "model.layers.3.mlp.experts"
        assert isinstance(mtp_method, VllmUnquantizedFusedMoEMethod)

        monkeypatch.setenv("VLLM_TPU_MOE_REQUANT_MTP", "1")
        mtp_method_quant = unq_cfg.get_quant_method(layer, "mtp.layers.0.mlp.experts")
        assert isinstance(mtp_method_quant, VllmFp8MoEMethodTPU)


def test_int4_fp4_carrier_quantization_mse_clip_and_chunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    # Create heavy-tailed weights [E=4, N=256 (128-aligned half), K=512] so MSE clip search measurably wins.
    w = torch.randn(4, 256, 512, dtype=torch.float32) * 0.05
    w[:, :, 0] *= 10.0  # outlier channel per row

    monkeypatch.setenv("MOE_REQUANTIZE_INT4_CLIP_SEARCH", "0")
    w_rtn, s_rtn = _quantize_and_format_single_moe_weight(
        w,
        name="w13",
        quant_dtype=torch.int8,
        block_size=256,
        desired_quant_dtype="int4",
        use_fp4_carrier=True,
    )
    assert w_rtn.dtype == torch.float4_e2m1fn_x2
    assert tuple(w_rtn.shape) == (4, 512, 128)
    assert tuple(s_rtn.shape) == (4, 2, 1, 256)

    q_rtn = _unpack_fp4_carrier_as_signed_int4(w_rtn).to(torch.float32)
    deq_rtn = (q_rtn.reshape(4, 2, 256, 256) * s_rtn).reshape(4, 512, 256).transpose(1, 2)
    mse_rtn = float((deq_rtn - w).square().mean())

    monkeypatch.setenv("MOE_REQUANTIZE_INT4_CLIP_SEARCH", "1")
    w_clip, s_clip = _quantize_and_format_single_moe_weight(
        w,
        name="w13",
        quant_dtype=torch.int8,
        block_size=256,
        desired_quant_dtype="int4",
        use_fp4_carrier=True,
    )
    q_clip = _unpack_fp4_carrier_as_signed_int4(w_clip).to(torch.float32)
    deq_clip = (q_clip.reshape(4, 2, 256, 256) * s_clip).reshape(4, 512, 256).transpose(1, 2)
    mse_clip = float((deq_clip - w).square().mean())
    assert mse_clip < mse_rtn * 0.85

    # Multi-chunk requantization must match single-chunk bit-for-bit.
    monkeypatch.setenv("TPU_MOE_REQUANT_CHUNK_BYTES", str(256 * 512 * 4 * 2))
    w_chunked, s_chunked = _requantize_expert_chunks(
        w,
        None,
        lambda x, _s: x,
        None,
        name="w13",
        quant_dtype=torch.int8,
        block_size=256,
        desired_quant_dtype="int4",
        use_fp4_carrier=True,
    )
    assert w_chunked.dtype == torch.float4_e2m1fn_x2
    assert torch.equal(w_chunked.view(torch.uint8), w_clip.view(torch.uint8))
    assert s_chunked is not None and torch.equal(s_chunked, s_clip)


def test_adapter_dtype_resolvers_and_plan_merge() -> None:
    assert _resolve_weight_quant_dtype(None) is None
    assert _resolve_weight_quant_dtype("int4") == jnp.dtype(jnp.int4)
    with pytest.raises(ValueError):
        _resolve_weight_quant_dtype("")

    assert _resolve_acc_dtype(None) is None
    assert _resolve_acc_dtype("float32") == jnp.dtype(jnp.float32)
    assert _resolve_acc_dtype("bfloat16") == jnp.dtype(jnp.bfloat16)
    with pytest.raises(ValueError):
        _resolve_acc_dtype("int32")

    merged = _merge_acc_dtype(None, jnp.dtype(jnp.float32))
    assert merged is not None
    assert merged.gmm_plan is not None
    assert merged.gmm_plan.acc_dtype == jnp.dtype(jnp.float32)
