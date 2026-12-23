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
"""PyTorch-to-JAX bridge of the Qwen4Exp MoE block to tokamax's routing MoE."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
from tokamax._src.ops.experimental.routing_moe.combine import kernel as combine_kernel
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import (
    out_format as out_format_lib,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config_lib
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import pipeline as gmm_pipeline
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.layer import config as moe_config_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular, plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack_kernel
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.sharding import Mesh


_ACC_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


def _resolve_weight_quant_dtype(name: str | None) -> jnp.dtype | None:
    """Resolves an optional logical weight dtype name to a numeric JAX dtype."""
    if name is None:
        return None
    if not name.strip():
        raise ValueError(f"Unsupported weight_quant_dtype {name!r}.")
    dtype = jnp.dtype(name)
    if not (jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)):
        raise ValueError(
            f"Unsupported weight_quant_dtype {name!r}; expected a numeric dtype."
        )
    return dtype


def _resolve_acc_dtype(name: str | None) -> jnp.dtype | None:
    """Resolves an optional GMM accumulator dtype name (bfloat16 or float32)."""
    if name is None:
        return None
    if not name.strip():
        raise ValueError(f"Unsupported acc_dtype {name!r}.")
    dtype = jnp.dtype(name)
    if dtype not in _ACC_DTYPES:
        raise ValueError(
            f"Unsupported acc_dtype {name!r}; expected bfloat16 or float32."
        )
    return dtype


def _merge_acc_dtype(
    moe_plan: plan.RoutingMoEPlan | None,
    acc_dtype: jnp.dtype | None,
) -> plan.RoutingMoEPlan | None:
    """Applies ``acc_dtype`` to ``moe_plan.gmm_plan`` when unset."""
    if acc_dtype is None:
        return moe_plan
    base_gmm = None if moe_plan is None else moe_plan.gmm_plan
    if base_gmm is not None and base_gmm.acc_dtype is not None:
        return moe_plan
    gmm_plan = (
        gmm_plan_lib.RoutingGmmPlan(acc_dtype=acc_dtype)
        if base_gmm is None
        else dataclasses.replace(base_gmm, acc_dtype=acc_dtype)
    )
    if moe_plan is None:
        return plan.RoutingMoEPlan(gmm_plan=gmm_plan)
    return dataclasses.replace(moe_plan, gmm_plan=gmm_plan)


def _outer_pipeline_with_ref_bitcast(
    metadata_in_ref: object,
    in_hbm_ref: object,
    out_hbm_ref: object,
    metadata_scratch: object,
    *,
    cfg: gmm_config_lib.RoutingGmmConfig,
    w_logical_dtype: jnp.dtype,
) -> None:
    """Zero-copy in-kernel HBM Ref bitcast for same-bitwidth carrier weights."""
    # Reinterprets e.g. f4e2m1fn HBM Ref -> s4 in 0 cycles with zero HBM copies.
    w_ref = in_hbm_ref.w  # pyrefly: ignore[missing-attribute]  # Tokamax PipelineInputs HBM ref
    w_cast = dataclasses.replace(w_ref, weight=w_ref.weight.bitcast(w_logical_dtype))
    w2_ref = in_hbm_ref.w2  # pyrefly: ignore[missing-attribute]  # Tokamax PipelineInputs HBM ref
    w2_cast = (
        None
        if w2_ref is None
        else dataclasses.replace(w2_ref, weight=w2_ref.weight.bitcast(w_logical_dtype))
    )
    rebound = dataclasses.replace(
        in_hbm_ref,  # pyrefly: ignore[bad-argument-type]  # Tokamax PipelineInputs dataclass
        w=w_cast,
        w2=w2_cast,
    )
    gmm_pipeline.outer_pipeline(
        metadata_in_ref,  # pyrefly: ignore[bad-argument-type]  # Tokamax Pallas ref
        rebound,
        out_hbm_ref,  # pyrefly: ignore[bad-argument-type]  # Tokamax Pallas ref
        metadata_scratch,  # pyrefly: ignore[bad-argument-type]  # Tokamax Pallas ref
        cfg=cfg,
    )


def _routing_gmm_logical(
    x: tk_arg.ActivationWrapper[jax.Array],
    w: tk_arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    *,
    w2: tk_arg.SingleWeightWrapper[jax.Array] | None,
    row_group: jax.Array | None,
    group_offset: jax.Array | None,
    gather: tk_arg.RoutingWrapper[jax.Array] | None,
    scatter: tk_arg.RoutingWrapper[jax.Array] | None,
    fuse_act: str | None,
    out_format: out_format_lib.ActivationFormatLike | None,
    custom_plan: gmm_plan_lib.RoutingGmmPlan | None,
    w_logical_dtype: jnp.dtype,
) -> tk_arg.ActivationWrapper[jax.Array]:
    """Invokes Tokamax routing_gmm with zero-copy HBM Ref bitcast to `w_logical_dtype`."""
    if jax.dtypes.itemsize_bits(w.weight.dtype) != jax.dtypes.itemsize_bits(
        w_logical_dtype
    ):
        raise ValueError(
            f"Weight carrier dtype {w.weight.dtype} and weight_quant_dtype "
            f"{w_logical_dtype} must have the same bitwidth."
        )
    w_spec = dataclasses.replace(w.spec, dtype=w_logical_dtype)
    w2_spec = None if w2 is None else dataclasses.replace(w2.spec, dtype=w_logical_dtype)
    gather_spec = None if gather is None else gather.spec
    scatter_spec = None if scatter is None else scatter.spec
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    size_ep = (
        1
        if (scatter_spec is None or scatter_spec.remote_axis is None)
        else jax.lax.axis_size(scatter_spec.remote_axis)
    )
    gmm_spec = gmm_spec_lib.RoutingGmmSpec(
        x=x.spec,
        w=w_spec,
        w2=w2_spec,
        gather=gather_spec,
        scatter=scatter_spec,
        num_global_groups=group_sizes.size,
        fuse_act=fuse_act,
        size_ep=size_ep,
        size_row_group=0 if row_group is None else row_group.size,
    )
    resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
        out_format,
        default_dtype=gmm_plan_lib.inter_dtype(x.spec),
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    resolved_plan = gmm_plan_lib.ResolvedGmmPlan.create(
        custom_plan,
        spec=gmm_spec,
        out_format=resolved_out_format,
        tpu_info=tpu_info,
    )
    if w2 is not None and not resolved_plan.fuse_up_and_down:
        w1_plan, w2_plan = gmm_kernel._unfused_plans(custom_plan, x.spec)  # noqa: SLF001  # Reuse Tokamax unfused plan split
        gmm1_res = _routing_gmm_logical(
            x=x,
            w=w,
            group_sizes=group_sizes,
            w2=None,
            row_group=row_group,
            group_offset=group_offset,
            gather=gather,
            scatter=None,
            fuse_act=fuse_act,
            out_format=None,
            custom_plan=w1_plan,
            w_logical_dtype=w_logical_dtype,
        )
        return _routing_gmm_logical(
            x=gmm1_res,
            w=w2,
            group_sizes=group_sizes,
            w2=None,
            row_group=row_group,
            group_offset=group_offset,
            gather=None,
            scatter=scatter,
            fuse_act=None,
            out_format=resolved_out_format,
            custom_plan=w2_plan,
            w_logical_dtype=w_logical_dtype,
        )

    cfg = gmm_config_lib.RoutingGmmConfig.create(
        spec=gmm_spec,
        out_format=resolved_out_format,
        plan=resolved_plan,
        tpu_info=tpu_info,
    )
    metadata_in, metadata_scratch, inputs, out = gmm_kernel._prepare_kernel_args(  # noqa: SLF001  # Reuse Tokamax HBM/SMEM prep
        x,
        w,
        w2,
        group_sizes,
        row_group=row_group,
        group_offset=group_offset,
        gather=gather,
        scatter=scatter,
        cfg=cfg,
    )
    remote = cfg.out.mode == gmm_config_lib.RoutingMode.REMOTE
    out_data = pl.kernel(
        functools.partial(
            _outer_pipeline_with_ref_bitcast,
            cfg=cfg,
            w_logical_dtype=w_logical_dtype,
        ),
        mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=cfg.tpu_info.num_cores),
        out_type=out,
        scratch_types=(metadata_scratch,),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
            disable_bounds_checks=True,
            collective_id=0 if remote else None,
            flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
        ),
        name=f"{cfg.kernel_name}_{w_logical_dtype.name}ref",
        metadata=cfg.kernel_metadata,
    )(metadata_in, inputs)
    return tk_arg.ActivationWrapper(data=out_data, scale=None, spec=cfg.out.spec)


def _routing_moe_local_logical(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    ep_shard_idx: jax.Array | None,
    *,
    cfg: moe_config_lib.RoutingMoEConfig,
    w_logical_dtype: jnp.dtype,
) -> jax.Array:
    """MPMD routing_moe body using zero-copy HBM Ref bitcast for `w1`/`w2`."""
    local_num_experts = w1.shape[0]
    topk = topk_indices.shape[-1]
    global_num_experts, group_offset, topk_indices, topk_weights = (
        modular._prepare_inputs(  # noqa: SLF001  # Reuse Tokamax EP shard prep
            topk_indices,
            topk_weights,
            ep_shard_idx,
            local_num_experts=local_num_experts,
            cfg=cfg,
        )
    )
    x_compact = pack_kernel.input_pack(x, cfg.gmm_in_format, plan=cfg.plan.pack_plan)
    if cfg.spec.use_sp and cfg.spec.reduction_axis:
        if cfg.plan.remote_scatter:
            x_compact, (topk_indices,) = packed_gather.all_gather_data(
                x_compact,
                (topk_indices,),
                axis_name=cfg.spec.reduction_axis,
            )
        else:
            x_compact, (topk_indices, topk_weights) = packed_gather.all_gather_data(
                x_compact,
                (topk_indices, topk_weights),
                axis_name=cfg.spec.reduction_axis,
            )
    topk_indices_flat = topk_indices.flatten()
    row_group, topk_argsort_indices = jax.lax.sort_key_val(
        topk_indices_flat,
        jnp.arange(topk_indices_flat.size, dtype=jnp.int32),
        is_stable=True,
    )
    group_sizes = jax.nn.one_hot(
        topk_indices_flat, global_num_experts, dtype=jnp.int32
    ).sum(axis=0)
    gmm_res = _routing_gmm_logical(
        x=x_compact,
        w=tk_arg.SingleWeightWrapper.create(w1, w1_scale, None, fused_gate_up=True),
        w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None),
        group_sizes=group_sizes,
        gather=tk_arg.RoutingWrapper.create(topk_argsort_indices // topk),
        scatter=tk_arg.RoutingWrapper.create(
            topk_argsort_indices,
            remote_axis=cfg.spec.ep_axis if cfg.plan.remote_scatter else None,
        ),
        fuse_act=cfg.spec.activation,
        out_format=cfg.gmm_out_format,
        group_offset=group_offset,
        row_group=row_group,
        custom_plan=cfg.plan.gmm_plan,
        w_logical_dtype=w_logical_dtype,
    )
    if cfg.plan.remote_scatter or not cfg.spec.ep_axis:
        out = combine_kernel.output_reduce_unpack(
            gmm_res, topk_weights, plan=cfg.plan.combine_plan
        )
    else:
        out = combine_kernel.output_reduce_unpack(
            gmm_res,
            topk_weights,
            topk_indices,
            group_offset,
            local_num_experts,
            plan=cfg.plan.combine_plan,
        )
    match cfg.output_collective:
        case moe_config_lib.OutputCollective.NONE:
            return out
        case moe_config_lib.OutputCollective.ALL_GATHER:
            return jax.lax.all_gather(
                out, axis_name=cfg.spec.reduction_axis, axis=0, tiled=True
            )
        case moe_config_lib.OutputCollective.REDUCE_SCATTER:
            return jax.lax.psum_scatter(
                out,
                axis_name=cfg.spec.reduction_axis,
                scatter_dimension=0,
                tiled=True,
            )
        case moe_config_lib.OutputCollective.ALL_REDUCE:
            return jax.lax.psum(out, axis_name=cfg.spec.reduction_axis)


def _routing_moe_with_logical_dtype(
    hidden_states: jnp.ndarray,
    topk_weights: jnp.ndarray,
    topk_indices: jnp.ndarray,
    w1: jnp.ndarray,
    w2: jnp.ndarray,
    w1_scale: jnp.ndarray | None,
    w2_scale: jnp.ndarray | None,
    ep_shard_idx: jnp.ndarray | None,
    *,
    mesh: Mesh,
    spec: moe_spec.RoutingMoESpec,
    moe_plan: plan.RoutingMoEPlan | None,
    w_logical_dtype: jnp.dtype,
) -> jnp.ndarray:
    """Runs Tokamax routing_moe with zero-copy in-kernel `w_logical_dtype` bitcast."""
    w1_w = tk_arg.SingleWeightWrapper.create(w1, w1_scale, None, fused_gate_up=True)
    w2_w = tk_arg.SingleWeightWrapper.create(w2, w2_scale, None, fused_gate_up=False)
    w1_spec = dataclasses.replace(w1_w.spec, dtype=w_logical_dtype)
    w2_spec = dataclasses.replace(w2_w.spec, dtype=w_logical_dtype)
    x_spec = tensor_spec.ActivationSpec(
        row_size=hidden_states.shape[0],
        col_size=hidden_states.shape[1],
        dtype=hidden_states.dtype,
        quant=None,
    )
    mspec = moe_spec.RoutingMoESpec.create(
        x=x_spec,
        topk=topk_indices.shape[1],
        w1=w1_spec,
        w2=w2_spec,
        activation=spec.activation,
        mesh=mesh,
        ep_axis=spec.ep_axis,
        tp_axis=spec.tp_axis,
        use_sp=spec.use_sp,
        reduce_output=spec.reduce_output,
    )
    resolved_plan = plan.ResolvedMoEPlan.create(
        moe_plan,
        spec=mspec,
        tpu_info=extended_tpu_info.get_extended_tpu_info(mesh=mesh),
    )
    cfg = moe_config_lib.RoutingMoEConfig(spec=mspec, plan=resolved_plan)
    return jax.shard_map(
        functools.partial(
            _routing_moe_local_logical,
            cfg=cfg,
            w_logical_dtype=w_logical_dtype,
        ),
        mesh=mesh,
        in_specs=(
            mspec.act_pspec,
            mspec.act_pspec,
            mspec.act_pspec,
            mspec.w1_pspec,
            mspec.w2_pspec,
            mspec.w1_scale_pspec,
            mspec.w2_scale_pspec,
            mspec.ep_shard_idx_pspec,
        ),
        out_specs=mspec.out_pspec,
        check_vma=False,
    )(
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
        ep_shard_idx,
    )


def _representative_spec(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    reduce_output: bool,
) -> moe_spec.RoutingMoESpec:
    """Returns a representative layer spec for PartitionSpec resolution."""
    ep_size = 1 if ep_axis is None else mesh.shape[ep_axis]
    tp_size = 1 if tp_axis is None else mesh.shape[tp_axis]
    block = 128
    w2_blocks = 2 * tp_size if tp_axis is not None else 1
    match scale_ndim:
        case None:
            dtype = jnp.dtype(jnp.bfloat16)
            w1_quant = w2_quant = None
        case 3:
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            w1_quant = w2_quant = tensor_spec.BlockScaledQuantSpec(scale_rows=tp_size)
        case 4:
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            w1_quant = w2_quant = tensor_spec.SubchannelQuantSpec(
                block_size=block, is_replicated_scale=False
            )
        case _:
            raise ValueError(
                f"Unsupported scale_ndim={scale_ndim}; expected None, 3, or 4."
            )
    intermediate = block * w2_blocks

    def weight(
        in_size: int,
        out_size: int,
        quant: tensor_spec.WeightQuantSpec | None,
        *,
        fused_gate_up: bool,
    ) -> tensor_spec.WeightSpec:
        return tensor_spec.WeightSpec(
            group_size=ep_size,
            in_size=in_size,
            out_size=out_size,
            dtype=dtype,
            quant=quant,
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    return moe_spec.RoutingMoESpec.create(
        x=tensor_spec.ActivationSpec(
            row_size=ep_size * tp_size,
            col_size=block,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
        ),
        topk=1,
        w1=weight(block, 2 * intermediate, w1_quant, fused_gate_up=True),
        w2=weight(intermediate, block, w2_quant, fused_gate_up=False),
        activation=activation,
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
    )


def build_moe(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    moe_plan: plan.RoutingMoEPlan | None = None,
    remote_scatter: bool = False,
    weight_quant_dtype: str | None = None,
    acc_dtype: str | None = None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds the routed experts of a model as a function of torch tensors."""
    if remote_scatter:
        if moe_plan is not None:
            raise ValueError("Pass moe_plan or remote_scatter, not both.")
        moe_plan = plan.RoutingMoEPlan(remote_scatter=True)
    resolved_w_dtype = _resolve_weight_quant_dtype(weight_quant_dtype)
    resolved_acc_dtype = _resolve_acc_dtype(acc_dtype)
    effective_plan = _merge_acc_dtype(moe_plan, resolved_acc_dtype)
    return _build_moe_cached(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation=activation,
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        moe_plan=effective_plan,
        weight_quant_dtype=resolved_w_dtype,
    )


@functools.cache
def _build_moe_cached(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    moe_plan: plan.RoutingMoEPlan | None,
    weight_quant_dtype: jnp.dtype | None = None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Caches op registration per routing-MoE plan."""
    remote_scatter = moe_plan is not None and bool(moe_plan.remote_scatter)
    has_reduction = ep_axis is not None or tp_axis is not None
    reduce_output = not has_reduction or sequence_parallel or remote_scatter
    spec = _representative_spec(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation=activation,
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        reduce_output=reduce_output,
    )

    def routing_moe(
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray | None,
        w2_scale: jnp.ndarray | None,
        ep_shard_idx: jnp.ndarray | None,
    ) -> jnp.ndarray:
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: mesh=%s weight_quant_dtype=%s",
            hidden_states.shape,
            mesh,
            weight_quant_dtype,
        )
        if weight_quant_dtype is not None and w1.dtype != weight_quant_dtype:
            return _routing_moe_with_logical_dtype(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_indices=topk_indices,
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                ep_shard_idx=ep_shard_idx,
                mesh=mesh,
                spec=spec,
                moe_plan=moe_plan,
                w_logical_dtype=weight_quant_dtype,
            )
        return modular.routing_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=None,
            w2_bias=None,
            mesh=mesh,
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )

    plan_key = (moe_plan, weight_quant_dtype)
    plan_hash = hashlib.sha256(repr(plan_key).encode()).hexdigest()[:8]
    tokens = "sp" if sequence_parallel else "replicated"
    sharding = f"ep_{ep_axis or 'none'}_tp_{tp_axis or 'none'}"
    scales = f"scale{scale_ndim}d" if scale_ndim is not None else "unquant"
    name = hashed_op_name("pallas::qwen4_exp_moe", Path(modular.__file__).parents[1])
    name = f"{name}_{activation}_{tokens}_{sharding}_{scales}_{plan_hash}"
    op = pallas.jax_op(
        name,
        routing_moe,
        mesh=mesh,
        input_partition_specs=(
            spec.act_pspec,
            spec.act_pspec,
            spec.act_pspec,
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
        ),
        output_partition_specs=(spec.out_pspec,),
    )

    def fake(
        hidden_states: torch.Tensor, *_inputs: torch.Tensor | None
    ) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    op.register_fake(fake)

    def moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        ep_shard_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return op(
            hidden_states,
            topk_weights,
            topk_ids.to(torch.int32),
            w1,
            w2,
            w1_scale,
            w2_scale,
            None if ep_shard_idx is None else ep_shard_idx.reshape(1),
        )

    return moe, reduce_output
