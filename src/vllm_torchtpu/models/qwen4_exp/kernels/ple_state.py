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
"""Pure JAX and Pallas Mosaic TPU kernels for packing per-request PLE state in a KV pool."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Sequence

# TPU HBM flushes subnormal bf16 and canonicalizes fp8 NaN bit patterns, so
# raw values are split into planar 4-bit nibbles (0..15) rather than bit-cast
# directly.
_NIBBLE_BITS = 4
_MATRIX_NDIM = 2
_WINDOW_NDIM = 3
_POOL_NDIM = 5
_PALLAS_MAX_DEDUP_ENTRIES = 256


def pages_per_block(
    *,
    pool_shape: Sequence[int],
    block_size: int,
    is_lbhnc: bool = False,
) -> int:
    """Kernel pages per scheduler block of a per-region 5-D attention pool."""
    if len(pool_shape) != _POOL_NDIM:
        raise NotImplementedError(
            f"Qwen4Exp PLE state needs a per-region 5-D pool, got {pool_shape}."
        )
    page_tokens = pool_shape[-1] if is_lbhnc else pool_shape[1]
    if block_size % page_tokens:
        raise ValueError(
            f"Block size {block_size} is not a multiple of the pool's "
            f"{page_tokens}-token pages."
        )
    return block_size // page_tokens


def _can_use_pallas_fp8_ple(
    pool: jax.Array,
    pages_per_block: int,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> bool:
    """Whether the fused Pallas Mosaic TPU FP8 nibble DMA path applies."""
    if jax.default_backend() != "tpu":
        return False
    if pool.ndim != _POOL_NDIM or pool.dtype != jnp.float8_e4m3fn:
        return False
    if pool.shape[2:] != (1, 4, 256):
        return False
    if jnp.dtype(window_dtype) != jnp.bfloat16:
        return False
    if pages_per_block != 1:
        return False
    win_elems = math.prod(window_shape)
    if win_elems <= 0 or win_elems % (8 * 1024) != 0:
        return False
    if not (0 < context_len <= 32):
        return False
    plane_rows = win_elems // 1024
    rows_needed = plane_rows * 4 + 8
    return pool.shape[1] >= rows_needed


def _pallas_ple_fused_read(
    pool: jax.Array,
    block_ids: jax.Array,
    *,
    pages_per_block: int,
    window_shape: tuple[int, int],
    context_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Double-buffered fused Pallas DMA gather + IEEE fp8 nibble decode."""
    B = block_ids.shape[0]
    page_size = pool.shape[1]
    plane_rows = math.prod(window_shape) // 1024
    win_rows_total = plane_rows * 4
    rows_to_read = win_rows_total + 8
    ctx_nibbles = context_len * 8

    def kernel(
        block_ids_ref,
        pool_hbm_ref,
        win_out_hbm_ref,
        ctx_out_hbm_ref,
        in_vmem_x2,
        win_vmem_x2,
        ctx_vmem_x2,
        sems,
    ):
        flat_pool = pool_hbm_ref.reshape(
            pool_hbm_ref.shape[0] * page_size, 1, 4, 256
        )

        def start_read(step, buf):
            blk = block_ids_ref[step]
            src_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                flat_pool.at[pl.ds(src_row, rows_to_read)],
                in_vmem_x2.at[buf],
                sems.at[0, buf],
            ).start()

        def wait_read(step, buf):
            blk = block_ids_ref[step]
            src_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                flat_pool.at[pl.ds(src_row, rows_to_read)],
                in_vmem_x2.at[buf],
                sems.at[0, buf],
            ).wait()

        def start_write(step, buf):
            pltpu.make_async_copy(
                win_vmem_x2.at[buf], win_out_hbm_ref.at[step], sems.at[1, buf]
            ).start()
            pltpu.make_async_copy(
                ctx_vmem_x2.at[buf], ctx_out_hbm_ref.at[step], sems.at[2, buf]
            ).start()

        def wait_write(step, buf):
            pltpu.make_async_copy(
                win_vmem_x2.at[buf], win_out_hbm_ref.at[step], sems.at[1, buf]
            ).wait()
            pltpu.make_async_copy(
                ctx_vmem_x2.at[buf], ctx_out_hbm_ref.at[step], sems.at[2, buf]
            ).wait()

        def _fp8_u32_to_nib(u8):
            # Exact IEEE-754 float8_e4m3fn -> integer [0..15] decode without software fp8 cast.
            f = pltpu.bitcast(
                jnp.where(u8 == 0, jnp.uint32(0), (u8 << 20) + jnp.uint32(0x3C000000)),
                jnp.float32,
            )
            return f.astype(jnp.int32).astype(jnp.uint32)

        if B > 0:
            start_read(0, 0)

            @pl.loop(0, B, unroll=False)
            def _body(step):
                buf = step & 1
                next_buf = buf ^ 1

                @pl.when(step + 1 < B)
                def _prefetch():
                    start_read(step + 1, next_buf)

                wait_read(step, buf)

                @pl.when(step >= 2)
                def _wait_prev_same_buf():
                    wait_write(step - 2, buf)

                in_u32 = (
                    in_vmem_x2.bitcast(jnp.uint32)
                    .at[buf]
                    .reshape(rows_to_read, 256)
                )
                acc0 = jnp.zeros((plane_rows, 256), dtype=jnp.uint32)
                acc1 = jnp.zeros((plane_rows, 256), dtype=jnp.uint32)
                acc2 = jnp.zeros((plane_rows, 256), dtype=jnp.uint32)
                acc3 = jnp.zeros((plane_rows, 256), dtype=jnp.uint32)
                for k in range(4):
                    w = in_u32[pl.ds(k * plane_rows, plane_rows), :]
                    sh = 4 * k
                    acc0 = acc0 | (_fp8_u32_to_nib(w & 0xFF) << sh)
                    acc1 = acc1 | (_fp8_u32_to_nib((w >> 8) & 0xFF) << sh)
                    acc2 = acc2 | (_fp8_u32_to_nib((w >> 16) & 0xFF) << sh)
                    acc3 = acc3 | (_fp8_u32_to_nib((w >> 24) & 0xFF) << sh)

                b0 = pltpu.bitcast(acc0.astype(jnp.uint16), jnp.bfloat16)
                b1 = pltpu.bitcast(acc1.astype(jnp.uint16), jnp.bfloat16)
                b2 = pltpu.bitcast(acc2.astype(jnp.uint16), jnp.bfloat16)
                b3 = pltpu.bitcast(acc3.astype(jnp.uint16), jnp.bfloat16)
                win_vmem_x2[buf] = jnp.concatenate([b0, b1, b2, b3], axis=1)
                ctx_vmem_x2[buf] = in_u32[pl.ds(win_rows_total, 8), :]
                start_write(step, buf)

            wait_write(B - 1, (B - 1) & 1)
            if B >= 2:
                wait_write(B - 2, (B - 2) & 1)

    win_2d, ctx_u32 = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((2, rows_to_read, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.VMEM((2, plane_rows, 1024), jnp.bfloat16),
                pltpu.VMEM((2, 8, 256), jnp.uint32),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(shape=(B, plane_rows, 1024), dtype=jnp.bfloat16),
            jax.ShapeDtypeStruct(shape=(B, 8, 256), dtype=jnp.uint32),
        ],
        name=f"ple_state_fused_read_r{rows_to_read}",
    )(block_ids.astype(jnp.int32), pool)
    ctx_fp8 = lax.bitcast_convert_type(
        ctx_u32[:, 0, :ctx_nibbles].astype(jnp.uint8), jnp.float8_e4m3fn
    )
    context = _decode_nibbles(ctx_fp8, jnp.int32, (context_len,))
    return win_2d.reshape(B, *window_shape), context


def _encode_ctx_block_u32(ctx_rows: jax.Array) -> jax.Array:
    N = ctx_rows.shape[0]
    ctx_bits = lax.bitcast_convert_type(ctx_rows, jnp.uint32)
    ctx_nibs = jnp.stack(
        [
            ((ctx_bits >> (_NIBBLE_BITS * k)) & 0xF).astype(jnp.float8_e4m3fn)
            for k in range(8)
        ],
        axis=1,
    ).reshape(N, -1)
    ctx_u8 = lax.bitcast_convert_type(ctx_nibs, jnp.uint8).astype(jnp.uint32)
    ctx_row_u32 = jnp.pad(ctx_u8, ((0, 0), (0, 256 - ctx_u8.shape[1])))[:, None, :]
    return jnp.pad(ctx_row_u32, ((0, 0), (0, 7), (0, 0)))


def _pallas_ple_fused_write_decode(
    pool: jax.Array,
    prev_windows: jax.Array,
    conv_input: jax.Array,
    ctx_rows: jax.Array,
    order: jax.Array,
    blocks: jax.Array,
    starts: jax.Array,
    num_valid: jax.Array,
    *,
    pages_per_block: int,
    unique_blocks: bool,
) -> jax.Array:
    """Decode-step fused Pallas write reading prev_windows[req, 1:] + conv_input[start]
    directly via async DMA for valid requests only (eliminates 37.7 MB gather_fusion).
    """
    num_reqs, win_len, channels = prev_windows.shape
    num_tokens = conv_input.shape[0]
    page_size = pool.shape[1]
    rows_per_step = channels // 1024  # 8 for channels=8192
    plane_rows = win_len * rows_per_step
    hist_rows = (win_len - 1) * rows_per_step
    win_rows_total = plane_rows * 4
    rows_to_write = win_rows_total + 8

    prev_2d = prev_windows.reshape(num_reqs, plane_rows, 1024)
    conv_2d = conv_input.astype(prev_windows.dtype).reshape(
        num_tokens, rows_per_step, 1024
    )
    ctx_block_u32 = _encode_ctx_block_u32(ctx_rows)
    safe_starts = jnp.clip(starts, 0, num_tokens - 1).astype(jnp.int32)

    def kernel(
        order_ref,
        blocks_ref,
        starts_ref,
        num_valid_ref,
        prev_hbm_ref,
        conv_hbm_ref,
        ctx_hbm_ref,
        pool_hbm_ref,
        out_pool_hbm_ref,
        win_vmem_x2,
        ctx_vmem_x2,
        out_vmem_x2,
        sems,
    ):
        del pool_hbm_ref
        flat_pool = out_pool_hbm_ref.reshape(
            out_pool_hbm_ref.shape[0] * page_size, 1, 4, 256
        )
        n_val = num_valid_ref[0]

        def start_read(step, buf):
            idx = order_ref[step]
            st = starts_ref[idx]
            pltpu.make_async_copy(
                prev_hbm_ref.at[idx, pl.ds(rows_per_step, hist_rows)],
                win_vmem_x2.at[buf, pl.ds(0, hist_rows)],
                sems.at[0, buf],
            ).start()
            pltpu.make_async_copy(
                conv_hbm_ref.at[st],
                win_vmem_x2.at[buf, pl.ds(hist_rows, rows_per_step)],
                sems.at[3, buf],
            ).start()
            pltpu.make_async_copy(
                ctx_hbm_ref.at[idx], ctx_vmem_x2.at[buf], sems.at[1, buf]
            ).start()

        def wait_read(step, buf):
            idx = order_ref[step]
            st = starts_ref[idx]
            pltpu.make_async_copy(
                prev_hbm_ref.at[idx, pl.ds(rows_per_step, hist_rows)],
                win_vmem_x2.at[buf, pl.ds(0, hist_rows)],
                sems.at[0, buf],
            ).wait()
            pltpu.make_async_copy(
                conv_hbm_ref.at[st],
                win_vmem_x2.at[buf, pl.ds(hist_rows, rows_per_step)],
                sems.at[3, buf],
            ).wait()
            pltpu.make_async_copy(
                ctx_hbm_ref.at[idx], ctx_vmem_x2.at[buf], sems.at[1, buf]
            ).wait()

        def start_write(step, buf):
            idx = order_ref[step]
            blk = blocks_ref[idx]
            dst_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                out_vmem_x2.at[buf],
                flat_pool.at[pl.ds(dst_row, rows_to_write)],
                sems.at[2, buf],
            ).start()

        def wait_write(step, buf):
            idx = order_ref[step]
            blk = blocks_ref[idx]
            dst_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                out_vmem_x2.at[buf],
                flat_pool.at[pl.ds(dst_row, rows_to_write)],
                sems.at[2, buf],
            ).wait()

        def _nib_to_fp8_u32(n):
            fb = pltpu.bitcast(n.astype(jnp.float32), jnp.uint32)
            return jnp.where(
                n == 0, jnp.uint32(0), (fb - jnp.uint32(0x3C000000)) >> 20
            )

        @pl.when(n_val > 0)
        def _run():
            start_read(0, 0)

            @pl.loop(0, n_val, unroll=False)
            def _body(step):
                buf = step & 1
                next_buf = buf ^ 1

                @pl.when(step + 1 < n_val)
                def _prefetch():
                    start_read(step + 1, next_buf)

                wait_read(step, buf)

                if unique_blocks:

                    @pl.when(step >= 2)
                    def _wait_same():
                        wait_write(step - 2, buf)

                w_u16 = pltpu.bitcast(win_vmem_x2[buf], jnp.uint16).astype(jnp.uint32)
                p0 = w_u16[:, 0:256]
                p1 = w_u16[:, 256:512]
                p2 = w_u16[:, 512:768]
                p3 = w_u16[:, 768:1024]
                out_u32 = (
                    out_vmem_x2.bitcast(jnp.uint32)
                    .at[buf]
                    .reshape(rows_to_write, 256)
                )
                for k in range(4):
                    sh = 4 * k
                    b0 = _nib_to_fp8_u32((p0 >> sh) & 0xF)
                    b1 = _nib_to_fp8_u32((p1 >> sh) & 0xF)
                    b2 = _nib_to_fp8_u32((p2 >> sh) & 0xF)
                    b3 = _nib_to_fp8_u32((p3 >> sh) & 0xF)
                    out_u32[pl.ds(k * plane_rows, plane_rows), :] = (
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    )
                out_u32[pl.ds(win_rows_total, 8), :] = ctx_vmem_x2[buf]

                if not unique_blocks:

                    @pl.when(step >= 1)
                    def _wait_prev():
                        wait_write(step - 1, next_buf)

                start_write(step, buf)

            wait_write(n_val - 1, (n_val - 1) & 1)
            if unique_blocks:

                @pl.when(n_val >= 2)
                def _wait_penult():
                    wait_write(n_val - 2, (n_val - 2) & 1)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((2, plane_rows, 1024), jnp.bfloat16),
                pltpu.VMEM((2, 8, 256), jnp.uint32),
                pltpu.VMEM((2, rows_to_write, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((4, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=pool.shape, dtype=pool.dtype),
        input_output_aliases={7: 0},
        name=f"ple_state_fused_write_dec_r{rows_to_write}",
    )(order, blocks, safe_starts, num_valid, prev_2d, conv_2d, ctx_block_u32, pool)


def _pallas_ple_fused_write(
    pool: jax.Array,
    win_rows: jax.Array,
    ctx_rows: jax.Array,
    order: jax.Array,
    blocks: jax.Array,
    num_valid: jax.Array,
    *,
    pages_per_block: int,
    unique_blocks: bool,
) -> jax.Array:
    """Fused Pallas Mosaic TPU IEEE fp8 nibble encode + in-place HBM scatter."""
    N = win_rows.shape[0]
    page_size = pool.shape[1]
    plane_rows = math.prod(win_rows.shape[1:]) // 1024
    win_rows_total = plane_rows * 4
    rows_to_write = win_rows_total + 8
    win_2d = win_rows.reshape(N, plane_rows, 1024)
    ctx_block_u32 = _encode_ctx_block_u32(ctx_rows)

    def kernel(
        order_ref,
        blocks_ref,
        num_valid_ref,
        win_hbm_ref,
        ctx_hbm_ref,
        pool_hbm_ref,
        out_pool_hbm_ref,
        win_vmem_x2,
        ctx_vmem_x2,
        out_vmem_x2,
        sems,
    ):
        del pool_hbm_ref
        flat_pool = out_pool_hbm_ref.reshape(
            out_pool_hbm_ref.shape[0] * page_size, 1, 4, 256
        )
        n_val = num_valid_ref[0]

        def start_read(step, buf):
            idx = order_ref[step]
            pltpu.make_async_copy(
                win_hbm_ref.at[idx], win_vmem_x2.at[buf], sems.at[0, buf]
            ).start()
            pltpu.make_async_copy(
                ctx_hbm_ref.at[idx], ctx_vmem_x2.at[buf], sems.at[1, buf]
            ).start()

        def wait_read(step, buf):
            idx = order_ref[step]
            pltpu.make_async_copy(
                win_hbm_ref.at[idx], win_vmem_x2.at[buf], sems.at[0, buf]
            ).wait()
            pltpu.make_async_copy(
                ctx_hbm_ref.at[idx], ctx_vmem_x2.at[buf], sems.at[1, buf]
            ).wait()

        def start_write(step, buf):
            idx = order_ref[step]
            blk = blocks_ref[idx]
            dst_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                out_vmem_x2.at[buf],
                flat_pool.at[pl.ds(dst_row, rows_to_write)],
                sems.at[2, buf],
            ).start()

        def wait_write(step, buf):
            idx = order_ref[step]
            blk = blocks_ref[idx]
            dst_row = blk * (pages_per_block * page_size)
            pltpu.make_async_copy(
                out_vmem_x2.at[buf],
                flat_pool.at[pl.ds(dst_row, rows_to_write)],
                sems.at[2, buf],
            ).wait()

        def _nib_to_fp8_u32(n):
            fb = pltpu.bitcast(n.astype(jnp.float32), jnp.uint32)
            return jnp.where(
                n == 0, jnp.uint32(0), (fb - jnp.uint32(0x3C000000)) >> 20
            )

        @pl.when(n_val > 0)
        def _run():
            start_read(0, 0)

            @pl.loop(0, n_val, unroll=False)
            def _body(step):
                buf = step & 1
                next_buf = buf ^ 1

                @pl.when(step + 1 < n_val)
                def _prefetch():
                    start_read(step + 1, next_buf)

                wait_read(step, buf)

                if unique_blocks:

                    @pl.when(step >= 2)
                    def _wait_same():
                        wait_write(step - 2, buf)

                w_u16 = pltpu.bitcast(win_vmem_x2[buf], jnp.uint16).astype(jnp.uint32)
                p0 = w_u16[:, 0:256]
                p1 = w_u16[:, 256:512]
                p2 = w_u16[:, 512:768]
                p3 = w_u16[:, 768:1024]
                out_u32 = (
                    out_vmem_x2.bitcast(jnp.uint32)
                    .at[buf]
                    .reshape(rows_to_write, 256)
                )
                for k in range(4):
                    sh = 4 * k
                    b0 = _nib_to_fp8_u32((p0 >> sh) & 0xF)
                    b1 = _nib_to_fp8_u32((p1 >> sh) & 0xF)
                    b2 = _nib_to_fp8_u32((p2 >> sh) & 0xF)
                    b3 = _nib_to_fp8_u32((p3 >> sh) & 0xF)
                    out_u32[pl.ds(k * plane_rows, plane_rows), :] = (
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    )
                out_u32[pl.ds(win_rows_total, 8), :] = ctx_vmem_x2[buf]

                if not unique_blocks:

                    @pl.when(step >= 1)
                    def _wait_prev():
                        wait_write(step - 1, next_buf)

                start_write(step, buf)

            wait_write(n_val - 1, (n_val - 1) & 1)
            if unique_blocks:

                @pl.when(n_val >= 2)
                def _wait_penult():
                    wait_write(n_val - 2, (n_val - 2) & 1)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((2, plane_rows, 1024), jnp.bfloat16),
                pltpu.VMEM((2, 8, 256), jnp.uint32),
                pltpu.VMEM((2, rows_to_write, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=pool.shape, dtype=pool.dtype),
        input_output_aliases={5: 0},
        name=f"ple_state_fused_write_r{rows_to_write}",
    )(order, blocks, num_valid, win_2d, ctx_block_u32, pool)


def read_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    pages_per_block: int,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Each request's (conv_window, ngram_context), bit-exact as last written."""
    window_dtype = jnp.dtype(window_dtype)
    w_elems, state_elems = _state_elems(
        pool.dtype, window_shape, window_dtype, context_len
    )
    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    if _can_use_pallas_fp8_ple(
        pool, pages_per_block, window_shape, window_dtype, context_len
    ):
        return _pallas_ple_fused_read(
            pool,
            block_ids,
            pages_per_block=pages_per_block,
            window_shape=window_shape,
            context_len=context_len,
        )
    offsets = jnp.arange(pages_needed, dtype=block_ids.dtype)
    page_ids = (block_ids[:, None] * pages_per_block + offsets[None, :]).reshape(-1)
    # Gather axis 0 directly before reshaping so XLA does not relayout the full pool.
    flat = pool[page_ids].reshape(block_ids.shape[0], -1)
    if _store_window_directly(pool.dtype, window_dtype):
        window = flat[:, :w_elems].reshape(block_ids.shape[0], *window_shape)
    else:
        window = _decode_nibbles(flat[:, :w_elems], window_dtype, window_shape)
    context = _decode_nibbles(flat[:, w_elems:state_elems], jnp.int32, (context_len,))
    return window, context


def write_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    ends: jax.Array,
    conv_input: jax.Array,
    prev_windows: jax.Array,
    token_ids: jax.Array,
    prev_context: jax.Array,
    query_start_loc: jax.Array,
    pages_per_block: int,
) -> jax.Array:
    """Returns ``pool`` with valid PLE checkpoint entries updated without padding."""
    if block_ids.ndim != _MATRIX_NDIM or ends.shape != block_ids.shape:
        raise ValueError(
            f"block_ids and ends must both be 2-D [slots, num_reqs], got "
            f"{block_ids.shape} and {ends.shape}."
        )
    slots, num_reqs = block_ids.shape
    if prev_windows.ndim != _WINDOW_NDIM or prev_windows.shape[0] != num_reqs:
        raise ValueError(
            f"prev_windows must be [{num_reqs}, rows, channels], got "
            f"{prev_windows.shape}."
        )
    if (
        prev_context.ndim != _MATRIX_NDIM
        or prev_context.shape[0] != num_reqs
        or prev_context.dtype != jnp.int32
    ):
        raise ValueError(
            f"prev_context must be int32 [{num_reqs}, n], got "
            f"{prev_context.dtype} {prev_context.shape}."
        )
    if (
        conv_input.ndim != _MATRIX_NDIM
        or conv_input.shape[0] == 0
        or conv_input.shape[1] != prev_windows.shape[2]
    ):
        raise ValueError(
            f"conv_input must be [num_tokens > 0, {prev_windows.shape[2]}], "
            f"got {conv_input.shape}."
        )
    if (
        token_ids.ndim != 1
        or token_ids.shape[0] != conv_input.shape[0]
        or token_ids.dtype != jnp.int32
    ):
        raise ValueError(
            f"token_ids must be int32 [{conv_input.shape[0]}], got "
            f"{token_ids.dtype} {token_ids.shape}."
        )
    if query_start_loc.shape != (num_reqs + 1,):
        raise ValueError(
            f"query_start_loc must be [{num_reqs + 1}], got {query_start_loc.shape}."
        )

    window_shape = (prev_windows.shape[1], prev_windows.shape[2])
    context_len = prev_context.shape[1]
    _, state_elems = _state_elems(
        pool.dtype, window_shape, prev_windows.dtype, context_len
    )
    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    num_blocks = pool.shape[0] // pages_per_block
    total_entries = slots * num_reqs
    flat_blocks = block_ids.reshape(total_entries).astype(jnp.int32)
    flat_ends = ends.reshape(total_entries).astype(jnp.int32)
    # Bound upper range too because dynamic_update_slice clamps out-of-range starts.
    valid = (flat_blocks > 0) & (flat_blocks < num_blocks)

    if _can_use_pallas_fp8_ple(
        pool, pages_per_block, window_shape, prev_windows.dtype, context_len
    ):
        unique_blocks = total_entries <= _PALLAS_MAX_DEDUP_ENTRIES
        if unique_blocks:
            eq = flat_blocks[:, None] == flat_blocks[None, :]
            superseded = jnp.any(jnp.triu(eq, k=1) & valid[None, :], axis=1)
            valid = valid & (~superseded)
        order = jnp.argsort(~valid, stable=True).astype(jnp.int32)
        num_valid = jnp.sum(valid, dtype=jnp.int32)[None]

        req_ids = jnp.arange(total_entries, dtype=jnp.int32) % num_reqs
        starts = query_start_loc[req_ids]
        win_len, channels = window_shape
        num_tokens = conv_input.shape[0]

        t_src = (
            flat_ends[:, None]
            - context_len
            + jnp.arange(context_len, dtype=jnp.int32)[None, :]
        )
        t_tok_idx = jnp.clip(starts[:, None] + t_src, 0, num_tokens - 1)
        t_hist_idx = jnp.clip(context_len + t_src, 0, context_len - 1)
        ctx_rows = jnp.where(
            t_src >= 0,
            token_ids[t_tok_idx].astype(prev_context.dtype),
            prev_context[req_ids[:, None], t_hist_idx],
        )

        def _general_write(p: jax.Array) -> jax.Array:
            w_src = (
                flat_ends[:, None]
                - win_len
                + jnp.arange(win_len, dtype=jnp.int32)[None, :]
            )
            w_tok_idx = jnp.clip(starts[:, None] + w_src, 0, num_tokens - 1)
            w_hist_idx = jnp.clip(win_len + w_src, 0, win_len - 1)
            win_rows = jnp.where(
                (w_src >= 0)[..., None],
                conv_input[w_tok_idx].astype(prev_windows.dtype),
                prev_windows[req_ids[:, None], w_hist_idx],
            )
            return _pallas_ple_fused_write(
                p,
                win_rows,
                ctx_rows,
                order,
                flat_blocks,
                num_valid,
                pages_per_block=pages_per_block,
                unique_blocks=unique_blocks,
            )

        # Decode fast path: when slots == 1, channels is a multiple of 8*1024 (8192),
        # win_len >= 2, and every valid entry advances by 1 token, read prev_windows[req, 1:]
        # + conv_input[start] directly in Pallas without materializing a 37.7 MB gather.
        can_direct_decode = (
            slots == 1
            and win_len >= 2
            and channels % (8 * 1024) == 0
        )
        if can_direct_decode:
            all_step_one = jnp.all((flat_ends == 1) | (~valid))
            return lax.cond(
                num_valid[0] == 0,
                lambda p: p,
                lambda p: lax.cond(
                    all_step_one,
                    lambda p2: _pallas_ple_fused_write_decode(
                        p2,
                        prev_windows,
                        conv_input,
                        ctx_rows,
                        order,
                        flat_blocks,
                        starts,
                        num_valid,
                        pages_per_block=pages_per_block,
                        unique_blocks=unique_blocks,
                    ),
                    _general_write,
                    p,
                ),
                pool,
            )
        return lax.cond(num_valid[0] == 0, lambda p: p, _general_write, pool)

    padded_elems = pages_needed * math.prod(pool.shape[1:])
    page_out_shape = (pages_needed, *pool.shape[1:])
    store_directly = _store_window_directly(pool.dtype, prev_windows.dtype)
    order = jnp.argsort(~valid, stable=True)
    num_valid = jnp.sum(valid, dtype=jnp.int32)
    trailing_zeros = (0,) * (pool.ndim - 1)

    def _update_valid(step: jax.Array, carry: jax.Array) -> jax.Array:
        idx = order[step]
        block_id = flat_blocks[idx]
        req = idx % num_reqs
        end = flat_ends[idx]
        start = query_start_loc[req]
        win_row = _tail_row(conv_input, prev_windows[req], start, end)
        ctx_row = _tail_row(token_ids, prev_context[req], start, end)
        if store_directly:
            win_encoded = win_row.reshape(-1)
        else:
            win_encoded = _encode_nibbles_row(win_row, pool.dtype)
        ctx_encoded = _encode_nibbles_row(ctx_row, pool.dtype)
        data = jnp.concatenate([win_encoded, ctx_encoded], axis=0)
        data = jnp.pad(data, (0, padded_elems - data.shape[0]))
        block_pages = data.reshape(page_out_shape)
        start_indices = (block_id * pages_per_block, *trailing_zeros)
        return jax.lax.dynamic_update_slice(carry, block_pages, start_indices)

    return jax.lax.fori_loop(0, num_valid, _update_valid, pool)


def _tail_row(
    rows: jax.Array,
    history_row: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Last len(history_row) rows of history_row followed by rows[start:start+end]."""
    length = history_row.shape[0]
    num_tokens = rows.shape[0]
    span = min(length, num_tokens)
    lo = jnp.clip(start + end - span, 0, num_tokens - span)
    chunk = jax.lax.dynamic_slice_in_dim(rows, lo, span, axis=0)
    source = end - length + jnp.arange(length, dtype=jnp.int32)
    chunk_idx = jnp.clip(start + source - lo, 0, max(span - 1, 0))
    hist_idx = jnp.clip(length + source, 0, length - 1)
    from_step = chunk[chunk_idx].astype(history_row.dtype)
    from_history = history_row[hist_idx]
    valid = (source >= 0).reshape((length,) + (1,) * (history_row.ndim - 1))
    return jnp.where(valid, from_step, from_history)


def _store_window_directly(
    pool_dtype: jax.typing.DTypeLike, window_dtype: jax.typing.DTypeLike
) -> bool:
    """Store window natively when pool matches window_dtype and is not fp8."""
    resolved_pool = jnp.dtype(pool_dtype)
    return resolved_pool == jnp.dtype(window_dtype) and resolved_pool != jnp.dtype(
        jnp.float8_e4m3fn
    )


def _state_pages(pool: jax.Array, pages_per_block: int, state_elems: int) -> int:
    """Leading pages per block required to store ``state_elems``."""
    page_elems = math.prod(pool.shape[1:])
    block_elems = pages_per_block * page_elems
    if state_elems > block_elems:
        raise ValueError(
            f"PLE state needs {state_elems} elements but a state block has "
            f"{block_elems}."
        )
    return math.ceil(state_elems / page_elems)


def _uint_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
    return jnp.dtype(f"uint{jax.dtypes.itemsize_bits(dtype)}")


def _nibbles_per_elem(dtype: jax.typing.DTypeLike) -> int:
    return jax.dtypes.itemsize_bits(dtype) // _NIBBLE_BITS


def _encode_nibbles_row(values: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
    """Split one state row into planar 4-bit nibbles (0..15), exact in fp8 and bf16."""
    bits = jax.lax.bitcast_convert_type(values, _uint_dtype(values.dtype))
    planes = jnp.stack(
        [
            ((bits >> (_NIBBLE_BITS * k)) & 0xF).astype(dtype)
            for k in range(_nibbles_per_elem(values.dtype))
        ],
        axis=0,
    )
    return planes.reshape(-1)


def _decode_nibbles(
    encoded: jax.Array, dtype: jax.typing.DTypeLike, item_shape: tuple[int, ...]
) -> jax.Array:
    uint_dtype = _uint_dtype(dtype)
    parts = jnp.split(encoded, _nibbles_per_elem(dtype), axis=-1)
    acc = jnp.zeros(parts[0].shape, dtype=uint_dtype)
    for k, part in enumerate(parts):
        nibble = jnp.round(part.astype(jnp.float32)).astype(uint_dtype)
        acc = acc | (nibble << (_NIBBLE_BITS * k))
    return jax.lax.bitcast_convert_type(
        acc.reshape(encoded.shape[0], *item_shape), dtype
    )


def _state_elems(
    pool_dtype: jax.typing.DTypeLike,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[int, int]:
    window_count = math.prod(window_shape)
    context_elems = context_len * _nibbles_per_elem(jnp.int32)
    if _store_window_directly(pool_dtype, window_dtype):
        window_elems = window_count
    else:
        window_elems = window_count * _nibbles_per_elem(window_dtype)
    return window_elems, window_elems + context_elems
