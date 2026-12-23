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
"""JAX and Pallas Mosaic TPU kernels for Qwen4Exp QSA (query-selected sparse attention)."""

from __future__ import annotations

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# Chunk sizes bounding HBM/VMEM peak during tiled sparse attention.
SPARSE_TOKEN_BATCH = 64
_SPARSE_ATTN_BATCH = 8
SPARSE_BLOCK_TILE = 4096
_PALLAS_DECODE_MAX_SUBBATCH = 64
_PAGED_PREFILL_CHUNK = 512
_PAGED_PURE_PREFILL_CHUNK = 2048
_SCORE_RING_K = 8
_PAGED_RING_K = 8

_FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_RAW_KEY_HEAD = 0
_POOLED_KEY_HEAD = 1
_Q_NDIM = 3
_COS_SIN_NDIM = 2
_POOL_NDIM = 5


def qsa_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = SPARSE_TOKEN_BATCH,
    block_tile: int = SPARSE_BLOCK_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Optimized QSA sparse attention; returns (output, updated index_pool)."""
    num_tokens, num_heads, head_dim, index_head_dim = _validate_qsa_inputs(
        q,
        index_q,
        raw_keys,
        dense_out,
        index_cos_sin,
        pooled_cos_sin,
        kv_scales,
        num_kv_heads=num_kv_heads,
    )
    num_reqs = seq_lens.shape[0]
    index_q = _rope(index_q, index_cos_sin)
    request, chunk_pos, valid = _token_requests(query_start_loc, num_tokens)
    index_pool = _update_index_pool(
        index_pool,
        block_tables,
        num_reqs=num_reqs,
        request=request,
        chunk_pos=chunk_pos,
        valid=valid,
        positions=positions,
        raw_keys=raw_keys,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        num_kv_heads=num_kv_heads,
        ratio=compress_ratio,
        index_head_dim=index_head_dim,
        norm_eps=norm_eps,
    )
    sparse = valid & (((positions + 1) // compress_ratio) > topk_blocks)
    out = jax.lax.cond(
        jnp.any(sparse),
        lambda: _run_sparse_attention(
            q=q,
            index_q=index_q,
            dense_out=dense_out,
            request=request,
            positions=positions,
            sparse=sparse,
            block_tables=block_tables,
            main_pool=main_pool,
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            ratio=compress_ratio,
            topk_blocks=topk_blocks,
            scale=scale,
            token_batch=token_batch,
            block_tile=block_tile,
        ),
        lambda: dense_out,
    )
    return out, index_pool


def qsa_attention_with_rpa(
    *,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    request_distribution: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    k_scale_float: float,
    v_scale_float: float,
    token_batch: int = SPARSE_TOKEN_BATCH,
    block_tile: int = SPARSE_BLOCK_TILE,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused dense-RPA/kv-update-only + QSA sparse attention.

    When every valid token in the step is sparse (pos >= indexer_budget), skips
    dense attention and runs RPA v3 in ``kv_update_only=True`` mode, reclaiming
    ~4.6 ms/step on 8K decode with zero extra layout copies on ``main_pool``.
    """
    from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
        ragged_paged_attention,
    )
    from vllm_torchtpu.layers.core.attention_interface import _live_rows

    num_tokens, num_heads, head_dim = q.shape
    index_head_dim = index_q.shape[-1]
    num_reqs = seq_lens.shape[0]

    request, chunk_pos, valid = _token_requests(query_start_loc, num_tokens)
    sparse = valid & (((positions + 1) // compress_ratio) > topk_blocks)
    all_sparse = jnp.all(sparse | (~valid))

    if main_pool.dtype != k.dtype:
        fp8_info = jnp.finfo(main_pool.dtype)
        k_q = jnp.clip(
            k.astype(jnp.float32) / k_scale_float,
            float(fp8_info.min),
            float(fp8_info.max),
        ).astype(main_pool.dtype)
        v_q = jnp.clip(
            v.astype(jnp.float32) / v_scale_float,
            float(fp8_info.min),
            float(fp8_info.max),
        ).astype(main_pool.dtype)
        rpa_k_scale: float | None = k_scale_float
        rpa_v_scale: float | None = v_scale_float
    else:
        k_q, v_q = k, v
        rpa_k_scale = None
        rpa_v_scale = None

    kv_lens, page_indices, cu_q_lens, dist = _live_rows(
        num_tokens,
        seq_lens,
        block_tables.reshape(-1),
        query_start_loc,
        request_distribution,
    )
    dense_out, main_pool = lax.cond(
        all_sparse,
        lambda: ragged_paged_attention(
            q,
            k_q,
            v_q,
            main_pool,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=scale,
            k_scale=rpa_k_scale,
            v_scale=rpa_v_scale,
            use_causal_mask=True,
            kv_update_only=True,
        ),
        lambda: ragged_paged_attention(
            q,
            k_q,
            v_q,
            main_pool,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=scale,
            k_scale=rpa_k_scale,
            v_scale=rpa_v_scale,
            use_causal_mask=True,
            kv_update_only=False,
        ),
    )

    index_q = _rope(index_q, index_cos_sin)
    index_pool = _update_index_pool(
        index_pool,
        block_tables,
        num_reqs=num_reqs,
        request=request,
        chunk_pos=chunk_pos,
        valid=valid,
        positions=positions,
        raw_keys=raw_keys,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        num_kv_heads=num_kv_heads,
        ratio=compress_ratio,
        index_head_dim=index_head_dim,
        norm_eps=norm_eps,
    )
    out = lax.cond(
        jnp.any(sparse),
        lambda: _run_sparse_attention(
            q=q,
            index_q=index_q,
            dense_out=dense_out,
            request=request,
            positions=positions,
            sparse=sparse,
            block_tables=block_tables,
            main_pool=main_pool,
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            ratio=compress_ratio,
            topk_blocks=topk_blocks,
            scale=scale,
            token_batch=token_batch,
            block_tile=block_tile,
        ),
        lambda: dense_out,
    )
    return out, main_pool, index_pool


def _validate_qsa_inputs(
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    kv_scales: jax.Array,
    *,
    num_kv_heads: int,
) -> tuple[int, int, int, int]:
    """Validates QSA tensor ranks/shapes and returns (T, H, D, index_D)."""
    if q.ndim != _Q_NDIM or dense_out.shape != q.shape:
        raise ValueError(
            f"q and dense_out must have matching 3-D shapes [T, H, D], got "
            f"{q.shape} and {dense_out.shape}."
        )
    num_tokens, num_heads, head_dim = q.shape
    if num_heads % num_kv_heads:
        raise ValueError(
            f"num_heads ({num_heads}) must be a multiple of "
            f"num_kv_heads ({num_kv_heads})."
        )
    if index_q.ndim != _Q_NDIM or index_q.shape[0] != num_tokens:
        raise ValueError(
            f"index_q must be [{num_tokens}, heads, index_head_dim], "
            f"got {index_q.shape}."
        )
    index_head_dim = index_q.shape[-1]
    if raw_keys.shape != (num_tokens, index_head_dim):
        raise ValueError(
            f"raw_keys must be [{num_tokens}, {index_head_dim}], got {raw_keys.shape}."
        )
    for name, rows in (
        ("index_cos_sin", index_cos_sin),
        ("pooled_cos_sin", pooled_cos_sin),
    ):
        if rows.ndim != _COS_SIN_NDIM or rows.shape[0] != num_tokens:
            raise ValueError(
                f"{name} must be [{num_tokens}, rotary_dim], got {rows.shape}."
            )
    if kv_scales.shape != (2,):
        raise ValueError(
            f"kv_scales must be [k_scale, v_scale], got {kv_scales.shape}."
        )
    return num_tokens, num_heads, head_dim, index_head_dim


def _can_use_compact_index_pool(
    index_pool: jax.Array,
    num_kv_heads: int,
    ratio: int,
    index_head_dim: int,
) -> bool:
    """Whether BF16-HI compact pooled keys fit in unused heads 2 & 3 (rows 0..63)."""
    return (
        jax.default_backend() == "tpu"
        and index_pool.dtype == jnp.float8_e4m3fn
        and index_pool.ndim == _POOL_NDIM
        and index_pool.shape[1:] == (512, 1, 4, 256)
        and num_kv_heads == 1
        and ratio == 4
        and index_head_dim == 128
    )


def _update_index_pool(
    index_pool: jax.Array,
    block_tables: jax.Array,
    *,
    num_reqs: int,
    request: jax.Array,
    chunk_pos: jax.Array,
    valid: jax.Array,
    positions: jax.Array,
    raw_keys: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    num_kv_heads: int,
    ratio: int,
    index_head_dim: int,
    norm_eps: float,
) -> jax.Array:
    """Computes pooled block keys and writes raw + pooled rows into index_pool."""
    index_rows = _PagedRows(index_pool, block_tables, num_reqs)
    cached = index_rows.read(
        index_rows.slots(request[:, None], positions[:, None] - jnp.arange(1, ratio)),
        _RAW_KEY_HEAD,
        index_head_dim,
    ).astype(raw_keys.dtype)
    shifted = jnp.stack(
        [jnp.roll(raw_keys, shift, axis=0) for shift in range(1, ratio)], axis=1
    )
    in_chunk = (chunk_pos[:, None] >= jnp.arange(1, ratio))[..., None]
    block = jnp.concatenate(
        [raw_keys[:, None], jnp.where(in_chunk, shifted, cached)], axis=1
    )
    pooled = block.astype(jnp.float32).mean(axis=1).astype(raw_keys.dtype)
    pooled = _rope(
        _rms_norm(pooled, k_norm_weight, norm_eps),
        pooled_cos_sin,
    )
    is_block_end = (positions + 1) % ratio == 0
    if _can_use_compact_index_pool(index_pool, num_kv_heads, ratio, index_head_dim):
        return _write_index_rows_compact(
            index_pool,
            index_rows=index_rows,
            request=request,
            positions=positions,
            valid=valid,
            is_block_end=is_block_end,
            raw_keys=raw_keys,
            pooled=pooled,
        )
    pooled = jnp.where(is_block_end[:, None], pooled, 0)
    write_slots = jnp.where(valid, index_rows.slots(request, positions), 0)
    return _write_index_rows(index_pool, write_slots, raw_keys, pooled, num_kv_heads)


def _pallas_write_compact_pooled_keys(
    pool: jax.Array,
    *,
    page: jax.Array,
    blk_in_page: jax.Array,
    is_pooled: jax.Array,
    pooled_fp8: jax.Array,
) -> jax.Array:
    """In-place Pallas DMA mirror of compact BF16-HI pooled keys into heads 2 & 3 (rows 0..63).

    Coalesces all updates per touched page into a single 64 KiB read + 64 KiB write
    with explicit ``input_output_aliases`` so XLA CopyInsertion never inserts 761 MiB
    full-pool copies across multi-layer graphs.
    """
    num_tokens = page.shape[0]
    if num_tokens == 0:
        return pool
    t_pad = ((num_tokens + 7) // 8) * 8
    n_blks = t_pad // 8

    row64 = (blk_in_page & 63).astype(jnp.int32)
    col_half = (blk_in_page >> 6).astype(jnp.int32)
    sort_key = jnp.where(
        is_pooled,
        (page.astype(jnp.int32) << 8) | (col_half << 7) | row64,
        jnp.int32(0x7FFFFFFF),
    )
    order = jnp.argsort(sort_key)
    n_valid = jnp.sum(is_pooled).astype(jnp.int32).reshape(1)

    s_page = page[order].astype(jnp.int32)
    s_row = row64[order].astype(jnp.int32)
    s_half = col_half[order].astype(jnp.int32)
    s_keys = pooled_fp8[order].astype(jnp.bfloat16)
    if t_pad > num_tokens:
        pad = t_pad - num_tokens
        s_page = jnp.pad(s_page, (0, pad))
        s_row = jnp.pad(s_row, (0, pad))
        s_half = jnp.pad(s_half, (0, pad))
        s_keys = jnp.pad(s_keys, ((0, pad), (0, 0)))
    s_keys_blk = s_keys.reshape(n_blks, 8, 128)

    def kernel(
        n_valid_ref,
        s_page_ref,
        s_row_ref,
        s_half_ref,
        pool_in_hbm_ref,
        s_keys_vmem_ref,
        pool_out_hbm_ref,
        pg_vmem_ref,
        sem,
    ):
        nv = n_valid_ref[0]
        iota_8 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        row_iota_8 = jax.lax.broadcasted_iota(jnp.int32, (8, 256), 0)
        col_half_256 = jax.lax.broadcasted_iota(jnp.int32, (8, 256), 1) >> 7
        pg_u32_ref = pg_vmem_ref.bitcast(jnp.uint32).reshape(8, 8, 256)

        def flush_page(pg):
            pltpu.make_async_copy(
                pg_vmem_ref, pool_out_hbm_ref.at[pg, pl.ds(0, 64)], sem.at[0]
            ).start()
            pltpu.make_async_copy(
                pg_vmem_ref, pool_out_hbm_ref.at[pg, pl.ds(0, 64)], sem.at[0]
            ).wait()

        def load_page(pg):
            pltpu.make_async_copy(
                pool_in_hbm_ref.at[pg, pl.ds(0, 64)], pg_vmem_ref, sem.at[0]
            ).start()
            pltpu.make_async_copy(
                pool_in_hbm_ref.at[pg, pl.ds(0, 64)], pg_vmem_ref, sem.at[0]
            ).wait()

        def body(i, cur_pg):
            pg = s_page_ref[i]

            @pl.when(pg != cur_pg)
            def _switch():
                @pl.when(cur_pg >= 0)
                def _flush():
                    flush_page(cur_pg)

                load_page(pg)

            blk_i = i >> 3
            sub_i = i & 7
            # fp8_e4m3fn -> float32 has exact 0 low-16 bits, matching bf16 in bits [31:16].
            k_blk_f32 = s_keys_vmem_ref[blk_i].astype(jnp.float32)
            k_row_f32 = jnp.sum(
                jnp.where(iota_8 == sub_i, k_blk_f32, 0.0), axis=0, keepdims=True
            )
            k_8x128_u32 = pltpu.bitcast(
                jnp.broadcast_to(k_row_f32, (8, 128)), jnp.uint32
            )
            k_256_u32 = jnp.concatenate([k_8x128_u32, k_8x128_u32], axis=1)

            r = s_row_ref[i]
            r_blk = r >> 3
            r_sub = r & 7
            half = s_half_ref[i]

            old_blk = pg_u32_ref[r_blk]
            upd_mask = (row_iota_8 == r_sub) & (col_half_256 == half)
            pg_u32_ref[r_blk] = jnp.where(
                upd_mask, (old_blk & jnp.uint32(0x0000FFFF)) | k_256_u32, old_blk
            )
            return pg

        @pl.when(nv > 0)
        def _run():
            last_pg = lax.fori_loop(0, nv, body, jnp.int32(-1))

            @pl.when(last_pg >= 0)
            def _flush_last():
                flush_page(last_pg)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((n_blks, 8, 128), lambda *_: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((64, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        input_output_aliases={4: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        name=f"qsa_write_compact_t{num_tokens}",
    )(n_valid, s_page, s_row, s_half, pool, s_keys_blk)


def _write_index_rows_compact(
    pool: jax.Array,
    *,
    index_rows: _PagedRows,
    request: jax.Array,
    positions: jax.Array,
    valid: jax.Array,
    is_block_end: jax.Array,
    raw_keys: jax.Array,
    pooled: jax.Array,
) -> jax.Array:
    """In-place whole-row scatter + Pallas DMA compact mirror preserving native TPU tiling.

    Pass 1 updates head=0 (raw keys) and head=1 (original pooled keys) at raw_slots.
    Pass 2 uses an in-place Pallas DMA kernel (input_output_aliases) to mirror
    fp8-rounded bf16 pooled keys into unused heads 2 & 3 of rows 0..63 without any
    lax.cond gather+scatter that could trigger 761 MiB XLA CopyInsertion copies.
    """
    page_tokens = pool.shape[1]  # 512
    safe_pos = jnp.clip(positions, 0, index_rows.max_tokens - 1)
    page = index_rows.tables[request, safe_pos // page_tokens]
    raw_slots = page * page_tokens + (safe_pos % page_tokens)

    # Pass 1: fast whole-row write for head=0 (raw) & head=1 (orig pooled),
    # identical to _write_index_rows (zero read-modify-write gather overhead).
    write_slots = jnp.where(valid, raw_slots, 0)
    orig_pooled = jnp.where(is_block_end[:, None], pooled, 0)
    pool = _write_index_rows(pool, write_slots, raw_keys, orig_pooled, 1)

    # Pass 2: in-place Pallas DMA compact mirror in heads 2 & 3 (rows 0..63).
    pooled_fp8 = jnp.clip(pooled, -_FP8_MAX, _FP8_MAX).astype(jnp.float8_e4m3fn)
    blk_in_page = (safe_pos % page_tokens) >> 2  # 0..127
    return _pallas_write_compact_pooled_keys(
        pool,
        page=page,
        blk_in_page=blk_in_page,
        is_pooled=valid & is_block_end,
        pooled_fp8=pooled_fp8,
    )


def _can_use_pallas_qsa_decode(
    main_pool: jax.Array,
    index_pool: jax.Array,
    num_table_pages: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    ratio: int,
    topk_blocks: int,
) -> bool:
    """Whether the Pallas Mosaic TPU QSA decode & native-gather paths apply."""
    if jax.default_backend() != "tpu":
        return False
    if (
        main_pool.dtype != jnp.float8_e4m3fn
        or index_pool.dtype != jnp.float8_e4m3fn
        or main_pool.ndim != _POOL_NDIM
        or index_pool.ndim != _POOL_NDIM
    ):
        return False
    page_size = main_pool.shape[1]
    if index_pool.shape[1] != page_size:
        return False
    if main_pool.shape[2:] != (1, 4, 256) or index_pool.shape[2:] != (1, 4, 256):
        return False
    if num_kv_heads != 1 or head_dim != 256 or index_head_dim != 128 or ratio != 4:
        return False
    if page_size != 512:
        return False
    if not (1 <= num_table_pages <= 128):
        return False
    return num_table_pages * (page_size // ratio) >= topk_blocks


def _can_use_paged_flash_prefill(
    main_pool: jax.Array,
    index_pool: jax.Array,
    num_table_pages: int,
    ratio: int,
    topk_blocks: int,
    block_tile: int,
) -> bool:
    """Whether contiguous whole-page tiled prefill QSA applies."""
    page_size = main_pool.shape[1]
    if index_pool.shape[1] != page_size or page_size < 64 or page_size % ratio != 0:
        return False
    blocks_per_page = page_size // ratio
    if block_tile < blocks_per_page:
        return False
    return num_table_pages * blocks_per_page >= topk_blocks


def _pallas_gather_kv_pages_fp8(
    main_pool: jax.Array,
    pages: jax.Array,
    kv_scales: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Native {4,3,2,1,0:T(4,128)(4,1)} Pallas page gather for prefill KV tiles.

    Avoids plain-XLA ``main_pool[pages]`` which forces XLA to insert a 183 ms/step
    full-pool layout round-trip copy against RPA v3 and Pallas decode.
    Returns (k_tile, v_tile) of shape [P * 512, 1, 256] bfloat16 (scaled).
    """
    P = pages.shape[0]
    page_size = main_pool.shape[1]  # 512
    D = main_pool.shape[4]  # 256

    def kernel(
        pages_ref,
        kv_scales_ref,
        pool_hbm_ref,
        k_out_ref,
        v_out_ref,
        kv_vmem_ref,
        sem,
    ):
        p = pl.program_id(0)
        pg = pages_ref[p]
        pltpu.make_async_copy(pool_hbm_ref.at[pg], kv_vmem_ref, sem.at[0]).start()
        pltpu.make_async_copy(kv_vmem_ref, kv_vmem_ref, sem.at[0]).wait()
        kv_u32 = kv_vmem_ref.bitcast(jnp.uint32).reshape(page_size, D)[...]
        k_fp8 = pltpu.bitcast(kv_u32.astype(jnp.uint8), jnp.float8_e4m3fn)
        v_fp8 = pltpu.bitcast((kv_u32 >> 8).astype(jnp.uint8), jnp.float8_e4m3fn)
        k_out_ref[0] = (k_fp8.astype(jnp.float32) * kv_scales_ref[0]).astype(
            jnp.bfloat16
        )
        v_out_ref[0] = (v_fp8.astype(jnp.float32) * kv_scales_ref[1]).astype(
            jnp.bfloat16
        )

    k_pages, v_pages = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[
                pl.BlockSpec((1, page_size, D), lambda p, *_: (p, 0, 0)),
                pl.BlockSpec((1, page_size, D), lambda p, *_: (p, 0, 0)),
            ],
            grid=(P,),
            scratch_shapes=[
                pltpu.VMEM((page_size, 1, 4, D), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((P, page_size, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((P, page_size, D), jnp.bfloat16),
        ],
        name=f"qsa_prefill_gather_kv_p{P}",
    )(pages.astype(jnp.int32), kv_scales.astype(jnp.float32), main_pool)
    return k_pages.reshape(P * page_size, 1, D), v_pages.reshape(P * page_size, 1, D)


def _pallas_gather_pooled_index_pages_fp8(
    index_pool: jax.Array,
    pages: jax.Array,
) -> jax.Array:
    """Native-layout Pallas gather of 64-row BF16-HI compact pooled keys.

    Reads only 64 KiB/page (8x less DMA, zero fp8 software cast, zero pool copy).
    Returns [P * 128, 128] bfloat16.
    """
    P = pages.shape[0]

    def kernel(pages_ref, pool_hbm_ref, keys_out_ref, pg_vmem_ref, sem):
        p = pl.program_id(0)
        pg = pages_ref[p]
        pltpu.make_async_copy(
            pool_hbm_ref.at[pg, pl.ds(0, 64)], pg_vmem_ref, sem.at[0]
        ).start()
        pltpu.make_async_copy(pg_vmem_ref, pg_vmem_ref, sem.at[0]).wait()
        pg_u32 = pg_vmem_ref.bitcast(jnp.uint32).reshape(64, 256)[...]
        pk_f32 = pltpu.bitcast(pg_u32 & jnp.uint32(0xFFFF0000), jnp.float32)
        pk_bf16_2 = pk_f32.astype(jnp.bfloat16)
        keys_out_ref[0] = jnp.concatenate(
            [pk_bf16_2[:, :128], pk_bf16_2[:, 128:]], axis=0
        )

    keys = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec((1, 128, 128), lambda p, *_: (p, 0, 0)),
            grid=(P,),
            scratch_shapes=[
                pltpu.VMEM((64, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct((P, 128, 128), jnp.bfloat16),
        name=f"qsa_prefill_gather_idx_p{P}",
    )(pages.astype(jnp.int32), index_pool)
    return keys.reshape(P * 128, 128)


def _pallas_qsa_decode_topk_fp8(
    index_pool: jax.Array,
    iq: jax.Array,
    req_tables: jax.Array,
    visible: jax.Array,
    sparse: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
) -> jax.Array:
    """Multi-slot ring-buffered Pallas Mosaic TPU indexer scorer (64 KiB/page BF16-HI)."""
    B, H_idx, D_idx = iq.shape
    page_size = index_pool.shape[1]
    blocks_per_page = page_size // ratio  # 128
    num_table_pages = req_tables.shape[1]
    inv_sqrt_d = 1.0 / math.sqrt(D_idx)
    H_pad = max(8, ((H_idx + 7) // 8) * 8)
    iq_pad = jnp.pad(iq.astype(jnp.bfloat16), ((0, 0), (0, H_pad - H_idx), (0, 0)))
    total_blocks = num_table_pages * blocks_per_page
    K = _SCORE_RING_K

    p_grid = jnp.arange(num_table_pages, dtype=jnp.int32)[None, :]
    num_vis_pages = jnp.where(
        sparse != 0,
        jnp.minimum((visible + blocks_per_page - 1) // blocks_per_page, num_table_pages),
        0,
    ).astype(jnp.int32)
    valid_task = p_grid < num_vis_pages[:, None]
    total_tasks = jnp.sum(valid_task, dtype=jnp.int32)[None]
    # Stable argsort keeps tasks grouped contiguously by request b.
    order = jnp.argsort(~valid_task.reshape(-1), stable=True).astype(jnp.int32)
    b_ids_all = jnp.repeat(jnp.arange(B, dtype=jnp.int32), num_table_pages)
    p_ids_all = jnp.tile(jnp.arange(num_table_pages, dtype=jnp.int32), B)
    pg_all = req_tables.reshape(-1).astype(jnp.int32)
    task_b = b_ids_all[order]
    task_p = p_ids_all[order]
    task_pg = pg_all[order]

    def kernel(
        task_b_ref,
        task_p_ref,
        task_pg_ref,
        total_tasks_ref,
        visible_ref,
        num_vis_ref,
        pool_hbm_ref,
        iq_vmem_ref,
        scores_hbm_ref,
        page_ring_ref,
        sc_vmem_x2,
        sems,
    ):
        n_tasks = total_tasks_ref[0]
        h_mask = lax.broadcasted_iota(jnp.int32, (H_pad, blocks_per_page), 0) < H_idx

        def start_t(t):
            slot = t & (K - 1)
            pg = task_pg_ref[t]
            pltpu.make_async_copy(
                pool_hbm_ref.at[pg, pl.ds(0, 64)], page_ring_ref.at[slot], sems.at[slot]
            ).start()

        def wait_t(t):
            slot = t & (K - 1)
            pltpu.make_async_copy(
                page_ring_ref.at[slot], page_ring_ref.at[slot], sems.at[slot]
            ).wait()

        sc_vmem_x2[0] = jnp.full((8, total_blocks), -jnp.inf, dtype=jnp.float32)
        sc_vmem_x2[1] = jnp.full((8, total_blocks), -jnp.inf, dtype=jnp.float32)

        def init_empty(b, _):
            @pl.when(num_vis_ref[b] == 0)
            def _w():
                pltpu.make_async_copy(
                    sc_vmem_x2.at[0], scores_hbm_ref.at[b], sems.at[K]
                ).start()
                pltpu.make_async_copy(
                    sc_vmem_x2.at[0], scores_hbm_ref.at[b], sems.at[K]
                ).wait()

            return None

        lax.fori_loop(0, B, init_empty, None)

        @pl.when(n_tasks > 0)
        def _run():
            n_prime = jnp.minimum(n_tasks, K)

            def prime_body(i, _):
                start_t(i)
                return None

            lax.fori_loop(0, n_prime, prime_body, None)

            def main_body(t, carry):
                out_buf, prev_b_pending = carry
                slot = t & (K - 1)
                wait_t(t)
                b = task_b_ref[t]
                p_idx = task_p_ref[t]
                vis = visible_ref[b]
                iqv = iq_vmem_ref[b]
                pg_u32 = page_ring_ref.bitcast(jnp.uint32).at[slot].reshape(64, 256)[...]
                pk_f32 = pltpu.bitcast(pg_u32 & jnp.uint32(0xFFFF0000), jnp.float32)
                pk_bf16_2 = pk_f32.astype(jnp.bfloat16)
                pk_bf16 = jnp.concatenate(
                    [pk_bf16_2[:, :128], pk_bf16_2[:, 128:]], axis=0
                )
                b_ids = p_idx * blocks_per_page + lax.broadcasted_iota(
                    jnp.int32, (blocks_per_page, D_idx), 0
                )
                pk_bf16 = jnp.where(b_ids < vis, pk_bf16, 0.0)
                dots = jnp.matmul(iqv, pk_bf16.T, preferred_element_type=jnp.float32)
                dots = jnp.where(h_mask, jnp.maximum(dots, 0.0), 0.0)
                sc = jnp.sum(dots, axis=0) * inv_sqrt_d
                b_ids_1d = p_idx * blocks_per_page + lax.broadcasted_iota(
                    jnp.int32, (8, blocks_per_page), 1
                )
                sc_2d = jnp.where(
                    b_ids_1d < vis,
                    jnp.broadcast_to(sc[None, :], (8, blocks_per_page)),
                    -jnp.inf,
                )
                sc_vmem_x2[out_buf, :, pl.ds(p_idx * blocks_per_page, blocks_per_page)] = (
                    sc_2d
                )

                @pl.when(t + K < n_tasks)
                def _issue_next():
                    start_t(t + K)

                is_last_of_b = p_idx == (num_vis_ref[b] - 1)

                @pl.when(is_last_of_b)
                def _flush():
                    @pl.when(prev_b_pending != 0)
                    def _w_prev():
                        pltpu.make_async_copy(
                            sc_vmem_x2.at[out_buf ^ 1],
                            sc_vmem_x2.at[out_buf ^ 1],
                            sems.at[K + (out_buf ^ 1)],
                        ).wait()
                        sc_vmem_x2[out_buf ^ 1] = jnp.full(
                            (8, total_blocks), -jnp.inf, dtype=jnp.float32
                        )

                    pltpu.make_async_copy(
                        sc_vmem_x2.at[out_buf],
                        scores_hbm_ref.at[b],
                        sems.at[K + out_buf],
                    ).start()

                next_buf = jnp.where(is_last_of_b, out_buf ^ 1, out_buf)
                next_pend = jnp.where(is_last_of_b, jnp.int32(1), prev_b_pending)
                return (next_buf, next_pend)

            final_buf, final_pend = lax.fori_loop(
                0, n_tasks, main_body, (jnp.int32(0), jnp.int32(0))
            )

            @pl.when(final_pend != 0)
            def _w_last():
                pltpu.make_async_copy(
                    sc_vmem_x2.at[final_buf ^ 1],
                    sc_vmem_x2.at[final_buf ^ 1],
                    sems.at[K + (final_buf ^ 1)],
                ).wait()

    scores_out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((B, H_pad, D_idx), lambda *_: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((K, 64, 1, 4, 256), jnp.float8_e4m3fn),
                pltpu.VMEM((2, 8, total_blocks), jnp.float32),
                pltpu.SemaphoreType.DMA((K + 2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=(B, 8, total_blocks), dtype=jnp.float32),
        name=f"qsa_decode_score_ring_b{B}",
    )(task_b, task_p, task_pg, total_tasks, visible, num_vis_pages, index_pool, iq_pad)
    _, top = lax.top_k(scores_out[:, 0, :], topk_blocks)
    return top


def _pallas_qsa_decode_paged_attend_fp8(
    main_pool: jax.Array,
    q: jax.Array,
    req_tables: jax.Array,
    top: jax.Array,
    positions: jax.Array,
    sparse: jax.Array,
    kv_scales: jax.Array,
    *,
    ratio: int,
    scale: float,
) -> jax.Array:
    """Multi-slot ring-buffered Pallas Mosaic TPU sparse decode attention.

    Partitions active pages into full pages (zero row mask!) followed by tail
    pages (masked against unwritten NaNs) across one global K=8 DMA ring.
    """
    B, H_q, D = q.shape
    page_size = main_pool.shape[1]
    blocks_per_page = page_size // ratio
    num_table_pages = req_tables.shape[1]
    total_blocks = num_table_pages * blocks_per_page
    K = _PAGED_RING_K

    b_arange = jnp.arange(B, dtype=jnp.int32)[:, None]
    blk_sel = (
        jnp.zeros((B, total_blocks), dtype=jnp.uint32)
        .at[b_arange, top]
        .set(jnp.uint32(1))
    )
    blk_sel = blk_sel.reshape(B, num_table_pages, 4, 32)
    bit_pos = jnp.arange(32, dtype=jnp.uint32)[None, None, None, :]
    blk_bits = jnp.sum(blk_sel << bit_pos, axis=-1, dtype=jnp.uint32)

    safe_pos = jnp.clip(positions, 0, num_table_pages * page_size - 1)
    tail_start = ((safe_pos + 1) // ratio) * ratio
    tail_page = safe_pos // page_size
    has_tail = safe_pos >= tail_start
    page_ids_grid = jnp.arange(num_table_pages, dtype=jnp.int32)[None, :]
    is_tail_grid = page_ids_grid == tail_page[:, None]
    page_active = (
        jnp.any(blk_bits != 0, axis=-1) | (has_tail[:, None] & is_tail_grid)
    ) & (sparse[:, None] != 0)

    full_active = page_active & (~is_tail_grid)
    tail_active = page_active & is_tail_grid
    n_full = jnp.sum(full_active, dtype=jnp.int32)[None]
    n_total = jnp.sum(page_active, dtype=jnp.int32)[None]
    sort_key = jnp.where(full_active, 0, jnp.where(tail_active, 1, 2)).reshape(-1)
    order = jnp.argsort(sort_key, stable=True).astype(jnp.int32)

    b_ids_all = jnp.repeat(jnp.arange(B, dtype=jnp.int32), num_table_pages)
    p_ids_all = jnp.tile(jnp.arange(num_table_pages, dtype=jnp.int32), B)
    pg_all = req_tables.reshape(-1).astype(jnp.int32)
    task_b = b_ids_all[order]
    task_p = p_ids_all[order]
    task_pg = pg_all[order]
    blk_bits_1d = blk_bits.reshape(-1)

    H_pad = max(8, ((H_q + 7) // 8) * 8)
    q_pad = jnp.pad(q.astype(jnp.bfloat16), ((0, 0), (0, H_pad - H_q), (0, 0)))

    def kernel(
        task_b_ref,
        task_p_ref,
        task_pg_ref,
        n_full_ref,
        n_total_ref,
        blk_bits_ref,
        positions_ref,
        tail_start_ref,
        kv_scales_ref,
        pool_hbm_ref,
        q_vmem_ref,
        out_vmem_ref,
        kv_ring_ref,
        m_vmem,
        l_vmem,
        acc_vmem,
        sems,
    ):
        nf = n_full_ref[0]
        nt = n_total_ref[0]
        k_scale = kv_scales_ref[0]
        v_scale = kv_scales_ref[1]
        eff_scale = scale * k_scale

        m_vmem[...] = jnp.full((B, H_pad, 128), -jnp.inf, dtype=jnp.float32)
        l_vmem[...] = jnp.zeros((B, H_pad, 128), dtype=jnp.float32)
        acc_vmem[...] = jnp.zeros((B, H_pad, D), dtype=jnp.float32)

        col_iota = lax.broadcasted_iota(jnp.int32, (H_pad, page_size), 1)
        row_iota = lax.broadcasted_iota(jnp.int32, (page_size, D), 0)
        col_blk = col_iota >> 2
        col_word = col_blk >> 5
        col_bit = (col_blk & 31).astype(jnp.uint32)

        def start_t(t):
            slot = t & (K - 1)
            pg = task_pg_ref[t]
            pltpu.make_async_copy(
                pool_hbm_ref.at[pg], kv_ring_ref.at[slot], sems.at[slot]
            ).start()

        def wait_t(t):
            slot = t & (K - 1)
            pltpu.make_async_copy(
                kv_ring_ref.at[slot], kv_ring_ref.at[slot], sems.at[slot]
            ).wait()

        def process_one(t, mask_tail: bool):
            slot = t & (K - 1)
            wait_t(t)
            b = task_b_ref[t]
            p_idx = task_p_ref[t]
            pos = positions_ref[b]
            t_start = tail_start_ref[b]
            qv = q_vmem_ref[b]
            m_prev = m_vmem[b]
            l_prev = l_vmem[b]
            acc_prev = acc_vmem[b]

            bits_base = (b * num_table_pages + p_idx) * 4
            w0 = blk_bits_ref[bits_base]
            w1 = blk_bits_ref[bits_base + 1]
            w2 = blk_bits_ref[bits_base + 2]
            w3 = blk_bits_ref[bits_base + 3]
            word = jnp.where(
                col_word == 0,
                w0,
                jnp.where(col_word == 1, w1, jnp.where(col_word == 2, w2, w3)),
            )
            sel = ((word >> col_bit) & jnp.uint32(1)) != 0
            tok_base = p_idx * page_size
            if mask_tail:
                col_pos = tok_base + col_iota
                keep_col = sel | ((col_pos >= t_start) & (col_pos <= pos))
            else:
                keep_col = sel

            kv_u32 = kv_ring_ref.bitcast(jnp.uint32).at[slot].reshape(page_size, D)[...]
            k_bf16 = pltpu.bitcast(
                kv_u32.astype(jnp.uint8), jnp.float8_e4m3fn
            ).astype(jnp.bfloat16)
            v_bf16 = pltpu.bitcast(
                (kv_u32 >> 8).astype(jnp.uint8), jnp.float8_e4m3fn
            ).astype(jnp.bfloat16)
            if mask_tail:
                row_ok = (tok_base + row_iota) <= pos
                k_bf16 = jnp.where(row_ok, k_bf16, 0.0)
                v_bf16 = jnp.where(row_ok, v_bf16, 0.0)

            s = (
                jnp.matmul(qv, k_bf16.T, preferred_element_type=jnp.float32)
                * eff_scale
            )
            s = jnp.where(keep_col, s, -jnp.inf)
            s_max = jnp.max(s, axis=1, keepdims=True)
            m_new = jnp.maximum(m_prev, s_max)
            m_bcast = jnp.concatenate([m_new] * (page_size // 128), axis=1)
            p = jnp.where(keep_col, jnp.exp(s - m_bcast), 0.0)
            p_sum = jnp.sum(p, axis=1, keepdims=True)
            alpha = jnp.exp(m_prev - m_new)
            l_new = l_prev * alpha + p_sum
            pv = jnp.matmul(
                p.astype(jnp.bfloat16), v_bf16, preferred_element_type=jnp.float32
            )
            alpha_d = jnp.concatenate([alpha] * (D // 128), axis=1)
            acc_new = acc_prev * alpha_d + pv
            m_vmem[b] = m_new
            l_vmem[b] = l_new
            acc_vmem[b] = acc_new

            @pl.when(t + K < nt)
            def _issue_next():
                start_t(t + K)

            return None

        @pl.when(nt > 0)
        def _run():
            n_prime = jnp.minimum(nt, K)
            lax.fori_loop(0, n_prime, lambda i, _: start_t(i), None)
            lax.fori_loop(0, nf, lambda t, _: process_one(t, False), None)
            lax.fori_loop(nf, nt, lambda t, _: process_one(t, True), None)

        def fin_body(b, _):
            l_fin = l_vmem[b]
            acc_fin = acc_vmem[b]
            l_d = jnp.concatenate([l_fin] * (D // 128), axis=1)
            out_vmem_ref[b] = (
                (acc_fin * v_scale) / jnp.maximum(l_d, 1e-30)
            ).astype(jnp.bfloat16)
            return None

        lax.fori_loop(0, B, fin_body, None)

    out_pad = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=9,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((B, H_pad, D), lambda *_: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((B, H_pad, D), lambda *_: (0, 0, 0)),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((K, page_size, 1, 4, D), jnp.float8_e4m3fn),
                pltpu.VMEM((B, H_pad, 128), jnp.float32),
                pltpu.VMEM((B, H_pad, 128), jnp.float32),
                pltpu.VMEM((B, H_pad, D), jnp.float32),
                pltpu.SemaphoreType.DMA((K,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=(B, H_pad, D), dtype=jnp.bfloat16),
        name=f"qsa_decode_paged_ring_b{B}",
    )(
        task_b,
        task_p,
        task_pg,
        n_full,
        n_total,
        blk_bits_1d,
        safe_pos,
        tail_start,
        kv_scales,
        main_pool,
        q_pad,
    )
    return out_pad[:, :H_q, :]


def _decode_pallas_subbatched(
    *,
    updated_index: _PagedRows,
    main_rows: _PagedRows,
    c_req: jax.Array,
    c_pos: jax.Array,
    c_iq: jax.Array,
    c_q: jax.Array,
    c_sp: jax.Array,
    c_dout: jax.Array,
    kv_scales: jax.Array,
    ratio: int,
    topk_blocks: int,
    scale: float,
    max_subbatch: int = _PALLAS_DECODE_MAX_SUBBATCH,
) -> jax.Array:
    """Runs ring-buffered Pallas QSA decode in SMEM-safe sub-batches of <= 64 tokens."""
    total_b = c_req.shape[0]
    sb = min(total_b, max_subbatch)
    pad = (-total_b) % sb

    def run_sb(_, item):
        s_req, s_pos, s_iq, s_q, s_sp, s_dout = item

        def compute_sb():
            visible = jnp.where(s_sp, (s_pos + 1) // ratio, 0).astype(jnp.int32)
            req_tables = updated_index.tables[s_req].astype(jnp.int32)
            sp_i32 = s_sp.astype(jnp.int32)
            top = _pallas_qsa_decode_topk_fp8(
                updated_index.pool,
                s_iq,
                req_tables,
                visible,
                sp_i32,
                ratio=ratio,
                topk_blocks=topk_blocks,
            )
            out = _pallas_qsa_decode_paged_attend_fp8(
                main_rows.pool,
                s_q,
                req_tables,
                top,
                s_pos.astype(jnp.int32),
                sp_i32,
                kv_scales,
                ratio=ratio,
                scale=scale,
            )
            return jnp.where(s_sp[:, None, None], out.astype(s_dout.dtype), s_dout)

        return None, lax.cond(jnp.any(s_sp), compute_sb, lambda: s_dout)

    if total_b <= max_subbatch:
        _, out = run_sb(None, (c_req, c_pos, c_iq, c_q, c_sp, c_dout))
        return out
    _, outs = lax.scan(
        run_sb,
        None,
        (
            _pad_chunks(c_req, chunk_size=sb, pad=pad),
            _pad_chunks(c_pos, chunk_size=sb, pad=pad),
            _pad_chunks(c_iq, chunk_size=sb, pad=pad),
            _pad_chunks(c_q, chunk_size=sb, pad=pad),
            _pad_chunks(c_sp, chunk_size=sb, pad=pad),
            _pad_chunks(c_dout, chunk_size=sb, pad=pad),
        ),
    )
    return outs.reshape(-1, *c_dout.shape[1:])[:total_b]


def _topk_single_req_paged(
    updated_index: _PagedRows,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    pages_per_tile: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
    use_pallas_gather: bool = False,
) -> jax.Array:
    """Whole-page pooled-key scan for M tokens of one request."""
    iq_m = iq.astype(matmul_dtype)
    max_visible = jnp.max(visible)
    page_tokens = updated_index.page_tokens
    blocks_per_page = page_tokens // ratio
    tile_blocks = pages_per_tile * blocks_per_page
    total_pages = updated_index.tables.shape[1]
    num_tiles = math.ceil(total_pages / pages_per_tile)
    tile_offsets = jnp.arange(tile_blocks, dtype=jnp.int32)
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    req_table = updated_index.tables[req]
    pad_p = num_tiles * pages_per_tile - total_pages
    if pad_p:
        req_table = jnp.pad(req_table, (0, pad_p))
    req_tiles = req_table.reshape(num_tiles, pages_per_tile)
    pack = updated_index.pool.shape[3]
    h = _POOLED_KEY_HEAD

    init = (
        jnp.full((iq.shape[0], topk_blocks), -jnp.inf, jnp.float32),
        jnp.zeros((iq.shape[0], topk_blocks), jnp.int32),
    )

    def scan_tile(carry, tile_idx):
        best_scores, best_ids = carry
        tile_start = tile_idx * tile_blocks

        def score_tile():
            pages = req_tiles[tile_idx]
            if use_pallas_gather:
                keys = _pallas_gather_pooled_index_pages_fp8(
                    updated_index.pool, pages
                ).astype(matmul_dtype)
            else:
                raw = updated_index.pool[pages]
                keys = raw[:, (ratio - 1) :: ratio, h // pack, h % pack, :index_head_dim]
                keys = keys.reshape(tile_blocks, index_head_dim).astype(matmul_dtype)
            bids = tile_start + tile_offsets
            keys = jnp.where((bids < max_visible)[:, None], keys, 0)
            dots = jnp.einsum(
                "mhd,bd->mhb", iq_m, keys, preferred_element_type=jnp.float32
            )
            scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d
            scores = jnp.where(bids[None, :] < visible[:, None], scores, -jnp.inf)
            k_take = min(topk_blocks, tile_blocks)
            t_scores, t_local = lax.top_k(scores, k_take)
            all_scores = jnp.concatenate([best_scores, t_scores], axis=-1)
            all_ids = jnp.concatenate([best_ids, tile_start + t_local], axis=-1)
            m_scores, m_idx = lax.top_k(all_scores, topk_blocks)
            return m_scores, jnp.take_along_axis(all_ids, m_idx, axis=-1)

        return lax.cond(tile_start < max_visible, score_tile, lambda: carry), None

    (_, top), _ = lax.scan(scan_tile, init, jnp.arange(num_tiles, dtype=jnp.int32))
    return top


def _attend_single_req_paged_flash(
    *,
    main_rows: _PagedRows,
    req: jax.Array,
    c_pos: jax.Array,
    c_sp: jax.Array,
    top: jax.Array,
    c_q: jax.Array,
    kv_scales: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ratio: int,
    scale: float,
    matmul_dtype: jnp.dtype,
    pages_per_tile: int = 4,
    use_pallas_gather: bool = False,
) -> jax.Array:
    """Online-softmax MXU attention over contiguous KV pages with exact QSA sparse mask."""
    m = c_q.shape[0]
    group = num_heads // num_kv_heads
    page_tokens = main_rows.page_tokens
    tile_tokens = pages_per_tile * page_tokens
    tile_blocks = tile_tokens // ratio
    total_pages = main_rows.tables.shape[1]
    num_tiles = math.ceil(total_pages / pages_per_tile)
    req_table = main_rows.tables[req]
    pad_p = num_tiles * pages_per_tile - total_pages
    if pad_p:
        req_table = jnp.pad(req_table, (0, pad_p))
    req_tiles = req_table.reshape(num_tiles, pages_per_tile)

    qg = c_q.astype(matmul_dtype).reshape(m, num_kv_heads, group, head_dim)
    safe_pos = jnp.where(c_sp, c_pos, 0)
    max_pos = jnp.max(safe_pos)
    tail_start = ((safe_pos + 1) // ratio) * ratio
    m_arange = jnp.arange(m, dtype=jnp.int32)[:, None]
    tok_offsets = jnp.arange(tile_tokens, dtype=jnp.int32)[None, :]
    k_heads = jnp.arange(num_kv_heads) * 2
    v_heads = k_heads + 1
    pack = main_rows.pool.shape[3]

    init_m = jnp.full((m, num_kv_heads, group), -jnp.inf, dtype=jnp.float32)
    init_l = jnp.zeros((m, num_kv_heads, group), dtype=jnp.float32)
    init_acc = jnp.zeros((m, num_kv_heads, group, head_dim), dtype=jnp.float32)

    def scan_kv_tile(carry, tile_idx):
        m_prev, l_prev, acc_prev = carry
        tile_tok0 = tile_idx * tile_tokens
        tile_b0 = tile_idx * tile_blocks

        def compute_tile():
            pages = req_tiles[tile_idx]
            if use_pallas_gather:
                k_tile, v_tile = _pallas_gather_kv_pages_fp8(
                    main_rows.pool, pages, kv_scales
                )
                k_tile = k_tile.astype(matmul_dtype)
                v_tile = v_tile.astype(matmul_dtype)
            else:
                raw = main_rows.pool[pages].reshape(
                    tile_tokens, *main_rows.pool.shape[2:]
                )
                k_raw = raw[:, k_heads // pack, k_heads % pack, :head_dim]
                v_raw = raw[:, v_heads // pack, v_heads % pack, :head_dim]
                k_tile = (k_raw.astype(jnp.float32) * kv_scales[0]).astype(matmul_dtype)
                v_tile = (v_raw.astype(jnp.float32) * kv_scales[1]).astype(matmul_dtype)
            tile_pos = tile_tok0 + tok_offsets
            valid_tok = (tile_pos[0] <= max_pos)[:, None, None]
            k_tile = jnp.where(valid_tok, k_tile, 0)
            v_tile = jnp.where(valid_tok, v_tile, 0)

            in_tile = (top >= tile_b0) & (top < tile_b0 + tile_blocks) & c_sp[:, None]
            local_b = jnp.where(in_tile, top - tile_b0, 0)
            block_counts = (
                jnp.zeros((m, tile_blocks), dtype=jnp.int32)
                .at[m_arange, local_b]
                .add(in_tile.astype(jnp.int32))
            )
            selected_tok = jnp.repeat(block_counts > 0, ratio, axis=1)
            is_tail = (
                (tile_pos >= tail_start[:, None])
                & (tile_pos <= safe_pos[:, None])
                & c_sp[:, None]
            )
            keep = selected_tok | is_tail

            logits = (
                jnp.einsum(
                    "mkgd,skd->mkgs", qg, k_tile, preferred_element_type=jnp.float32
                )
                * scale
            )
            logits = jnp.where(keep[:, None, None, :], logits, -jnp.inf)

            tile_m = jnp.max(logits, axis=-1)
            m_new = jnp.maximum(m_prev, tile_m)
            safe_m = jnp.where(m_new > -jnp.inf, m_new, 0.0)
            alpha = jnp.where(m_new > -jnp.inf, jnp.exp(m_prev - safe_m), 0.0)
            p = jnp.where(
                keep[:, None, None, :], jnp.exp(logits - safe_m[..., None]), 0.0
            )
            l_new = l_prev * alpha + jnp.sum(p, axis=-1)
            pv = jnp.einsum(
                "mkgs,skd->mkgd",
                p.astype(matmul_dtype),
                v_tile,
                preferred_element_type=jnp.float32,
            )
            acc_new = acc_prev * alpha[..., None] + pv
            return (m_new, l_new, acc_new)

        return lax.cond(tile_tok0 <= max_pos, compute_tile, lambda: carry), None

    (m_fin, l_fin, acc_fin), _ = lax.scan(
        scan_kv_tile,
        (init_m, init_l, init_acc),
        jnp.arange(num_tiles, dtype=jnp.int32),
    )
    out = acc_fin / jnp.maximum(l_fin[..., None], 1e-30)
    return out.reshape(m, num_heads, head_dim)


def _topk_for_req(
    updated_index: _PagedRows,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    tile_size: int,
    num_tiles: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Shared pooled-key scan over block tiles for M tokens of one request."""
    iq_m = iq.astype(matmul_dtype)
    max_visible = jnp.max(visible)
    tile_offsets = jnp.arange(tile_size, dtype=jnp.int32)
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    init = (
        jnp.full((iq.shape[0], topk_blocks), -jnp.inf, jnp.float32),
        jnp.zeros((iq.shape[0], topk_blocks), jnp.int32),
    )

    def scan_tile(
        carry: tuple[jax.Array, jax.Array], tile_idx: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        best_scores, best_ids = carry
        tile_start = tile_idx * tile_size

        def score_tile() -> tuple[jax.Array, jax.Array]:
            bids = tile_start + tile_offsets
            keys = updated_index.read(
                updated_index.slots(req, bids * ratio + ratio - 1),
                _POOLED_KEY_HEAD,
                index_head_dim,
            ).astype(matmul_dtype)
            keys = jnp.where((bids < max_visible)[:, None], keys, 0)
            dots = jnp.einsum(
                "mhd,bd->mhb",
                iq_m,
                keys,
                preferred_element_type=jnp.float32,
            )
            scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d
            scores = jnp.where(bids[None, :] < visible[:, None], scores, -jnp.inf)
            t_scores, t_local = jax.lax.top_k(scores, topk_blocks)
            all_scores = jnp.concatenate([best_scores, t_scores], axis=-1)
            all_ids = jnp.concatenate([best_ids, tile_start + t_local], axis=-1)
            m_scores, m_idx = jax.lax.top_k(all_scores, topk_blocks)
            return m_scores, jnp.take_along_axis(all_ids, m_idx, axis=-1)

        return (
            jax.lax.cond(tile_start < max_visible, score_tile, lambda: carry),
            None,
        )

    (_, top), _ = jax.lax.scan(scan_tile, init, jnp.arange(num_tiles, dtype=jnp.int32))
    return top


def _attend_one(
    args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    main_rows: _PagedRows,
    kv_scales: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ratio: int,
    scale: float,
    matmul_dtype: jnp.dtype,
) -> jax.Array:
    """Computes sparse GQA attention for one token over selected blocks + tail."""
    req, pos, top, qh = args
    group = num_heads // num_kv_heads
    k_heads = jnp.arange(num_kv_heads) * 2
    visible_blocks = (pos + 1) // ratio
    selected = (top[:, None] * ratio + jnp.arange(ratio)).reshape(-1)
    tail = visible_blocks * ratio + jnp.arange(ratio - 1)
    keep = jnp.concatenate([jnp.ones(selected.shape, bool), tail <= pos])
    slots = main_rows.slots(req, jnp.concatenate([selected, tail]))
    k = main_rows.read(slots, k_heads, head_dim)
    v = main_rows.read(slots, k_heads + 1, head_dim)
    k = jnp.where(
        keep[:, None, None],
        (k.astype(jnp.float32) * kv_scales[0]).astype(matmul_dtype),
        0,
    )
    v = jnp.where(
        keep[:, None, None],
        (v.astype(jnp.float32) * kv_scales[1]).astype(matmul_dtype),
        0,
    )
    qg = qh.astype(matmul_dtype).reshape(num_kv_heads, group, head_dim)
    logits = jnp.where(
        keep,
        jnp.einsum("kgd,skd->kgs", qg, k, preferred_element_type=jnp.float32) * scale,
        -jnp.inf,
    )
    probs = jax.nn.softmax(logits, axis=-1).astype(matmul_dtype)
    return jnp.einsum(
        "kgs,skd->kgd", probs, v, preferred_element_type=jnp.float32
    ).reshape(num_heads, head_dim)


def _pad_chunks(arr: jax.Array, *, chunk_size: int, pad: int) -> jax.Array:
    if pad:
        arr = jnp.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1))
    return arr.reshape(-1, chunk_size, *arr.shape[1:])


def _run_sparse_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    dense_out: jax.Array,
    request: jax.Array,
    positions: jax.Array,
    sparse: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    kv_scales: jax.Array,
    num_reqs: int,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    ratio: int,
    topk_blocks: int,
    scale: float,
    token_batch: int,
    block_tile: int,
) -> jax.Array:
    """Chunked tiled sparse attention replacing dense_out where sparse is True."""
    updated_index = _PagedRows(index_pool, block_tables, num_reqs)
    main_rows = _PagedRows(main_pool, block_tables, num_reqs)
    num_table_pages = updated_index.tables.shape[1]
    matmul_dtype = q.dtype

    use_pallas_decode = _can_use_pallas_qsa_decode(
        main_pool,
        index_pool,
        num_table_pages,
        num_kv_heads,
        head_dim,
        index_head_dim,
        ratio,
        topk_blocks,
    )
    use_paged_prefill = _can_use_paged_flash_prefill(
        main_pool,
        index_pool,
        num_table_pages,
        ratio,
        topk_blocks,
        block_tile,
    )
    use_pallas_gather = use_pallas_decode

    # Fast decode path: for decode buckets (num_tokens <= 64), run ring-buffered Pallas directly.
    if use_pallas_decode and num_tokens <= _PALLAS_DECODE_MAX_SUBBATCH:
        return _decode_pallas_subbatched(
            updated_index=updated_index,
            main_rows=main_rows,
            c_req=request,
            c_pos=positions,
            c_iq=index_q,
            c_q=q,
            c_sp=sparse,
            c_dout=dense_out,
            kv_scales=kv_scales,
            ratio=ratio,
            topk_blocks=topk_blocks,
            scale=scale,
        )

    if use_paged_prefill:
        blocks_per_page = main_rows.page_tokens // ratio
        idx_pages_per_tile = min(
            num_table_pages, max(1, min(8, block_tile // blocks_per_page))
        )
        attn_pages_per_tile = min(num_table_pages, 4)

        def _run_single_req_paged(c_req, c_pos, c_iq, c_q, c_sp, c_dout):
            first_sp = jnp.argmax(c_sp)
            req_id = c_req[first_sp]
            vis = jnp.where(c_sp, (c_pos + 1) // ratio, 0)
            top = _topk_single_req_paged(
                updated_index,
                req_id,
                vis,
                c_iq,
                ratio=ratio,
                topk_blocks=topk_blocks,
                pages_per_tile=idx_pages_per_tile,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
                use_pallas_gather=use_pallas_gather,
            )
            c_out = _attend_single_req_paged_flash(
                main_rows=main_rows,
                req=req_id,
                c_pos=c_pos,
                c_sp=c_sp,
                top=top,
                c_q=c_q,
                kv_scales=kv_scales,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                ratio=ratio,
                scale=scale,
                matmul_dtype=matmul_dtype,
                pages_per_tile=attn_pages_per_tile,
                use_pallas_gather=use_pallas_gather,
            )
            return jnp.where(c_sp[:, None, None], c_out.astype(dense_out.dtype), c_dout)

        def _compact_pallas_decode(c_req, c_pos, c_iq, c_q, mask, c_dout, count):
            """Compacts <= 64 sparse tokens into a single B=64 Pallas decode call."""
            m = c_req.shape[0]
            sb = min(m, _PALLAS_DECODE_MAX_SUBBATCH)
            idx = jnp.nonzero(mask, size=sb, fill_value=0)[0].astype(jnp.int32)
            slot_valid = jnp.arange(sb, dtype=jnp.int32) < count
            dec_out = _decode_pallas_subbatched(
                updated_index=updated_index,
                main_rows=main_rows,
                c_req=c_req[idx],
                c_pos=c_pos[idx],
                c_iq=c_iq[idx],
                c_q=c_q[idx],
                c_sp=slot_valid,
                c_dout=c_dout[idx],
                kv_scales=kv_scales,
                ratio=ratio,
                topk_blocks=topk_blocks,
                scale=scale,
            )
            # Send invalid compacted slots to a 1-row scratch pad so index 0 is never clobbered.
            safe_idx = jnp.where(slot_valid, idx, m)
            padded = jnp.pad(c_dout, ((0, 1), (0, 0), (0, 0)))
            return padded.at[safe_idx].set(dec_out.astype(c_dout.dtype))[:m]

        def _run_mixed_chunks():
            chunk_size = min(num_tokens, _PAGED_PREFILL_CHUNK)
            pad = (-num_tokens) % chunk_size

            def run_chunk(_, chunk):
                c_req, c_pos, c_iq, c_q, c_sp, c_dout = chunk

                def compute_chunk():
                    first_sp = jnp.argmax(c_sp)
                    same_req = jnp.all((c_req == c_req[first_sp]) | (~c_sp))

                    def single_req():
                        return _run_single_req_paged(
                            c_req, c_pos, c_iq, c_q, c_sp, c_dout
                        )

                    def multi_req():
                        # Handle straddling chunks (e.g. decode prefix + prefill suffix,
                        # or 2 prefill requests meeting mid-chunk) without falling into
                        # 8x per-token Pallas decode loops!
                        cand0 = c_req[0]
                        cand1 = c_req[chunk_size // 2]
                        cand2 = c_req[chunk_size - 1]
                        cnt0 = jnp.sum(c_sp & (c_req == cand0))
                        cnt1 = jnp.sum(c_sp & (c_req == cand1))
                        cnt2 = jnp.sum(c_sp & (c_req == cand2))
                        maj_req = jnp.where(cnt1 >= cnt0, cand1, cand0)
                        maj_cnt = jnp.maximum(cnt1, cnt0)
                        maj_req = jnp.where(cnt2 > maj_cnt, cand2, maj_req)
                        maj_cnt = jnp.maximum(cnt2, maj_cnt)

                        def split_dominant():
                            maj_mask = c_sp & (c_req == maj_req)
                            out1 = _run_single_req_paged(
                                c_req, c_pos, c_iq, c_q, maj_mask, c_dout
                            )
                            rem_mask = c_sp & (~maj_mask)
                            rem_cnt = jnp.sum(rem_mask)

                            def handle_rem():
                                first_r = jnp.argmax(rem_mask)
                                same_r = jnp.all(
                                    (c_req == c_req[first_r]) | (~rem_mask)
                                )

                                def rem_single():
                                    return _run_single_req_paged(
                                        c_req, c_pos, c_iq, c_q, rem_mask, out1
                                    )

                                def rem_multi():
                                    if use_pallas_decode:
                                        return lax.cond(
                                            rem_cnt <= _PALLAS_DECODE_MAX_SUBBATCH,
                                            lambda: _compact_pallas_decode(
                                                c_req,
                                                c_pos,
                                                c_iq,
                                                c_q,
                                                rem_mask,
                                                out1,
                                                rem_cnt,
                                            ),
                                            lambda: _decode_pallas_subbatched(
                                                updated_index=updated_index,
                                                main_rows=main_rows,
                                                c_req=c_req,
                                                c_pos=c_pos,
                                                c_iq=c_iq,
                                                c_q=c_q,
                                                c_sp=rem_mask,
                                                c_dout=out1,
                                                kv_scales=kv_scales,
                                                ratio=ratio,
                                                topk_blocks=topk_blocks,
                                                scale=scale,
                                            ),
                                        )
                                    return _run_reference_per_token(
                                        updated_index=updated_index,
                                        main_rows=main_rows,
                                        c_req=c_req,
                                        c_pos=c_pos,
                                        c_iq=c_iq,
                                        c_q=c_q,
                                        c_sp=rem_mask,
                                        c_dout=out1,
                                        kv_scales=kv_scales,
                                        num_heads=num_heads,
                                        num_kv_heads=num_kv_heads,
                                        head_dim=head_dim,
                                        index_head_dim=index_head_dim,
                                        ratio=ratio,
                                        topk_blocks=topk_blocks,
                                        scale=scale,
                                        block_tile=block_tile,
                                        matmul_dtype=matmul_dtype,
                                    )

                                return lax.cond(
                                    same_r & (rem_cnt >= 16), rem_single, rem_multi
                                )

                            return lax.cond(rem_cnt > 0, handle_rem, lambda: out1)

                        def all_decode():
                            if use_pallas_decode:
                                sp_cnt = jnp.sum(c_sp)
                                return lax.cond(
                                    sp_cnt <= _PALLAS_DECODE_MAX_SUBBATCH,
                                    lambda: _compact_pallas_decode(
                                        c_req, c_pos, c_iq, c_q, c_sp, c_dout, sp_cnt
                                    ),
                                    lambda: _decode_pallas_subbatched(
                                        updated_index=updated_index,
                                        main_rows=main_rows,
                                        c_req=c_req,
                                        c_pos=c_pos,
                                        c_iq=c_iq,
                                        c_q=c_q,
                                        c_sp=c_sp,
                                        c_dout=c_dout,
                                        kv_scales=kv_scales,
                                        ratio=ratio,
                                        topk_blocks=topk_blocks,
                                        scale=scale,
                                    ),
                                )
                            return _run_reference_per_token(
                                updated_index=updated_index,
                                main_rows=main_rows,
                                c_req=c_req,
                                c_pos=c_pos,
                                c_iq=c_iq,
                                c_q=c_q,
                                c_sp=c_sp,
                                c_dout=c_dout,
                                kv_scales=kv_scales,
                                num_heads=num_heads,
                                num_kv_heads=num_kv_heads,
                                head_dim=head_dim,
                                index_head_dim=index_head_dim,
                                ratio=ratio,
                                topk_blocks=topk_blocks,
                                scale=scale,
                                block_tile=block_tile,
                                matmul_dtype=matmul_dtype,
                            )

                        return lax.cond(maj_cnt >= 32, split_dominant, all_decode)

                    return lax.cond(same_req, single_req, multi_req)

                return None, lax.cond(jnp.any(c_sp), compute_chunk, lambda: c_dout)

            _, chunks_out = lax.scan(
                run_chunk,
                None,
                (
                    _pad_chunks(request, chunk_size=chunk_size, pad=pad),
                    _pad_chunks(positions, chunk_size=chunk_size, pad=pad),
                    _pad_chunks(index_q, chunk_size=chunk_size, pad=pad),
                    _pad_chunks(q, chunk_size=chunk_size, pad=pad),
                    _pad_chunks(sparse, chunk_size=chunk_size, pad=pad),
                    _pad_chunks(dense_out, chunk_size=chunk_size, pad=pad),
                ),
            )
            return chunks_out.reshape(-1, num_heads, head_dim)[:num_tokens]

        # For large pure single-request prefill steps (> 512 tokens), amortize KV page reads
        # across 2048-token chunks instead of 512-token chunks.
        if num_tokens > _PAGED_PREFILL_CHUNK:
            first_sp_all = jnp.argmax(sparse)
            same_all = jnp.all((request == request[first_sp_all]) | (~sparse))

            def _run_pure_prefill():
                big_chunk = min(num_tokens, _PAGED_PURE_PREFILL_CHUNK)
                pad_b = (-num_tokens) % big_chunk
                if num_tokens <= _PAGED_PURE_PREFILL_CHUNK:
                    return _run_single_req_paged(
                        request, positions, index_q, q, sparse, dense_out
                    )

                def _big_step(_, chunk):
                    c_req, c_pos, c_iq, c_q, c_sp, c_dout = chunk
                    return None, lax.cond(
                        jnp.any(c_sp),
                        lambda: _run_single_req_paged(
                            c_req, c_pos, c_iq, c_q, c_sp, c_dout
                        ),
                        lambda: c_dout,
                    )

                _, outs = lax.scan(
                    _big_step,
                    None,
                    (
                        _pad_chunks(request, chunk_size=big_chunk, pad=pad_b),
                        _pad_chunks(positions, chunk_size=big_chunk, pad=pad_b),
                        _pad_chunks(index_q, chunk_size=big_chunk, pad=pad_b),
                        _pad_chunks(q, chunk_size=big_chunk, pad=pad_b),
                        _pad_chunks(sparse, chunk_size=big_chunk, pad=pad_b),
                        _pad_chunks(dense_out, chunk_size=big_chunk, pad=pad_b),
                    ),
                )
                return outs.reshape(-1, num_heads, head_dim)[:num_tokens]

            return lax.cond(same_all, _run_pure_prefill, _run_mixed_chunks)

        return _run_mixed_chunks()

    # General fallback for small test geometries (page_size < 64 or tiny block_tile).
    total_blocks = updated_index.max_tokens // ratio
    tile_size = min(max(block_tile, topk_blocks), total_blocks)
    num_tiles = math.ceil(total_blocks / tile_size)
    chunk_size = min(num_tokens, token_batch)
    pad = (-num_tokens) % chunk_size

    def topk(req: jax.Array, visible: jax.Array, iq: jax.Array) -> jax.Array:
        return _topk_for_req(
            updated_index,
            req,
            visible,
            iq,
            ratio=ratio,
            topk_blocks=topk_blocks,
            tile_size=tile_size,
            num_tiles=num_tiles,
            matmul_dtype=matmul_dtype,
            index_head_dim=index_head_dim,
        )

    def attend(
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        return _attend_one(
            args,
            main_rows=main_rows,
            kv_scales=kv_scales,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            ratio=ratio,
            scale=scale,
            matmul_dtype=matmul_dtype,
        )

    def one_tok(
        _: None,
        tok: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        req, pos, iq, qh, sp, dout = tok

        def compute() -> jax.Array:
            top = topk(req, ((pos + 1) // ratio)[None], iq[None])[0]
            return attend((req, pos, top, qh)).astype(dense_out.dtype)

        return None, jax.lax.cond(sp, compute, lambda: dout)

    def run_chunk(
        _: None,
        chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        c_req, c_pos, c_iq, c_q, c_sp, c_dout = chunk

        def single_req() -> jax.Array:
            top = topk(c_req[0], (c_pos + 1) // ratio, c_iq)
            c_out = jax.lax.map(
                attend,
                (c_req, c_pos, top, c_q),
                batch_size=min(chunk_size, _SPARSE_ATTN_BATCH),
            )
            return jnp.where(c_sp[:, None, None], c_out.astype(dense_out.dtype), c_dout)

        def per_token() -> jax.Array:
            _, out = jax.lax.scan(
                one_tok, None, (c_req, c_pos, c_iq, c_q, c_sp, c_dout)
            )
            return out

        def compute_chunk() -> jax.Array:
            return jax.lax.cond(jnp.all(c_req == c_req[0]), single_req, per_token)

        return None, jax.lax.cond(jnp.any(c_sp), compute_chunk, lambda: c_dout)

    _, chunks_out = jax.lax.scan(
        run_chunk,
        None,
        (
            _pad_chunks(request, chunk_size=chunk_size, pad=pad),
            _pad_chunks(positions, chunk_size=chunk_size, pad=pad),
            _pad_chunks(index_q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(sparse, chunk_size=chunk_size, pad=pad),
            _pad_chunks(dense_out, chunk_size=chunk_size, pad=pad),
        ),
    )
    return chunks_out.reshape(-1, num_heads, head_dim)[:num_tokens]


def _run_reference_per_token(
    *,
    updated_index: _PagedRows,
    main_rows: _PagedRows,
    c_req: jax.Array,
    c_pos: jax.Array,
    c_iq: jax.Array,
    c_q: jax.Array,
    c_sp: jax.Array,
    c_dout: jax.Array,
    kv_scales: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    ratio: int,
    topk_blocks: int,
    scale: float,
    block_tile: int,
    matmul_dtype: jnp.dtype,
) -> jax.Array:
    """Reference per-token fallback for non-Pallas multi-request chunks."""
    total_blocks = updated_index.max_tokens // ratio
    tile_size = min(max(block_tile, topk_blocks), total_blocks)
    num_tiles = math.ceil(total_blocks / tile_size)

    def one_tok(_, tok):
        req, pos, iq, qh, sp, dout = tok

        def compute():
            top = _topk_for_req(
                updated_index,
                req,
                ((pos + 1) // ratio)[None],
                iq[None],
                ratio=ratio,
                topk_blocks=topk_blocks,
                tile_size=tile_size,
                num_tiles=num_tiles,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
            )[0]
            return _attend_one(
                (req, pos, top, qh),
                main_rows=main_rows,
                kv_scales=kv_scales,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                ratio=ratio,
                scale=scale,
                matmul_dtype=matmul_dtype,
            ).astype(c_dout.dtype)

        return None, lax.cond(sp, compute, lambda: dout)

    _, out = lax.scan(one_tok, None, (c_req, c_pos, c_iq, c_q, c_sp, c_dout))
    return out


def _token_requests(
    query_start_loc: jax.Array, num_tokens: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each token's request, its offset in the chunk, and whether it is real."""
    num_reqs = query_start_loc.shape[0] - 1
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc[1:], tokens, side="right"), 0, num_reqs - 1
    ).astype(jnp.int32)
    chunk_pos = tokens - query_start_loc[request]
    valid = tokens < query_start_loc[num_reqs]
    return request, chunk_pos, valid


class _PagedRows:
    """Token rows of an attention-shaped pool [pages, page, h2/pack, pack, D]."""

    def __init__(self, pool: jax.Array, block_tables: jax.Array, num_reqs: int) -> None:
        if pool.ndim != _POOL_NDIM:
            raise NotImplementedError(
                f"Qwen4Exp QSA requires a 5-D NHD KV pool, got {pool.shape}."
            )
        self.pool = pool
        self.page_tokens = pool.shape[1]
        self.tables = block_tables.reshape(num_reqs, -1)
        self.max_tokens = self.tables.shape[1] * self.page_tokens

    def slots(self, request: jax.Array, position: jax.Array) -> jax.Array:
        position = jnp.clip(position, 0, self.max_tokens - 1)
        page = self.tables[request, position // self.page_tokens]
        return page * self.page_tokens + position % self.page_tokens

    def read(self, slots: jax.Array, heads: int | jax.Array, dim: int) -> jax.Array:
        """Rows [..., (heads,) dim] at ``slots``; K of kv head h is 2h, V is 2h + 1."""
        pool = self.pool
        rows = pool.reshape(-1, *pool.shape[2:])[slots]
        pack = pool.shape[3]
        heads = jnp.asarray(heads)
        return rows[..., heads // pack, heads % pack, :dim]


def _write_index_rows(
    pool: jax.Array,
    slots: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    num_kv_heads: int,
) -> jax.Array:
    """Write K = keys (head 0), V = values (head 1) to every kv head at slots."""
    num_tokens, dim = keys.shape
    groups, pack, width = pool.shape[2:]
    kv = jnp.stack([keys, values], axis=1)
    kv = jnp.tile(kv, (1, num_kv_heads, 1))
    kv = jnp.pad(kv, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim)))
    if pool.dtype == jnp.float8_e4m3fn:
        kv = jnp.clip(kv, -_FP8_MAX, _FP8_MAX)
    kv = kv.astype(pool.dtype).reshape(num_tokens, groups, pack, width)
    flat = pool.reshape(-1, groups, pack, width)
    return flat.at[slots].set(kv).reshape(pool.shape)


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """GemmaRMSNorm in fp32: x / rms(x) * (1 + weight)."""
    x32 = x.astype(jnp.float32)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * (1.0 + weight.astype(jnp.float32))).astype(x.dtype)


def _rope(x: jax.Array, cos_sin: jax.Array) -> jax.Array:
    """NeoX RoPE on the first ``cos_sin.shape[-1]`` dims using per-token rows."""
    rotary_dim = cos_sin.shape[-1]
    half = rotary_dim // 2
    cs = cos_sin.astype(jnp.float32)
    cos, sin = cs[:, :half], cs[:, half:]
    if x.ndim == _Q_NDIM:
        cos, sin = cos[:, None, :], sin[:, None, :]
    rot = x[..., :rotary_dim].astype(jnp.float32)
    x1, x2 = rot[..., :half], rot[..., half:]
    rot = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return jnp.concatenate([rot.astype(x.dtype), x[..., rotary_dim:]], axis=-1)
