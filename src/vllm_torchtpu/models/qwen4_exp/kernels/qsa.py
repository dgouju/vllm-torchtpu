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
    pooled = jnp.where(((positions + 1) % ratio == 0)[:, None], pooled, 0)
    write_slots = jnp.where(valid, index_rows.slots(request, positions), 0)
    return _write_index_rows(index_pool, write_slots, raw_keys, pooled, num_kv_heads)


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
    """Whether the full-page Pallas Mosaic TPU QSA decode path applies."""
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
    """Full-page double-buffered Pallas Mosaic TPU indexer scorer + top_k."""
    B, H_idx, D_idx = iq.shape
    page_size = index_pool.shape[1]
    blocks_per_page = page_size // ratio
    num_table_pages = req_tables.shape[1]
    D_pool = index_pool.shape[4]
    inv_sqrt_d = 1.0 / math.sqrt(D_idx)
    H_pad = max(8, ((H_idx + 7) // 8) * 8)
    iq_pad = jnp.pad(iq.astype(jnp.bfloat16), ((0, 0), (0, H_pad - H_idx), (0, 0)))
    total_blocks = num_table_pages * blocks_per_page
    req_tables_1d = req_tables.reshape(-1).astype(jnp.int32)

    def kernel(
        req_tables_ref,
        visible_ref,
        sparse_ref,
        pool_hbm_ref,
        iq_vmem_ref,
        scores_vmem_ref,
        page_x2_ref,
        sems,
    ):
        b = pl.program_id(0)
        is_sp = sparse_ref[b]
        vis = visible_ref[b]
        num_vis_pages = jnp.minimum(
            (vis + blocks_per_page - 1) // blocks_per_page, num_table_pages
        )
        scores_vmem_ref[0] = jnp.full((8, total_blocks), -jnp.inf, dtype=jnp.float32)

        @pl.when((is_sp != 0) & (num_vis_pages > 0))
        def _score():
            iqv = iq_vmem_ref[0]
            h_mask = (
                lax.broadcasted_iota(jnp.int32, (H_pad, blocks_per_page), 0) < H_idx
            )
            folds = D_pool // 128
            b_page_base = b * num_table_pages

            def start_page(p_idx, buf):
                pg = req_tables_ref[b_page_base + p_idx]
                pltpu.make_async_copy(
                    pool_hbm_ref.at[pg], page_x2_ref.at[buf], sems.at[buf]
                ).start()

            def wait_page(p_idx, buf):
                pltpu.make_async_copy(
                    page_x2_ref.at[buf], page_x2_ref.at[buf], sems.at[buf]
                ).wait()

            start_page(0, 0)

            def page_body(p_idx, _):
                buf = p_idx & 1
                next_buf = buf ^ 1

                @pl.when(p_idx + 1 < num_vis_pages)
                def _prefetch():
                    start_page(p_idx + 1, next_buf)

                wait_page(p_idx, buf)
                pg_folded = (
                    page_x2_ref.bitcast(jnp.uint32)
                    .at[buf]
                    .reshape(page_size * folds, 128)
                )
                pk_u32 = pg_folded[
                    pl.ds((ratio - 1) * folds, blocks_per_page, ratio * folds)
                ]
                pk_fp8 = pltpu.bitcast(
                    (pk_u32 >> 8).astype(jnp.uint8), jnp.float8_e4m3fn
                )
                pk_bf16 = pk_fp8.astype(jnp.bfloat16)
                b_ids = p_idx * blocks_per_page + lax.broadcasted_iota(
                    jnp.int32, (blocks_per_page, D_idx), 0
                )
                pk_bf16 = jnp.where(b_ids < vis, pk_bf16, 0.0)
                dots = jnp.matmul(
                    iqv, pk_bf16.T, preferred_element_type=jnp.float32
                )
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
                scores_vmem_ref[
                    0, :, pl.ds(p_idx * blocks_per_page, blocks_per_page)
                ] = sc_2d
                return None

            lax.fori_loop(0, num_vis_pages, page_body, None)

    scores_out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((1, H_pad, D_idx), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 8, total_blocks), lambda b, *_: (b, 0, 0)),
            grid=(B,),
            scratch_shapes=[
                pltpu.VMEM((2, page_size, 1, 4, D_pool), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(
            shape=(B, 8, total_blocks), dtype=jnp.float32
        ),
        name=f"qsa_decode_score_b{B}",
    )(req_tables_1d, visible, sparse, index_pool, iq_pad)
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
    """Full-page double-buffered Pallas Mosaic TPU sparse decode attention."""
    B, H_q, D = q.shape
    page_size = main_pool.shape[1]
    blocks_per_page = page_size // ratio
    num_table_pages = req_tables.shape[1]
    total_blocks = num_table_pages * blocks_per_page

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
    page_active = (
        jnp.any(blk_bits != 0, axis=-1)
        | (has_tail[:, None] & (page_ids_grid == tail_page[:, None]))
    ) & (sparse[:, None] != 0)
    active_order = jnp.argsort(~page_active, axis=-1, stable=True).astype(jnp.int32)
    num_active_pages = jnp.sum(page_active, axis=-1, dtype=jnp.int32)

    # 1-D flatten avoids TPU 128-lane trailing padding in SMEM.
    blk_bits_1d = blk_bits.reshape(-1)
    req_tables_1d = req_tables.reshape(-1).astype(jnp.int32)
    active_order_1d = active_order.reshape(-1)

    H_pad = max(8, ((H_q + 7) // 8) * 8)
    q_pad = jnp.pad(q.astype(jnp.bfloat16), ((0, 0), (0, H_pad - H_q), (0, 0)))

    def kernel(
        req_tables_ref,
        blk_bits_ref,
        active_order_ref,
        num_active_ref,
        positions_ref,
        tail_start_ref,
        kv_scales_ref,
        pool_hbm_ref,
        q_vmem_ref,
        out_vmem_ref,
        kv_x2_ref,
        sems,
    ):
        b = pl.program_id(0)
        n_act = num_active_ref[b]

        @pl.when(n_act == 0)
        def _skip():
            out_vmem_ref[0] = jnp.zeros((H_pad, D), dtype=jnp.bfloat16)

        @pl.when(n_act > 0)
        def _run():
            k_scale = kv_scales_ref[0]
            v_scale = kv_scales_ref[1]
            eff_scale = scale * k_scale
            qv = q_vmem_ref[0]
            pos = positions_ref[b]
            t_start = tail_start_ref[b]
            b_page_base = b * num_table_pages

            col_iota = lax.broadcasted_iota(jnp.int32, (H_pad, page_size), 1)
            row_iota = lax.broadcasted_iota(jnp.int32, (page_size, D), 0)
            col_blk = col_iota >> 2
            col_word = col_blk >> 5
            col_bit = (col_blk & 31).astype(jnp.uint32)
            row_blk = row_iota >> 2
            row_word = row_blk >> 5
            row_bit = (row_blk & 31).astype(jnp.uint32)

            def start_page(step, buf):
                p_idx = active_order_ref[b_page_base + step]
                pg = req_tables_ref[b_page_base + p_idx]
                pltpu.make_async_copy(
                    pool_hbm_ref.at[pg], kv_x2_ref.at[buf], sems.at[buf]
                ).start()

            def wait_page(step, buf):
                pltpu.make_async_copy(
                    kv_x2_ref.at[buf], kv_x2_ref.at[buf], sems.at[buf]
                ).wait()

            start_page(0, 0)

            m_init = jnp.full((H_pad, 128), -jnp.inf, dtype=jnp.float32)
            l_init = jnp.zeros((H_pad, 128), dtype=jnp.float32)
            acc_init = jnp.zeros((H_pad, D), dtype=jnp.float32)

            def page_body(step, carry):
                m_prev, l_prev, acc_prev = carry
                buf = step & 1
                next_buf = buf ^ 1
                p_idx = active_order_ref[b_page_base + step]

                @pl.when(step + 1 < n_act)
                def _prefetch():
                    start_page(step + 1, next_buf)

                wait_page(step, buf)

                bits_base = (b_page_base + p_idx) * 4
                w0 = blk_bits_ref[bits_base]
                w1 = blk_bits_ref[bits_base + 1]
                w2 = blk_bits_ref[bits_base + 2]
                w3 = blk_bits_ref[bits_base + 3]

                def _expand_mask(word_idx, bit_idx, tok_pos):
                    word = jnp.where(
                        word_idx == 0,
                        w0,
                        jnp.where(
                            word_idx == 1, w1, jnp.where(word_idx == 2, w2, w3)
                        ),
                    )
                    sel = ((word >> bit_idx) & jnp.uint32(1)) != 0
                    is_tail = (tok_pos >= t_start) & (tok_pos <= pos)
                    return sel | is_tail

                tok_base = p_idx * page_size
                keep_col = _expand_mask(col_word, col_bit, tok_base + col_iota)
                keep_row = _expand_mask(row_word, row_bit, tok_base + row_iota)

                kv_u32 = (
                    kv_x2_ref.bitcast(jnp.uint32)
                    .at[buf]
                    .reshape(page_size, D)[...]
                )
                k_fp8 = pltpu.bitcast(kv_u32.astype(jnp.uint8), jnp.float8_e4m3fn)
                v_fp8 = pltpu.bitcast(
                    (kv_u32 >> 8).astype(jnp.uint8), jnp.float8_e4m3fn
                )
                k_bf16 = jnp.where(keep_row, k_fp8.astype(jnp.bfloat16), 0.0)
                v_bf16 = jnp.where(keep_row, v_fp8.astype(jnp.bfloat16), 0.0)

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
                return (m_new, l_new, acc_new)

            m_fin, l_fin, acc_fin = lax.fori_loop(
                0, n_act, page_body, (m_init, l_init, acc_init)
            )
            l_d = jnp.concatenate([l_fin] * (D // 128), axis=1)
            out = (acc_fin * v_scale) / jnp.maximum(l_d, 1e-30)
            out_vmem_ref[0] = out.astype(jnp.bfloat16)

    out_pad = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((1, H_pad, D), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, H_pad, D), lambda b, *_: (b, 0, 0)),
            grid=(B,),
            scratch_shapes=[
                pltpu.VMEM((2, page_size, 1, 4, D), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=(B, H_pad, D), dtype=jnp.bfloat16),
        name=f"qsa_decode_paged_b{B}",
    )(
        req_tables_1d,
        blk_bits_1d,
        active_order_1d,
        num_active_pages,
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
    """Runs full-page Pallas QSA decode in SMEM-safe sub-batches of <= 64 tokens."""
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
            raw = main_rows.pool[pages].reshape(tile_tokens, *main_rows.pool.shape[2:])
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

    # Fast decode path: for decode buckets (num_tokens <= 64), run full-page Pallas directly!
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
            )
            return jnp.where(c_sp[:, None, None], c_out.astype(dense_out.dtype), c_dout)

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
                        if use_pallas_decode:
                            return _decode_pallas_subbatched(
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
