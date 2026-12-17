#ifndef LLM_MLX_QSA_ATTENTION_HPP
#define LLM_MLX_QSA_ATTENTION_HPP

#if LMP_HAVE_MLX

// Qwen Sparse Attention (QSA) indexer and sparse attention execution.
//
// Transcribed from ml-explore/mlx-lm `mlx_lm/models/qwen4_exp/layers.py` (`QSAIndexer`
// and `Attention._sparse_attention`), with exact speculative-decoding rollback support:
//   - `QsaIndexerCache` stores `raw_k` in `kv.keys` and rolling-mean pooled + RoPE'd
//     `block_keys` (aligned at each block's final token row `t = r-1, 2r-1, ...`) in
//     `kv.values`. Because both are indexed by token position, `truncate_to(cp.seq_len)`
//     rolls back partial and complete blocks bit-identically with zero extra state.
//   - Dense fast path: when `kv_len <= indexer_budget`, returns `std::nullopt` and
//     attention executes standard fused causal SDPA with zero overhead.
//   - Sparse path: scores compressed blocks via `sum_h(relu(q @ kb^T)) / sqrt(d_idx)`,
//     picks causal top-k blocks + the query's own partial block, and runs gather-SDPA
//     (decode `S == 1`, long-context prefill `kv_len >= 32768`) or masked fused SDPA.

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "kv_cache.hpp"
#include "qwen35_moe_config.hpp"
#include "weight_store.hpp"

#include "mlx/fast.h"
#include "mlx/ops.h"

namespace lmp::model::mlxl {

namespace mx = mlx::core;

struct QsaIndexerCache {
    KVCache kv{};

    void clear() noexcept { kv.clear(); }
    void truncate_to(int n) noexcept { kv.truncate_to(n); }
    void collect_live(std::vector<mx::array>& out) const { kv.collect_live(out); }
    [[nodiscard]] int offset() const noexcept { return kv.offset; }
};

struct QsaSelection {
    mx::array tok;   // [B, S, (k + 1) * r] int32 key positions clamped to [0, kv_len - 1]
    mx::array valid; // [B, S, (k + 1) * r] bool causal + bounds validity mask
};

inline std::optional<QsaSelection> qsa_select_blocks(const Qwen35MoeConfig& cfg,
                                                     const WeightStore& weights,
                                                     const std::string& p,
                                                     const mx::array& x,
                                                     QsaIndexerCache& idx_cache) {
    namespace ff = mx::fast;
    const int B = static_cast<int>(x.shape()[0]);
    const int S = static_cast<int>(x.shape()[1]);
    const int n_heads = cfg.indexer_n_heads;
    const int head_dim = cfg.indexer_head_dim;
    const int token_budget = cfg.indexer_budget;
    const int r = cfg.indexer_compress_ratio;
    const int block_topk = token_budget / r;
    const int rotary_dim = static_cast<int>(cfg.head_dim * cfg.partial_rotary_factor);

    const mx::array qk = weights.linear(x, p + "indexer.index_qk_proj");
    const int split = n_heads * head_dim;
    const int qk_dim = static_cast<int>(qk.shape()[2]);
    mx::array q = mx::reshape(mx::slice(qk, {0, 0, 0}, {B, S, split}),
                              {B, S, n_heads, head_dim});
    mx::array raw_k = mx::reshape(mx::slice(qk, {0, 0, split}, {B, S, qk_dim}),
                                  {B, S, head_dim});

    const int offset = idx_cache.offset();

    // Update indexer cache: append raw_k to `kv.keys`, then compute rolling r-token mean
    // block keys ending at each newly appended row and write to `kv.values`.
    const mx::array raw_k_4d = mx::expand_dims(raw_k, 1); // [B, 1, S, head_dim]
    auto [keys_4d, _unused_v] = idx_cache.kv.update_and_fetch(raw_k_4d, raw_k_4d);
    (void)_unused_v;
    const int kv_len = idx_cache.offset();
    const mx::array keys_all = mx::reshape(keys_4d, {B, kv_len, head_dim});

    const int start = kv_len - S - (r - 1);
    const int valid_from = std::max(0, -start);
    if (valid_from < S) {
        const int slice_start = std::max(0, start);
        mx::array rows = mx::slice(keys_all, {0, slice_start, 0}, {B, kv_len, head_dim});
        if (start < 0) {
            // Left-pad so window `i` starts at `rows[:, i : i + r]` for all `i in [0, S)`.
            rows = mx::concatenate(
                {mx::zeros({B, -start, head_dim}, keys_all.dtype()), rows}, 1);
        }
        const int n_valid = S - valid_from;
        mx::array acc = mx::astype(
            mx::slice(rows, {0, valid_from, 0}, {B, valid_from + n_valid, head_dim}),
            mx::float32);
        for (int j = 1; j < r; ++j) {
            acc = mx::add(
                acc,
                mx::astype(mx::slice(rows, {0, valid_from + j, 0},
                                     {B, valid_from + n_valid + j, head_dim}),
                           mx::float32));
        }
        mx::array pooled = mx::astype(
            mx::multiply(acc, mx::array(1.0f / static_cast<float>(r), mx::float32)),
            keys_all.dtype());
        mx::array normed =
            ff::rms_norm(pooled, weights.get(p + "indexer.k_layernorm.weight"), cfg.rms_norm_eps);
        // Row `t` receives RoPE at `t - (r - 1)` >= 0: the first token of a block ending at `t`.
        const int rope_off = start + valid_from;
        mx::array block_k =
            ff::rope(normed, rotary_dim, false, cfg.rope_theta, 1.0f, rope_off);
        const int write_start = (kv_len - S) + valid_from;
        idx_cache.kv.values = mx::slice_update(
            *idx_cache.kv.values, mx::expand_dims(block_k, 1),
            {0, 0, write_start, 0}, {B, 1, kv_len, head_dim});
    }

    // Dense fast path: every visible token fits within the budget.
    if (kv_len <= token_budget) {
        return std::nullopt;
    }

    const int n_blocks = kv_len / r;
    const mx::array block_keys = mx::reshape(
        mx::slice(*idx_cache.kv.values, {0, 0, r - 1, 0}, {B, 1, n_blocks * r, head_dim},
                  {1, 1, r, 1}),
        {B, n_blocks, head_dim});

    q = mx::transpose(
        ff::rms_norm(q, weights.get(p + "indexer.q_layernorm.weight"), cfg.rms_norm_eps),
        {0, 2, 1, 3}); // [B, n_heads, S, head_dim]
    q = mx::astype(ff::rope(q, rotary_dim, false, cfg.rope_theta, 1.0f, offset), mx::float32);

    const mx::array q_pos =
        mx::add(mx::array(offset + 1, mx::int32), mx::arange(0, S, 1, mx::int32));
    const mx::array n_complete =
        mx::broadcast_to(mx::floor_divide(q_pos, mx::array(r, mx::int32)), {B, S});
    const bool all_visible = (offset + 1) >= (n_blocks * r);

    const int k = std::min(block_topk, n_blocks);
    constexpr int kTopkKeyBlock = 4096;
    const int step = (S <= 16) ? n_blocks : std::max(kTopkKeyBlock, k);
    const mx::array inv_sqrt_d =
        mx::array(1.0f / std::sqrt(static_cast<float>(head_dim)), mx::float32);
    const mx::array zero_f = mx::array(0.0f, mx::float32);
    const mx::array neg_inf =
        mx::array(-std::numeric_limits<float>::infinity(), mx::float32);

    std::optional<mx::array> best;
    std::optional<mx::array> ids;
    for (int s0 = 0; s0 < n_blocks; s0 += step) {
        const int s1 = std::min(n_blocks, s0 + step);
        mx::array kb = mx::slice(block_keys, {0, s0, 0}, {B, s1, head_dim});
        if (best.has_value()) {
            kb = mx::depends({kb}, {*best})[0];
        }
        // [B, 1, head_dim, chunk]
        mx::array kb_t =
            mx::transpose(mx::expand_dims(mx::astype(kb, mx::float32), 1), {0, 1, 3, 2});
        mx::array scores = mx::matmul(q, kb_t); // [B, n_heads, S, chunk]
        scores = mx::multiply(mx::sum(mx::maximum(scores, zero_f), 1), inv_sqrt_d); // [B, S, chunk]
        mx::array cols = mx::arange(s0, s1, 1, mx::int32);
        if (!all_visible) {
            scores = mx::where(mx::less(cols, mx::expand_dims(n_complete, -1)), scores, neg_inf);
        }
        cols = mx::broadcast_to(cols, scores.shape());
        if (best.has_value()) {
            scores = mx::concatenate({*best, scores}, -1);
            cols = mx::concatenate({*ids, cols}, -1);
        }
        const int cand = static_cast<int>(scores.shape().back());
        if (cand > k) {
            mx::array top = mx::slice(mx::argpartition(mx::negative(scores), k - 1, -1),
                                      {0, 0, 0}, {B, S, k});
            best = mx::take_along_axis(scores, top, -1);
            ids = mx::take_along_axis(cols, top, -1);
        } else {
            best = std::move(scores);
            ids = std::move(cols);
        }
    }

    // Append each query's own partial block (`n_complete`).
    mx::array all_ids = mx::concatenate({*ids, mx::expand_dims(n_complete, -1)}, -1);
    const mx::array r_arr = mx::array(r, mx::int32);
    const mx::array intra = mx::arange(0, r, 1, mx::int32);
    mx::array tok = mx::reshape(
        mx::add(mx::multiply(mx::expand_dims(all_ids, -1), r_arr), intra),
        {B, S, (k + 1) * r});
    mx::array picked = mx::concatenate(
        {mx::greater(*best, neg_inf), mx::ones({B, S, 1}, mx::bool_)}, -1);
    mx::array picked_rep = mx::repeat(picked, r, -1);
    mx::array max_pos = mx::expand_dims(mx::arange(kv_len - S, kv_len, 1, mx::int32), -1);
    mx::array valid = mx::logical_and(picked_rep, mx::less_equal(tok, max_pos));
    tok = mx::minimum(tok, mx::array(kv_len - 1, mx::int32));
    return QsaSelection{std::move(tok), std::move(valid)};
}

// Builds a dense boolean mask [B, 1, S, kv_len] for masked SDPA prefill when kv_len is
// below the sparse-gather threshold (matches mlx-lm `_key_mask`).
inline mx::array qsa_dense_mask(const QsaSelection& sel, int kv_len) {
    const int B = static_cast<int>(sel.tok.shape()[0]);
    const int S = static_cast<int>(sel.tok.shape()[1]);
    mx::array idx = mx::where(sel.valid, sel.tok, mx::array(kv_len, mx::int32));
    mx::array keep = mx::zeros({B, S, kv_len + 1}, mx::bool_);
    mx::array marked = mx::put_along_axis(keep, idx, mx::array(true), -1);
    return mx::expand_dims(mx::slice(marked, {0, 0, 0}, {B, S, kv_len}), 1);
}

// Runs attention over only the selected key positions (decode S == 1, or blocked prefill
// for long contexts where materialising a dense [S, kv_len] mask would be expensive).
inline mx::array qsa_sparse_sdpa(const mx::array& queries,
                                 const mx::array& k_cat,
                                 const mx::array& v_cat,
                                 const QsaSelection& sel,
                                 float scale) {
    namespace ff = mx::fast;
    const int B = static_cast<int>(queries.shape()[0]);
    const int H = static_cast<int>(queries.shape()[1]);
    const int S = static_cast<int>(queries.shape()[2]);
    const int n_kv = static_cast<int>(k_cat.shape()[1]);
    const int kv_len = static_cast<int>(k_cat.shape()[2]);

    if (S == 1 && B == 1) {
        const mx::array tok_1d = mx::reshape(sel.tok, {-1});
        const mx::array k_sel = mx::take(k_cat, tok_1d, 2);
        const mx::array v_sel = mx::take(v_cat, tok_1d, 2);
        return ff::scaled_dot_product_attention(
            queries, k_sel, v_sel, scale, "", mx::expand_dims(sel.valid, 1));
    }

    constexpr int kSparsePrefillMinContext = 32768;
    if (B > 1 || kv_len < kSparsePrefillMinContext) {
        return ff::scaled_dot_product_attention(
            queries, k_cat, v_cat, scale, "", qsa_dense_mask(sel, kv_len));
    }

    // Long-context prefill (B == 1, S > 1): query-blocked gather + SDPA per KV head.
    constexpr int kQueryBlock = 128;
    const int G = H / n_kv;
    const int D = static_cast<int>(queries.shape()[3]);
    const int M = static_cast<int>(sel.tok.shape()[2]);
    std::vector<mx::array> outs;
    for (int s0 = 0; s0 < S; s0 += kQueryBlock) {
        const int s1 = std::min(S, s0 + kQueryBlock);
        const int sb = s1 - s0;
        mx::array idx = mx::reshape(mx::slice(sel.tok, {0, s0, 0}, {1, s1, M}), {sb, M});
        if (!outs.empty()) {
            idx = mx::depends({idx}, {outs.back()})[0];
        }
        mx::array mask = mx::reshape(mx::slice(sel.valid, {0, s0, 0}, {1, s1, M}), {sb, 1, 1, M});
        std::vector<mx::array> group_outs;
        group_outs.reserve(static_cast<std::size_t>(n_kv));
        for (int g = 0; g < n_kv; ++g) {
            const mx::array kg_all = mx::reshape(
                mx::slice(k_cat, {0, g, 0, 0}, {1, g + 1, kv_len, D}), {kv_len, D});
            const mx::array vg_all = mx::reshape(
                mx::slice(v_cat, {0, g, 0, 0}, {1, g + 1, kv_len, D}), {kv_len, D});
            const mx::array k_g = mx::expand_dims(mx::take(kg_all, idx, 0), 1); // [sb, 1, M, D]
            const mx::array v_g = mx::expand_dims(mx::take(vg_all, idx, 0), 1);
            const mx::array q_sub = mx::expand_dims(
                mx::transpose(
                    mx::reshape(mx::slice(queries, {0, g * G, s0, 0}, {1, (g + 1) * G, s1, D}),
                                {G, sb, D}),
                    {1, 0, 2}),
                1); // [sb, 1, G, D]
            group_outs.push_back(
                ff::scaled_dot_product_attention(q_sub, k_g, v_g, scale, "", mask));
        }
        // Concatenate over G -> [sb, 1, H, D] -> reshape [sb, H, D]
        outs.push_back(mx::reshape(mx::concatenate(group_outs, 2), {sb, H, D}));
    }
    return mx::expand_dims(mx::transpose(mx::concatenate(outs, 0), {1, 0, 2}), 0); // [1, H, S, D]
}

} // namespace lmp::model::mlxl

#endif // LMP_HAVE_MLX

#endif // LLM_MLX_QSA_ATTENTION_HPP
