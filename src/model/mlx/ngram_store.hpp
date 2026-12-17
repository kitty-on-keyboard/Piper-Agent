#ifndef LLM_MLX_NGRAM_STORE_HPP
#define LLM_MLX_NGRAM_STORE_HPP

// CPU mmap / SSD-offloaded storage for Qwen4's Per-Layer N-gram Embedding (PLE / Engram).
//
// In Qwen4-35B-A3B, Layer 2 (1-based `ple_layer_ids: [2]`, 0-based layer 1) carries 16
// hashed n-gram tables totaling ~20.48B parameters (~41 GB bf16, ~11.5 GB 4-bit). Loading
// them eagerly via `mx::load_safetensors()` pins them into wired Metal RAM and pushes
// 32-48 GB Macs over their safe working-set ceiling before token 0.
//
// `NgramStore` maps only the `.safetensors` byte ranges of those tables with POSIX
// `mmap(..., PROT_READ, MAP_PRIVATE)` + `MADV_RANDOM` (never `mlock()`), computes exact
// Qwen4 splitmix64 odd-multiplier prime-modulus n-gram hashes on CPU, and gathers ONLY
// the `S * ngram_heads` rows needed for the current prefill chunk or decode token.
//
// Supports all three checkpoint layouts in the wild with zero table copying:
//   - Per-head tables:  `...ngram_embedding.{0..H-1}.{weight,scales,biases}` (mlx-lm)
//   - Flat row shards:  `...ngram_embedding.shards.{0..N-1}.{weight,scales,biases}` (mlx-vlm)
//   - HF flat shards:   `...ngram_embedding.shard_{0..N-1}.weight` (Hugging Face)

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <simdjson.h>

#include "src/model/mlx/qwen35_moe_config.hpp"
#include "src/model/mlx/safetensors_mmap.hpp"
#include "src/platform/fs.hpp"

#if LMP_HAVE_MLX
#include "mlx/array.h"
#include "mlx/ops.h"
#endif

namespace lmp::model::mlxl {

// Exact splitmix64 / prime n-gram hashing math matching ml-explore/mlx-lm and
// huggingface/transformers `modeling_qwen4_moe.py`.
namespace ngram_hash {

inline constexpr std::uint64_t kGamma = 0x9E3779B97F4A7C15ULL;
inline constexpr std::uint64_t kM1 = 0xBF58476D1CE4E5B9ULL;
inline constexpr std::uint64_t kM2 = 0x94D049BB133111EBULL;
inline constexpr std::uint64_t kPrime1 = 10007ULL;

[[nodiscard]] inline constexpr std::uint64_t splitmix64(std::uint64_t v) noexcept {
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

[[nodiscard]] inline bool is_prime(std::int64_t v) noexcept {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (std::int64_t d = 3; d <= v / d; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

[[nodiscard]] inline std::int64_t nth_prime_after(std::int64_t start, int count) noexcept {
    std::int64_t p = start;
    for (int i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) {
            ++p;
        }
    }
    return p;
}

[[nodiscard]] inline std::vector<std::int64_t> build_multipliers(
    int vocab_size, int ngram_size, std::uint64_t seed, int ple_layer_index) {
    const std::uint64_t max_long = (std::uint64_t{1} << 63) - 1ULL;
    const std::uint64_t denom =
        vocab_size > 0 ? static_cast<std::uint64_t>(vocab_size) : 1ULL;
    const std::uint64_t half = std::max<std::uint64_t>(1ULL, (max_long / denom) / 2ULL);
    const std::uint64_t base_seed =
        seed + kPrime1 * static_cast<std::uint64_t>(ple_layer_index);
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(ngram_size));
    for (int i = 0; i < ngram_size; ++i) {
        const std::uint64_t s =
            base_seed + kGamma * static_cast<std::uint64_t>(i + 1);
        const std::uint64_t h = splitmix64(s);
        out.push_back(static_cast<std::int64_t>(2ULL * (h % half) + 1ULL));
    }
    return out;
}

struct LayerHashSpec {
    int layer_idx = -1; // 0-based decoder layer index
    int ple_layer_index = 0;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ngram_heads = 16;
    int head_dim = 128;
    int eos_token_id = 248044;
    std::vector<std::int64_t> multipliers; // [ngram_size]
    std::vector<std::int64_t> vocab_sizes; // [ngram_heads]
    std::vector<std::int64_t> offsets;     // [ngram_heads]
    std::int64_t total_rows = 0;
};

[[nodiscard]] inline LayerHashSpec build_layer_hash_spec(const Qwen35MoeConfig& cfg,
                                                         int layer_idx,
                                                         int ple_layer_index) {
    LayerHashSpec spec;
    spec.layer_idx = layer_idx;
    spec.ple_layer_index = ple_layer_index;
    spec.ngram_size = cfg.ngram_size;
    spec.heads_per_ngram = cfg.heads_per_ngram;
    spec.ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    spec.head_dim = spec.ngram_heads > 0 ? cfg.ple_embed_dim / spec.ngram_heads : 0;
    spec.eos_token_id = cfg.eos_token_id;
    spec.multipliers =
        build_multipliers(cfg.vocab_size, cfg.ngram_size, cfg.ngram_seed, ple_layer_index);

    spec.vocab_sizes.reserve(static_cast<std::size_t>(spec.ngram_heads));
    spec.offsets.reserve(static_cast<std::size_t>(spec.ngram_heads));
    std::int64_t total = 0;
    for (int h = 0; h < spec.ngram_heads; ++h) {
        const int g = ple_layer_index * spec.ngram_heads + h;
        const std::int64_t s = nth_prime_after(cfg.ngram_vocab_size_base - 1, g + 1);
        spec.vocab_sizes.push_back(s);
        spec.offsets.push_back(total);
        total += s;
    }
    spec.total_rows = total;
    return spec;
}

// Compute per-position per-head row indices [S * ngram_heads] (row-major: t * H + h),
// updating `prev_tokens` (length ngram_size - 1) to hold the trailing context tokens.
// Implements HF's `_shift_right_ignore_eos`: older tokens past an EOS read as EOS.
inline void compute_rows(const LayerHashSpec& spec,
                         const std::int32_t* ids,
                         std::size_t seq_len,
                         std::vector<std::int32_t>& prev_tokens,
                         std::vector<std::int64_t>& out_rows) {
    const int n = spec.ngram_size;
    const int hist_len = n - 1;
    if (static_cast<int>(prev_tokens.size()) != hist_len) {
        prev_tokens.assign(static_cast<std::size_t>(hist_len), spec.eos_token_id);
    }
    std::vector<std::int64_t> history;
    history.reserve(static_cast<std::size_t>(hist_len) + seq_len);
    for (std::int32_t t : prev_tokens) {
        history.push_back(static_cast<std::int64_t>(t));
    }
    for (std::size_t i = 0; i < seq_len; ++i) {
        history.push_back(static_cast<std::int64_t>(ids[i]));
    }

    // Update trailing history for next step.
    for (int i = 0; i < hist_len; ++i) {
        prev_tokens[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(
            history[history.size() - static_cast<std::size_t>(hist_len) +
                    static_cast<std::size_t>(i)]);
    }

    const std::size_t H = static_cast<std::size_t>(spec.ngram_heads);
    out_rows.resize(seq_len * H);
    const std::int64_t eos = static_cast<std::int64_t>(spec.eos_token_id);
    std::vector<std::int64_t> toks(static_cast<std::size_t>(n));

    for (std::size_t t = 0; t < seq_len; ++t) {
        toks[0] = history[t + static_cast<std::size_t>(n - 1)];
        toks[1] = history[t + static_cast<std::size_t>(n - 2)];
        for (int s = 2; s < n; ++s) {
            const std::int64_t older = history[t + static_cast<std::size_t>(n - 1 - s)];
            toks[static_cast<std::size_t>(s)] =
                (toks[static_cast<std::size_t>(s - 1)] == eos) ? eos : older;
        }
        std::uint64_t mixed = static_cast<std::uint64_t>(toks[0]) *
                              static_cast<std::uint64_t>(spec.multipliers[0]);
        for (int s = 1; s < n; ++s) {
            mixed ^= static_cast<std::uint64_t>(toks[static_cast<std::size_t>(s)]) *
                     static_cast<std::uint64_t>(spec.multipliers[static_cast<std::size_t>(s)]);
            const int lo = (s - 1) * spec.heads_per_ngram;
            for (int j = 0; j < spec.heads_per_ngram; ++j) {
                const std::size_t h = static_cast<std::size_t>(lo + j);
                const std::uint64_t mod = static_cast<std::uint64_t>(spec.vocab_sizes[h]);
                out_rows[t * H + h] = static_cast<std::int64_t>(mixed % mod);
            }
        }
    }
}

} // namespace ngram_hash

// Identifies whether a safetensors tensor key belongs to a Qwen4 PLE n-gram table
// (which `WeightStore` skips so `NgramStore` serves it via read-only `mmap`).
[[nodiscard]] inline bool is_ngram_table_key(std::string_view key) noexcept {
    return key.find(".ngram_embedding.") != std::string_view::npos;
}

class NgramStore {
public:
    enum class Layout : std::uint8_t { None = 0, PerHead, FlatShards };

    struct SliceRef {
        const SafetensorsMmap* file = nullptr;
        StTensorMeta weight;
        std::optional<StTensorMeta> scales;
        std::optional<StTensorMeta> biases;
        int group_size = 64;
        int bits = 4;
        std::string mode = "affine";
        std::int64_t row_start = 0; // global row start for FlatShards; 0 for PerHead
        std::int64_t rows = 0;

        [[nodiscard]] bool quantized() const noexcept { return scales.has_value(); }
    };

    struct LayerTable {
        ngram_hash::LayerHashSpec spec;
        Layout layout = Layout::None;
        // PerHead: indexed by head [0..ngram_heads-1].
        // FlatShards: indexed by shard [0..num_shards-1], sorted by shard index with
        // cumulative `row_start`.
        std::vector<SliceRef> slices;
    };

    struct QuantOverride {
        int group_size = 64;
        int bits = 4;
        std::string mode = "affine";
    };

    void clear() noexcept {
        layers_.clear();
        files_.clear();
        mapped_bytes_ = 0;
    }

    [[nodiscard]] bool empty() const noexcept { return layers_.empty(); }
    [[nodiscard]] bool has_layer(int layer_idx) const noexcept {
        return layers_.find(layer_idx) != layers_.end();
    }
    [[nodiscard]] const LayerTable* layer(int layer_idx) const noexcept {
        const auto it = layers_.find(layer_idx);
        return it == layers_.end() ? nullptr : &it->second;
    }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }

    // Scans `model_dir/*.safetensors` headers and maps ONLY the shards carrying PLE
    // n-gram tables. Verifies any checkpoint hash constant tensors (`layer_multipliers`,
    // `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) against the rebuilt config tables.
    bool load_directory(const std::string& model_dir, const Qwen35MoeConfig& cfg,
                        std::string& error) {
        clear();
        error.clear();
        if (cfg.ple_layer_ids.empty()) {
            return true;
        }

        QuantOverride default_q;
        std::unordered_map<std::string, QuantOverride> q_overrides;
        load_quant_overrides(model_dir, default_q, q_overrides);

        for (std::size_t i = 0; i < cfg.ple_layer_ids.size(); ++i) {
            const int layer_idx = cfg.ple_layer_ids[i] - 1;
            LayerTable lt;
            lt.spec = ngram_hash::build_layer_hash_spec(cfg, layer_idx, static_cast<int>(i));
            layers_.emplace(layer_idx, std::move(lt));
        }

        struct ParsedKey {
            int layer_idx = -1;
            Layout layout = Layout::None;
            int index = -1;
            std::string suffix; // "weight" | "scales" | "biases"
            std::string base_key;
        };

        auto parse_key = [](std::string_view key, ParsedKey& out) -> bool {
            const std::size_t lpos = key.find(".layers.");
            if (lpos == std::string_view::npos) return false;
            std::size_t p = lpos + std::string_view(".layers.").size();
            int layer = 0;
            bool any_digit = false;
            while (p < key.size() && std::isdigit(static_cast<unsigned char>(key[p]))) {
                any_digit = true;
                layer = layer * 10 + (key[p] - '0');
                ++p;
            }
            if (!any_digit) return false;

            constexpr std::string_view kMarker = ".ngram_embedding.";
            const std::size_t npos = key.find(kMarker, p);
            if (npos == std::string_view::npos) return false;
            std::string_view rest = key.substr(npos + kMarker.size());

            Layout lay = Layout::PerHead;
            if (rest.rfind("shards.", 0) == 0) {
                lay = Layout::FlatShards;
                rest.remove_prefix(std::string_view("shards.").size());
            } else if (rest.rfind("shard_", 0) == 0) {
                lay = Layout::FlatShards;
                rest.remove_prefix(std::string_view("shard_").size());
            }

            const std::size_t dot = rest.find('.');
            if (dot == std::string_view::npos || dot == 0) return false;
            int idx = 0;
            for (std::size_t i = 0; i < dot; ++i) {
                if (!std::isdigit(static_cast<unsigned char>(rest[i]))) return false;
                idx = idx * 10 + (rest[i] - '0');
            }
            const std::string_view suf = rest.substr(dot + 1);
            if (suf != "weight" && suf != "scales" && suf != "biases") return false;

            out.layer_idx = layer;
            out.layout = lay;
            out.index = idx;
            out.suffix = std::string(suf);
            out.base_key = std::string(key.substr(0, key.size() - suf.size() - 1));
            return true;
        };

        namespace fs = std::filesystem;
        std::vector<fs::path> shard_paths;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
            if (!ec && entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());

        // Pending entries per (layer_idx -> (index -> SliceRef))
        struct PendingSlice {
            const SafetensorsMmap* file = nullptr;
            std::optional<StTensorMeta> weight;
            std::optional<StTensorMeta> scales;
            std::optional<StTensorMeta> biases;
            std::string base_key;
        };
        std::unordered_map<int, std::map<int, PendingSlice>> pending;

        for (const fs::path& sp : shard_paths) {
            auto mm = std::make_unique<SafetensorsMmap>();
            std::string open_err;
            if (!mm->open(sp.string(), /*random_access=*/true, open_err)) {
                error = open_err;
                clear();
                return false;
            }
            bool used = false;
            for (const auto& [k, meta] : mm->tensors()) {
                // Verify checkpoint hash constants if present in the shard.
                if (k.ends_with("ple_embedding.layer_multipliers") ||
                    k.ends_with("ple_embedding.ngram_heads_vocab_sizes") ||
                    k.ends_with("ple_embedding.ngram_heads_offsets")) {
                    if (!verify_hash_constant(*mm, k, meta, error)) {
                        clear();
                        return false;
                    }
                    continue;
                }
                if (!is_ngram_table_key(k)) {
                    continue;
                }
                ParsedKey pk;
                if (!parse_key(k, pk)) {
                    continue;
                }
                auto lit = layers_.find(pk.layer_idx);
                if (lit == layers_.end()) {
                    continue;
                }
                if (lit->second.layout == Layout::None) {
                    lit->second.layout = pk.layout;
                } else if (lit->second.layout != pk.layout) {
                    error = "ngram_store: mixed per-head and flat-shard layouts on layer " +
                            std::to_string(pk.layer_idx);
                    clear();
                    return false;
                }
                PendingSlice& ps = pending[pk.layer_idx][pk.index];
                if (ps.file == nullptr) {
                    ps.file = mm.get();
                    ps.base_key = pk.base_key;
                } else if (ps.file != mm.get()) {
                    error = "ngram_store: weight/scales/biases split across shards for " +
                            pk.base_key;
                    clear();
                    return false;
                }
                if (pk.suffix == "weight") {
                    ps.weight = meta;
                } else if (pk.suffix == "scales") {
                    ps.scales = meta;
                } else if (pk.suffix == "biases") {
                    ps.biases = meta;
                }
                mapped_bytes_ += static_cast<std::size_t>(meta.nbytes());
                used = true;
            }
            if (used) {
                files_.push_back(std::move(mm));
            }
        }

        // Finalize and validate every configured PLE layer.
        for (auto& [layer_idx, lt] : layers_) {
            auto pit = pending.find(layer_idx);
            if (pit == pending.end() || pit->second.empty() || lt.layout == Layout::None) {
                error = "ngram_store: missing PLE n-gram tensors for layer " +
                        std::to_string(layer_idx);
                clear();
                return false;
            }
            const auto& map_slices = pit->second;
            const int expected_count =
                (lt.layout == Layout::PerHead) ? lt.spec.ngram_heads
                                               : static_cast<int>(map_slices.size());
            if (static_cast<int>(map_slices.size()) != expected_count) {
                error = "ngram_store: expected " + std::to_string(expected_count) +
                        " n-gram slices on layer " + std::to_string(layer_idx) + ", got " +
                        std::to_string(map_slices.size());
                clear();
                return false;
            }
            lt.slices.reserve(static_cast<std::size_t>(expected_count));
            std::int64_t running_rows = 0;
            for (int idx = 0; idx < expected_count; ++idx) {
                auto sit = map_slices.find(idx);
                if (sit == map_slices.end() || !sit->second.weight.has_value()) {
                    error = "ngram_store: non-contiguous n-gram slice index " +
                            std::to_string(idx) + " on layer " + std::to_string(layer_idx);
                    clear();
                    return false;
                }
                const PendingSlice& ps = sit->second;
                const StTensorMeta& wm = *ps.weight;
                if (wm.shape.size() != 2 || wm.shape[0] <= 0 || wm.shape[1] <= 0) {
                    error = "ngram_store: n-gram weight must be 2D non-empty: " + ps.base_key;
                    clear();
                    return false;
                }
                SliceRef sr;
                sr.file = ps.file;
                sr.weight = wm;
                sr.scales = ps.scales;
                sr.biases = ps.biases;
                sr.rows = wm.shape[0];
                sr.row_start = (lt.layout == Layout::FlatShards) ? running_rows : 0;

                if (sr.quantized()) {
                    if (wm.dtype != StDtype::U32 || sr.scales->shape.size() != 2 ||
                        sr.scales->shape[0] != sr.rows || sr.scales->shape[1] <= 0) {
                        error = "ngram_store: invalid quantized n-gram shape for " + ps.base_key;
                        clear();
                        return false;
                    }
                    if (sr.biases && (sr.biases->shape != sr.scales->shape)) {
                        error = "ngram_store: biases shape mismatch for " + ps.base_key;
                        clear();
                        return false;
                    }
                    QuantOverride q = resolve_quant(ps.base_key, wm, *sr.scales, lt.spec.head_dim,
                                                    default_q, q_overrides);
                    sr.group_size = q.group_size;
                    sr.bits = q.bits;
                    sr.mode = std::move(q.mode);
                } else {
                    if ((wm.dtype != StDtype::BF16 && wm.dtype != StDtype::F16 &&
                         wm.dtype != StDtype::F32) ||
                        wm.shape[1] != lt.spec.head_dim) {
                        error = "ngram_store: unquantized n-gram dtype/width mismatch for " +
                                ps.base_key;
                        clear();
                        return false;
                    }
                }

                if (lt.layout == Layout::PerHead && sr.rows < lt.spec.vocab_sizes[static_cast<std::size_t>(idx)]) {
                    error = "ngram_store: head " + std::to_string(idx) + " has " +
                            std::to_string(sr.rows) + " rows, need " +
                            std::to_string(lt.spec.vocab_sizes[static_cast<std::size_t>(idx)]);
                    clear();
                    return false;
                }
                running_rows += sr.rows;
                lt.slices.push_back(std::move(sr));
            }
            if (lt.layout == Layout::FlatShards && running_rows < lt.spec.total_rows) {
                error = "ngram_store: flat shards cover " + std::to_string(running_rows) +
                        " rows, need " + std::to_string(lt.spec.total_rows);
                clear();
                return false;
            }
        }
        return true;
    }

    // Locates the exact slice & within-slice row for `(layer_idx, head, local_row)`.
    bool locate_row(const LayerTable& lt, int head, std::int64_t local_row,
                    const SliceRef*& out_slice, std::int64_t& out_row) const noexcept {
        if (head < 0 || head >= lt.spec.ngram_heads || local_row < 0 ||
            local_row >= lt.spec.vocab_sizes[static_cast<std::size_t>(head)]) {
            return false;
        }
        if (lt.layout == Layout::PerHead) {
            const SliceRef& sr = lt.slices[static_cast<std::size_t>(head)];
            if (local_row >= sr.rows) return false;
            out_slice = &sr;
            out_row = local_row;
            return true;
        }
        const std::int64_t global_row =
            lt.spec.offsets[static_cast<std::size_t>(head)] + local_row;
        // Binary search on `row_start` (sorted strictly increasing).
        auto it = std::upper_bound(
            lt.slices.begin(), lt.slices.end(), global_row,
            [](std::int64_t val, const SliceRef& s) { return val < s.row_start; });
        if (it == lt.slices.begin()) return false;
        --it;
        const std::int64_t rel = global_row - it->row_start;
        if (rel < 0 || rel >= it->rows) return false;
        out_slice = &(*it);
        out_row = rel;
        return true;
    }

    // Pure-CPU raw row gather for a single `(layer_idx, head, local_row)` (also used in
    // CPU gate tests without MLX). Copies the raw weight row bytes into `weight_out` and,
    // if quantized, copies scales/biases row bytes into `scales_out` / `biases_out`.
    bool read_row_raw(int layer_idx, int head, std::int64_t local_row,
                      std::vector<std::uint8_t>& weight_out,
                      std::vector<std::uint8_t>& scales_out,
                      std::vector<std::uint8_t>& biases_out,
                      const SliceRef** slice_out = nullptr) const {
        const LayerTable* lt = layer(layer_idx);
        if (lt == nullptr) return false;
        const SliceRef* sr = nullptr;
        std::int64_t r = 0;
        if (!locate_row(*lt, head, local_row, sr, r)) return false;
        if (slice_out != nullptr) *slice_out = sr;

        const std::size_t w_row_bytes =
            static_cast<std::size_t>(sr->weight.shape[1]) * st_dtype_bytes(sr->weight.dtype);
        const std::uint8_t* w_base = sr->file->tensor_bytes(sr->weight);
        if (w_base == nullptr) return false;
        weight_out.resize(w_row_bytes);
        std::memcpy(weight_out.data(),
                    w_base + static_cast<std::size_t>(r) * w_row_bytes, w_row_bytes);

        scales_out.clear();
        biases_out.clear();
        if (sr->scales) {
            const std::size_t s_row_bytes =
                static_cast<std::size_t>(sr->scales->shape[1]) *
                st_dtype_bytes(sr->scales->dtype);
            const std::uint8_t* s_base = sr->file->tensor_bytes(*sr->scales);
            if (s_base == nullptr) return false;
            scales_out.resize(s_row_bytes);
            std::memcpy(scales_out.data(),
                        s_base + static_cast<std::size_t>(r) * s_row_bytes, s_row_bytes);
        }
        if (sr->biases) {
            const std::size_t b_row_bytes =
                static_cast<std::size_t>(sr->biases->shape[1]) *
                st_dtype_bytes(sr->biases->dtype);
            const std::uint8_t* b_base = sr->file->tensor_bytes(*sr->biases);
            if (b_base == nullptr) return false;
            biases_out.resize(b_row_bytes);
            std::memcpy(biases_out.data(),
                        b_base + static_cast<std::size_t>(r) * b_row_bytes, b_row_bytes);
        }
        return true;
    }

#if LMP_HAVE_MLX
    // Computes n-gram row indices on CPU, gathers only the selected `seq_len * H` rows
    // directly from the `mmap`ped safetensors pages, dequantizes on MLX if packed, and
    // returns `[1, seq_len, ple_embed_dim]` in `target_dtype`.
    [[nodiscard]] mlx::core::array lookup_mlx(int layer_idx,
                                              const std::int32_t* ids,
                                              std::size_t seq_len,
                                              std::vector<std::int32_t>& prev_tokens,
                                              mlx::core::Dtype target_dtype) const {
        namespace mx = mlx::core;
        const LayerTable* lt = layer(layer_idx);
        if (lt == nullptr) {
            throw std::runtime_error("NgramStore: no PLE table loaded for layer " +
                                     std::to_string(layer_idx));
        }
        std::vector<std::int64_t> rows;
        ngram_hash::compute_rows(lt->spec, ids, seq_len, prev_tokens, rows);

        const int H = lt->spec.ngram_heads;
        const int head_dim = lt->spec.head_dim;
        const int S = static_cast<int>(seq_len);

        auto st_to_mx = [](StDtype d) -> mx::Dtype {
            switch (d) {
                case StDtype::U32: return mx::uint32;
                case StDtype::U8:  return mx::uint8;
                case StDtype::BF16: return mx::bfloat16;
                case StDtype::F16:  return mx::float16;
                case StDtype::F32:  return mx::float32;
                default:
                    throw std::runtime_error("NgramStore: unsupported MLX tensor dtype");
            }
        };

        // Gather each head (all S tokens) so heterogeneous per-shard quant specs stay exact.
        std::vector<mx::array> head_embeds;
        head_embeds.reserve(static_cast<std::size_t>(H));
        for (int h = 0; h < H; ++h) {
            // Check whether all S rows for this head share one quant spec (always true in
            // PerHead and almost always true in FlatShards; falls back per-row if mixed).
            std::vector<const SliceRef*> refs(seq_len);
            std::vector<std::int64_t> rel_rows(seq_len);
            bool uniform = true;
            for (std::size_t t = 0; t < seq_len; ++t) {
                const std::int64_t lr = rows[t * static_cast<std::size_t>(H) +
                                             static_cast<std::size_t>(h)];
                if (!locate_row(*lt, h, lr, refs[t], rel_rows[t])) {
                    throw std::runtime_error("NgramStore: out-of-range row lookup");
                }
                if (t > 0 && (refs[t]->quantized() != refs[0]->quantized() ||
                              refs[t]->weight.dtype != refs[0]->weight.dtype ||
                              refs[t]->weight.shape[1] != refs[0]->weight.shape[1] ||
                              refs[t]->group_size != refs[0]->group_size ||
                              refs[t]->bits != refs[0]->bits ||
                              refs[t]->mode != refs[0]->mode ||
                              refs[t]->biases.has_value() != refs[0]->biases.has_value())) {
                    uniform = false;
                }
            }

            auto gather_batch = [&](std::size_t t0, std::size_t count) -> mx::array {
                const SliceRef* s0 = refs[t0];
                const int w_cols = static_cast<int>(s0->weight.shape[1]);
                const std::size_t w_row_b =
                    static_cast<std::size_t>(w_cols) * st_dtype_bytes(s0->weight.dtype);
                std::vector<std::uint8_t> w_buf(count * w_row_b);
                for (std::size_t i = 0; i < count; ++i) {
                    const SliceRef* sr = refs[t0 + i];
                    const std::uint8_t* src = sr->file->tensor_bytes(sr->weight);
                    std::memcpy(w_buf.data() + i * w_row_b,
                                src + static_cast<std::size_t>(rel_rows[t0 + i]) * w_row_b,
                                w_row_b);
                }
                const mx::Shape w_shape{static_cast<int>(count), w_cols};
                mx::array w_arr = make_array_from_bytes(w_buf, w_shape, st_to_mx(s0->weight.dtype));
                if (!s0->quantized()) {
                    return w_arr.dtype() == target_dtype ? w_arr : mx::astype(w_arr, target_dtype);
                }
                const int sc_cols = static_cast<int>(s0->scales->shape[1]);
                const std::size_t sc_row_b =
                    static_cast<std::size_t>(sc_cols) * st_dtype_bytes(s0->scales->dtype);
                std::vector<std::uint8_t> sc_buf(count * sc_row_b);
                for (std::size_t i = 0; i < count; ++i) {
                    const SliceRef* sr = refs[t0 + i];
                    const std::uint8_t* src = sr->file->tensor_bytes(*sr->scales);
                    std::memcpy(sc_buf.data() + i * sc_row_b,
                                src + static_cast<std::size_t>(rel_rows[t0 + i]) * sc_row_b,
                                sc_row_b);
                }
                const mx::Shape sc_shape{static_cast<int>(count), sc_cols};
                mx::array sc_arr =
                    make_array_from_bytes(sc_buf, sc_shape, st_to_mx(s0->scales->dtype));

                std::optional<mx::array> bi_arr;
                if (s0->biases) {
                    const std::size_t bi_row_b =
                        static_cast<std::size_t>(sc_cols) * st_dtype_bytes(s0->biases->dtype);
                    std::vector<std::uint8_t> bi_buf(count * bi_row_b);
                    for (std::size_t i = 0; i < count; ++i) {
                        const SliceRef* sr = refs[t0 + i];
                        const std::uint8_t* src = sr->file->tensor_bytes(*sr->biases);
                        std::memcpy(bi_buf.data() + i * bi_row_b,
                                    src + static_cast<std::size_t>(rel_rows[t0 + i]) * bi_row_b,
                                    bi_row_b);
                    }
                    bi_arr = make_array_from_bytes(bi_buf, sc_shape, st_to_mx(s0->biases->dtype));
                }
                mx::array deq = mx::dequantize(w_arr, sc_arr, bi_arr, s0->group_size, s0->bits,
                                               s0->mode);
                return deq.dtype() == target_dtype ? deq : mx::astype(deq, target_dtype);
            };

            if (uniform) {
                head_embeds.push_back(gather_batch(0, seq_len));
            } else {
                std::vector<mx::array> pieces;
                pieces.reserve(seq_len);
                for (std::size_t t = 0; t < seq_len; ++t) {
                    pieces.push_back(gather_batch(t, 1));
                }
                head_embeds.push_back(mx::concatenate(pieces, 0));
            }
        }
        mx::array joined = mx::concatenate(head_embeds, -1); // [S, H * head_dim]
        return mx::reshape(joined, {1, S, H * head_dim});
    }
#endif

private:
#if LMP_HAVE_MLX
    static mlx::core::array make_array_from_bytes(const std::vector<std::uint8_t>& buf,
                                                  const mlx::core::Shape& shape,
                                                  mlx::core::Dtype dtype) {
        namespace mx = mlx::core;
        if (dtype == mx::uint32) {
            return mx::array(reinterpret_cast<const std::uint32_t*>(buf.data()), shape, mx::uint32);
        }
        if (dtype == mx::uint8) {
            return mx::array(buf.data(), shape, mx::uint8);
        }
        if (dtype == mx::float32) {
            return mx::array(reinterpret_cast<const float*>(buf.data()), shape, mx::float32);
        }
        if (dtype == mx::bfloat16) {
            return mx::view(
                mx::array(reinterpret_cast<const std::uint16_t*>(buf.data()), shape, mx::uint16),
                mx::bfloat16);
        }
        if (dtype == mx::float16) {
            return mx::view(
                mx::array(reinterpret_cast<const std::uint16_t*>(buf.data()), shape, mx::uint16),
                mx::float16);
        }
        throw std::runtime_error("NgramStore: unsupported raw array dtype");
    }
#endif

    bool verify_hash_constant(const SafetensorsMmap& mm,
                              const std::string& key,
                              const StTensorMeta& meta,
                              std::string& error) const {
        const std::size_t lpos = key.find(".layers.");
        if (lpos == std::string::npos) return true;
        std::size_t p = lpos + std::string_view(".layers.").size();
        int layer_idx = 0;
        bool any = false;
        while (p < key.size() && std::isdigit(static_cast<unsigned char>(key[p]))) {
            any = true;
            layer_idx = layer_idx * 10 + (key[p] - '0');
            ++p;
        }
        if (!any) return true;
        const auto lit = layers_.find(layer_idx);
        if (lit == layers_.end()) return true;

        const std::vector<std::int64_t>* expected = nullptr;
        if (key.ends_with("ple_embedding.layer_multipliers")) {
            expected = &lit->second.spec.multipliers;
        } else if (key.ends_with("ple_embedding.ngram_heads_vocab_sizes")) {
            expected = &lit->second.spec.vocab_sizes;
        } else if (key.ends_with("ple_embedding.ngram_heads_offsets")) {
            expected = &lit->second.spec.offsets;
        } else {
            return true;
        }
        const std::uint8_t* raw = mm.tensor_bytes(meta);
        if (raw == nullptr || meta.shape.size() != 1 ||
            static_cast<std::size_t>(meta.shape[0]) != expected->size()) {
            error = "ngram_store: hash constant shape mismatch for " + key;
            return false;
        }
        for (std::size_t i = 0; i < expected->size(); ++i) {
            std::int64_t got = 0;
            if (meta.dtype == StDtype::I64) {
                std::memcpy(&got, raw + i * 8, 8);
            } else if (meta.dtype == StDtype::I32) {
                std::int32_t v32 = 0;
                std::memcpy(&v32, raw + i * 4, 4);
                got = static_cast<std::int64_t>(v32);
            } else {
                error = "ngram_store: unexpected dtype for hash constant " + key;
                return false;
            }
            if (got != (*expected)[i]) {
                error = "ngram_store: hash constant value mismatch for " + key + " at index " +
                        std::to_string(i);
                return false;
            }
        }
        return true;
    }

    static void load_quant_overrides(const std::string& model_dir,
                                     QuantOverride& default_q,
                                     std::unordered_map<std::string, QuantOverride>& overrides) {
        const lmp::platform::FileContents fc =
            lmp::platform::read_file_whole(model_dir + "/config.json", kMaxModelConfigBytes);
        if (!fc.ok()) return;
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        if (parser.parse(fc.bytes).get(root)) return;
        simdjson::dom::element quant;
        if (root["quantization"].get(quant)) {
            if (root["quantization_config"].get(quant)) return;
        }
        std::int64_t db = default_q.bits;
        std::int64_t dg = default_q.group_size;
        (void)quant["bits"].get_int64().get(db);
        (void)quant["group_size"].get_int64().get(dg);
        if (db > 0 && db <= 32) default_q.bits = static_cast<int>(db);
        if (dg > 0) default_q.group_size = static_cast<int>(dg);
        std::string_view dm;
        if (!quant["mode"].get_string().get(dm)) default_q.mode = std::string(dm);

        simdjson::dom::object qobj;
        if (quant.get_object().get(qobj)) return;
        for (simdjson::dom::key_value_pair field : qobj) {
            if (field.key == "bits" || field.key == "group_size" || field.key == "mode") {
                continue;
            }
            simdjson::dom::object sobj;
            if (field.value.get_object().get(sobj)) continue;
            QuantOverride q = default_q;
            std::int64_t b = q.bits;
            std::int64_t g = q.group_size;
            (void)sobj["bits"].get_int64().get(b);
            (void)sobj["group_size"].get_int64().get(g);
            if (b > 0 && b <= 32) q.bits = static_cast<int>(b);
            if (g > 0) q.group_size = static_cast<int>(g);
            std::string_view m;
            if (!sobj["mode"].get_string().get(m)) q.mode = std::string(m);
            overrides.emplace(std::string(field.key), std::move(q));
        }
    }

    static QuantOverride resolve_quant(
        const std::string& base_key,
        const StTensorMeta& weight,
        const StTensorMeta& scales,
        int head_dim,
        const QuantOverride& default_q,
        const std::unordered_map<std::string, QuantOverride>& overrides) {
        const auto it = overrides.find(base_key);
        if (it != overrides.end()) {
            return it->second;
        }
        QuantOverride q = default_q;
        // Infer exact group_size and bits directly from known `head_dim` and tensor shapes.
        const std::int64_t packed_cols = weight.shape[1];
        const std::int64_t scale_cols = scales.shape[1];
        if (head_dim > 0 && scale_cols > 0 && (head_dim % scale_cols) == 0) {
            q.group_size = static_cast<int>(head_dim / scale_cols);
        }
        if (head_dim > 0 && packed_cols > 0) {
            const std::int64_t bits = (packed_cols * 32LL) / head_dim;
            if (bits >= 1 && bits <= 32) {
                q.bits = static_cast<int>(bits);
            }
        }
        return q;
    }

    std::vector<std::unique_ptr<SafetensorsMmap>> files_;
    std::unordered_map<int, LayerTable> layers_;
    std::size_t mapped_bytes_ = 0;
};

} // namespace lmp::model::mlxl

#endif // LLM_MLX_NGRAM_STORE_HPP
