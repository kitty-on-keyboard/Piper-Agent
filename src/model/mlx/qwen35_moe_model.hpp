// Adapted from v1 src/llm/models/qwen35_moe_model.hpp -- debugged numerics for the
// exact checkpoint this machine runs (Qwen3.6-35B-A3B-MLX-4bit). The forward pass is
// model math, which passes S2.2's asset test; only the seam around it was rebuilt.
#ifndef LLM_MODELS_QWEN35_MOE_MODEL_HPP
#define LLM_MODELS_QWEN35_MOE_MODEL_HPP

#if LMP_HAVE_MLX

#include "qwen35_moe_config.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "activations.hpp"
#include "gated_delta.hpp"
#include "kv_cache.hpp"
#include "ngram_store.hpp"
#include "qsa_attention.hpp"
#include "quant_attention.hpp"
#include "moe_trace.hpp"
#include "switch_glu.hpp"
#include "vision_tower.hpp"
#include "weight_store.hpp"

#include "mlx/fast.h"
#include "mlx/memory.h"
#include "mlx/ops.h"

namespace lmp::model::mlxl {

namespace mx = mlx::core;
using lmp::model::mlxl::KVCache;
using lmp::model::mlxl::SsmCache;
using lmp::model::mlxl::WeightStore;

class Qwen35MoeModel {
public:
    // `with_vision` keeps the checkpoint's vision tower resident and initialises it.
    // Off by default: most runs never send an image, and the tower is 0.92 GB.
    bool load(const std::string& model_dir, bool with_vision = false) {
        prefix_ = "language_model.model.";
        lm_head_key_ = "language_model.lm_head";
        load_error_.clear();
        keep_vision_ = with_vision;
        vision_loaded_ = false;
        mtp_loaded_ = false;
        mtp_inline_ = false;
        mtp_block_size_ = 0;
        ngram_store_.clear();

        if (!load_qwen35_moe_config(model_dir, cfg_)) {
            return false;
        }
        // Refuse an unrecognised architecture BEFORE reading ~16-20 GB of weights.
        arch_ = cfg_.arch();
        ffn_ = cfg_.ffn_kind();
        if (arch_ == BackboneArch::Unknown || ffn_ == FfnKind::Unknown) {
            load_error_ = "unsupported architecture: model_type=\"" + cfg_.model_type +
                          "\" (this build knows qwen3_5 / qwen3_5_text dense, "
                          "qwen3_5_moe / qwen3_5_moe_text, and qwen4_moe / qwen4_moe_text)";
            return false;
        }

        if (arch_ == BackboneArch::Qwen4) {
            // Map PLE n-gram tables read-only via POSIX mmap (never wired into Metal RAM)
            // before loading backbone weights, then tell WeightStore to skip them.
            if (!ngram_store_.load_directory(model_dir, cfg_, load_error_)) {
                return false;
            }
            if (!weights_.load_directory(model_dir, is_ngram_table_key)) {
                return false;
            }
        } else {
            if (!weights_.load_directory(model_dir)) {
                return false;
            }
        }

        sanitize_weights();
        if (ffn_ == FfnKind::Moe && fuse_gate_up_enabled()) {
            fuse_expert_gate_up();
        }
        if (ffn_ == FfnKind::Dense && fuse_gate_up_enabled()) {
            fuse_dense_shared_x();
        }
        if (arch_ == BackboneArch::Qwen4) {
            init_inline_mtp();
        }
        reset_cache();
        cfg_.vocab_size = cfg_.vocab_size > 0 ? cfg_.vocab_size : 248320;
        if (keep_vision_) {
            if (!load_qwen35_vision_config(model_dir, vision_cfg_)) {
                load_error_ = "vision requested, but this checkpoint declares no "
                              "vision_config (it is a text-only export)";
                return false;
            }
            // The merger projects onto the LLM's residual stream. A disagreement here
            // means the two halves of the checkpoint were exported from different
            // models, and the splice would put a wrongly-sized row into the stream.
            if (vision_cfg_.out_hidden_size != cfg_.hidden_size) {
                load_error_ = "vision: merger emits " +
                              std::to_string(vision_cfg_.out_hidden_size) +
                              " but the text model's hidden size is " +
                              std::to_string(cfg_.hidden_size);
                return false;
            }
            if (!vision_.init(vision_cfg_, weights_, load_error_)) {
                return false;
            }
            vision_loaded_ = true;
        }
        return true;
    }

    [[nodiscard]] bool is_qwen4() const noexcept { return arch_ == BackboneArch::Qwen4; }
    [[nodiscard]] bool has_inline_mtp() const noexcept { return mtp_inline_; }
    [[nodiscard]] const NgramStore& ngram_store() const noexcept { return ngram_store_; }
    [[nodiscard]] const WeightStore& weight_store() const noexcept { return weights_; }

    [[nodiscard]] bool vision_loaded() const noexcept { return vision_loaded_; }
    [[nodiscard]] const Qwen35VisionTower& vision() const noexcept { return vision_; }
    [[nodiscard]] const Qwen35VisionConfig& vision_config() const noexcept {
        return vision_cfg_;
    }

    struct PleCache {
        std::optional<mx::array> conv_state;
        std::vector<std::int32_t> prev_tokens;

        struct Snapshot {
            std::optional<mx::array> conv_state;
            std::vector<std::int32_t> prev_tokens;
        };

        void restore(const Snapshot& s) {
            conv_state = s.conv_state;
            prev_tokens = s.prev_tokens;
        }

        void collect_live(std::vector<mx::array>& out) const {
            if (conv_state) {
                out.push_back(*conv_state);
            }
        }
    };

    void reset_cache() {
        kv_caches_.assign(static_cast<std::size_t>(cfg_.num_hidden_layers), KVCache{});
        qkv_caches_.assign(static_cast<std::size_t>(cfg_.num_hidden_layers), QuantizedKVCache{});
        idx_caches_.assign(static_cast<std::size_t>(cfg_.num_hidden_layers), QsaIndexerCache{});
        ssm_caches_.assign(static_cast<std::size_t>(cfg_.num_hidden_layers), SsmCache{});
        ple_caches_.assign(static_cast<std::size_t>(cfg_.num_hidden_layers), PleCache{});
        // The MTP head keeps its own KV. Leaving it across a target reset (or a
        // Restore that rewound the target) pairs a fresh target hidden with a
        // draft cache from a position the target never kept -- silent wrong drafts
        // at best, and on a large Restore+prefill the first mtp_step has hung the
        // Metal queue hard enough that the harness had to SIGKILL the sidecar.
        mtp_reset();
        last_hidden_.reset();
    }

    [[nodiscard]] int cache_seq_len() const noexcept {
        // kv_caches_.front() is layer 0, which is a linear (gated-delta/SSM) layer
        // under the full_attention_interval hybrid schedule -- forward_linear_layer
        // never touches kv_caches_[layer], only ssm_caches_[layer].
        // Reading front() here always reported 0 regardless of how many tokens
        // were actually prefilled, which made the caller's "empty cache but
        // baked_turns != 0" invariant check fire every iteration once baked_turns
        // was nonzero and force-reset session state on top of a KV cache that was
        // never actually cleared -- silently re-prefilling the whole conversation
        // on every turn (see inference_engine.cpp's cache_seq_len()==0 guard).
        // Read the offset from the first real full-attention layer instead.
        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            if (!cfg_.is_linear_layer(layer) &&
                static_cast<std::size_t>(layer) < kv_caches_.size()) {
                return kv_caches_[static_cast<std::size_t>(layer)].offset;
            }
        }
        return 0;
    }

    // Returns the graph, unevaluated. The caller decides what to force and when, which
    // matters twice: it lets the decode loop fold the host-ready float32 conversion into
    // the same evaluation instead of paying a second GPU round-trip for it, and it lets
    // prefill chunks whose logits nobody reads skip the lm_head projection entirely.
    // It also lets `lmp_diag step` time graph construction apart from execution.
    mx::array forward_logits(const mx::array& input_ids) {
        const int seq_len = static_cast<int>(input_ids.shape()[1]);
        mx::array h = forward_hidden(input_ids, seq_len);
        // Contract: only the final position's
        // logits are ever consumed downstream. No-op when seq_len == 1 (decode).
        const int hidden = static_cast<int>(h.shape()[2]);
        mx::array h_last = mx::slice(h, {0, seq_len - 1, 0}, {1, seq_len, hidden});
        return logits_from_hidden(h_last);
    }

    // The opt-in path out of that contract: verifying a k-token speculative draft needs the
    // model's distribution at EVERY drafted position, not just the last one. Returns
    // [1, seq_len, vocab] -- one row per input position -- unevaluated, on the same terms as
    // forward_logits.
    //
    // A second entry point rather than a flag on the first, deliberately. The decode path is
    // tuned and its graph is load-bearing: folding the float32
    // cast into this graph measured WORSE (84.8 -> 83.9 tok/s) despite removing a GPU
    // round-trip, because it extended the step's critical path. So forward_logits still
    // builds the graph it built before this function existed. What the two share is the
    // layer stack, which they need verbatim and identically; the only divergence is the
    // final-position slice that one does and the other skips.
    //
    // Not free at the vocabulary this model has: the lm_head projection runs on seq_len rows
    // instead of one, and each row is 248,320 wide. That is the right trade only when the
    // extra rows are actually verified against -- never call this from the single-token
    // decode path, where it would pay for a slice it then throws away.
    mx::array forward_logits_all(const mx::array& input_ids) {
        const int seq_len = static_cast<int>(input_ids.shape()[1]);
        return logits_from_hidden(forward_hidden(input_ids, seq_len));
    }

    // A restore point for speculative decoding: everything needed to put the caches back the
    // way they were before a block of drafted tokens was forwarded.
    //
    // Qwen 3.6 is a HYBRID and the two kinds of layer roll back differently.
    // Full-attention layers keep a per-token history, so any earlier position is reachable
    // by moving an index. Linear (gated-delta) layers keep a recurrence with no per-token
    // history, so only positions that were snapshotted in advance are reachable at all.
    // That asymmetry is why this is checkpoint/restore rather than the `rollback_to(int n)`
    // the plan sketched: a rollback to an arbitrary n is not implementable for 30 of this
    // model's 40 layers, and an API promising it would be a lie whose only symptom is drift
    // in the output.
    struct CacheCheckpoint {
        int seq_len{0};
        // Indexed by layer, including the full-attention layers, whose SsmCache is empty.
        // Keeping the vector layer-aligned rather than packing the linear layers means
        // restore() cannot silently mis-pair a snapshot with a layer if the hybrid schedule
        // ever changes.
        std::vector<SsmCache::Snapshot> ssm;
        std::vector<PleCache::Snapshot> ple;
    };

    [[nodiscard]] CacheCheckpoint checkpoint() const {
        CacheCheckpoint cp;
        cp.seq_len = cache_seq_len();
        cp.ssm.reserve(ssm_caches_.size());
        cp.ple.reserve(ple_caches_.size());
        // ONE eval of every live SSM + PLE buffer, not one eval per layer.
        std::vector<mx::array> live;
        live.reserve(ssm_caches_.size() * 2 + ple_caches_.size());
        for (const auto& c : ssm_caches_) {
            if (c.conv_state) {
                live.push_back(*c.conv_state);
            }
            if (c.delta_state) {
                live.push_back(*c.delta_state);
            }
        }
        for (const auto& c : ple_caches_) {
            c.collect_live(live);
        }
        if (!live.empty()) {
            mx::eval(live);
        }
        for (const auto& c : ssm_caches_) {
            cp.ssm.push_back({c.conv_state, c.delta_state, c.offset});
        }
        for (const auto& c : ple_caches_) {
            cp.ple.push_back({c.conv_state, c.prev_tokens});
        }
        return cp;
    }

    void restore(const CacheCheckpoint& cp) {
        // truncate_to clamps upward-to-current, so the linear layers' unused KVCaches --
        // which sit at offset 0 forever -- are left alone rather than being grown to
        // cp.seq_len tokens of scratch.
        for (auto& c : kv_caches_) {
            c.truncate_to(cp.seq_len);
        }
        // Both halves roll back, and by the same integer assignment. A quantized cache
        // left at the old length would keep answering with rows the bf16 offset says were
        // discarded -- stale context that reads as fluent, which is the failure kv_cache.hpp
        // exists to prevent.
        for (auto& c : qkv_caches_) {
            c.truncate_to(cp.seq_len);
        }
        for (auto& c : idx_caches_) {
            c.truncate_to(cp.seq_len);
        }
        const std::size_t n = std::min(ssm_caches_.size(), cp.ssm.size());
        for (std::size_t i = 0; i < n; ++i) {
            ssm_caches_[i].restore(cp.ssm[i]);
        }
        const std::size_t np = std::min(ple_caches_.size(), cp.ple.size());
        for (std::size_t i = 0; i < np; ++i) {
            ple_caches_[i].restore(cp.ple[i]);
        }
    }

    void eval_caches() {
        std::vector<mx::array> live;
        live.reserve((kv_caches_.size() + qkv_caches_.size() * 3 + idx_caches_.size() +
                      ssm_caches_.size() + ple_caches_.size()) *
                     2);
        for (const auto& c : kv_caches_) {
            c.collect_live(live);
        }
        for (const auto& c : qkv_caches_) {
            c.collect_live(live);
        }
        for (const auto& c : idx_caches_) {
            c.collect_live(live);
        }
        for (const auto& c : ssm_caches_) {
            c.collect_live(live);
        }
        for (const auto& c : ple_caches_) {
            c.collect_live(live);
        }
        if (!live.empty()) {
            mx::eval(live);
        }
    }

    [[nodiscard]] const Qwen35MoeConfig& qwen_config() const noexcept { return cfg_; }

    // Ablation, for attribution only. Timing a block in isolation does not measure what
    // it costs inside a real step: `layers 1` charges the MoE 0.673 ms/layer, and the
    // same chained microbenchmark applied to mlx-lm's own block charges 0.304 -- yet
    // mlx-lm's entire 40-layer step is 9.66 ms, so both numbers are dominated by the
    // measurement, not the work. Deleting a block from a full generation run and reading
    // the end-to-end rate has no such artifact. Set LMP_ABLATE=routed|mlp|delta.
    // Output is garbage when this is on; only tok/s means anything.
    enum class Ablate : std::uint8_t { none, routed, mlp, delta, deltakernel };
    static Ablate ablation() {
        // Read once. A getenv per layer would itself be a per-step cost.
        static const Ablate mode = [] {
            const char* v = std::getenv("LMP_ABLATE");
            if (v == nullptr) return Ablate::none;
            const std::string s(v);
            if (s == "routed") return Ablate::routed;
            if (s == "mlp") return Ablate::mlp;
            if (s == "delta") return Ablate::delta;
            if (s == "deltakernel") return Ablate::deltakernel;
            return Ablate::none;
        }();
        return mode;
    }

    // The three blocks a forward pass is made of, public so tests/model/diag_main.cpp
    // can time them individually against the real weights. Attribution has to run the
    // SAME code the model runs; a copy of these bodies in the driver would drift, and
    // the profile would then describe a forward pass nobody executes (S19.3).
    mx::array forward_moe(int layer, const mx::array& x) const {
        if (ablation() == Ablate::mlp) {
            return mx::zeros_like(x);
        }
        return forward_moe_at(prefix_ + "layers." + std::to_string(layer) + ".mlp.", x, layer);
    }

    mx::array forward_moe_at(const std::string& p, const mx::array& x, int trace_layer) const {
        const mx::array gate_logits = weights_.linear(x, p + "gate");
        auto [inds, scores] =
            lmp::model::mlxl::moe_topk(gate_logits, cfg_.num_experts_per_tok, cfg_.norm_topk_prob);
        // Diagnostic capture (S19.3). Off unless LMP_MOE_TRACE is set; see moe_trace.hpp
        // for why it is a runtime branch rather than a compile-time one, and why a traced
        // run's throughput figures must be discarded.
        if (trace_layer >= 0 && MoeTrace::instance().enabled() && x.shape()[1] == 1) {
            mx::array ids = mx::astype(mx::reshape(inds, {-1}), mx::int32);
            mx::eval(ids);
            MoeTrace::instance().record(trace_layer, ids.data<int>(),
                                        static_cast<std::size_t>(ids.size()));
        }
        mx::array y = mx::zeros_like(x);
        if (ablation() != Ablate::routed) {
            y = lmp::model::mlxl::switch_glu(
                x, weights_, p + "switch_mlp.gate_proj", p + "switch_mlp.up_proj",
                p + "switch_mlp.down_proj", inds, p + "switch_mlp.gate_up_proj");
            y = mx::sum(mx::multiply(y, mx::expand_dims(scores, -1)), -2);
        }

        const mx::array shared = weights_.linear(
            lmp::model::mlxl::swiglu(
                weights_.linear(x, p + "shared_expert.gate_proj"),
                weights_.linear(x, p + "shared_expert.up_proj")),
            p + "shared_expert.down_proj");
        const mx::array shared_gate = mx::sigmoid(weights_.linear(x, p + "shared_expert_gate"));
        return mx::add(y, mx::multiply(shared_gate, shared));
    }

    // The dense generation's FFN: one gated MLP where the MoE has 256 routed experts plus
    // a shared one. Same SwiGLU and same quantized `linear` the shared expert already
    // uses, so nothing new reaches the weight store or the kernels.
    mx::array forward_dense_mlp(int layer, const mx::array& x) const {
        if (ablation() == Ablate::mlp) {
            return mx::zeros_like(x);
        }
        return dense_mlp_at(prefix_ + "layers." + std::to_string(layer) + ".mlp.", x);
    }

    // Prefix-addressed so the MTP head's identically-shaped MLP reuses it rather than
    // carrying a second copy of the same three matmuls.
    mx::array dense_mlp_at(const std::string& p, const mx::array& x) const {
        const std::string fused = p + "gate_up_proj";
        if (weights_.is_quantized(fused)) {
            const mx::array gu = weights_.linear(x, fused);
            const std::vector<mx::array> half = mx::split(gu, 2, -1);
            return weights_.linear(lmp::model::mlxl::swiglu(half[0], half[1]), p + "down_proj");
        }
        return weights_.linear(lmp::model::mlxl::swiglu(weights_.linear(x, p + "gate_proj"),
                                                        weights_.linear(x, p + "up_proj")),
                               p + "down_proj");
    }

    // The single axis the two checkpoints differ on. Classified once at load(), which
    // refuses anything it does not recognise, so this cannot silently pick a graph.
    mx::array forward_ffn(int layer, const mx::array& x) const {
        return ffn_ == FfnKind::Dense ? forward_dense_mlp(layer, x) : forward_moe(layer, x);
    }

    mx::array forward_linear_layer(int layer, const mx::array& x, int seq_len) {
        const std::string p = prefix_ + "layers." + std::to_string(layer) + ".";
        mx::array h = rms_norm(x, p + "input_layernorm.weight");
        if (ablation() == Ablate::delta) {
            h = x;
        } else {
            mx::array attn_out = forward_gated_delta(
                p + "linear_attn.", h, ssm_caches_[static_cast<std::size_t>(layer)], seq_len);
            h = mx::add(x, attn_out);
        }
        mx::array mlp_in = rms_norm(h, p + "post_attention_layernorm.weight");
        return mx::add(h, forward_ffn(layer, mlp_in));
    }

    mx::array forward_full_attn_layer(int layer, const mx::array& x, int seq_len) {
        const std::string p = prefix_ + "layers." + std::to_string(layer) + ".";
        mx::array h = rms_norm(x, p + "input_layernorm.weight");
        mx::array attn_out =
            forward_self_attn(p + "self_attn.", h, kv_caches_[static_cast<std::size_t>(layer)],
                              qkv_caches_[static_cast<std::size_t>(layer)], seq_len);
        h = mx::add(x, attn_out);
        mx::array mlp_in = rms_norm(h, p + "post_attention_layernorm.weight");
        return mx::add(h, forward_ffn(layer, mlp_in));
    }

    // Set when load() refuses; empty otherwise. MlxBackend surfaces it verbatim so the
    // operator is told WHICH of the load preconditions failed.
    [[nodiscard]] const std::string& load_error() const noexcept { return load_error_; }

    // ---- the MTP head ----------------------------------------------------------------
    //
    // A separate checkpoint, merged into THIS store under an "mtp." prefix. It carries one
    // decoder layer, an fc over concat(embedding, hidden), two pre-fc norms and a final
    // norm -- and no embedding table and no lm_head, because it borrows the target's.
    //
    // Loaded after sanitize_weights() on purpose: that pass DROPS keys containing "mtp.",
    // which is correct for a target checkpoint that ships MTP tensors inline and would
    // otherwise delete exactly what we just merged.
    bool load_mtp(const std::string& mtp_dir) {
        mtp_loaded_ = false;
        mtp_block_size_ = load_mtp_block_size(mtp_dir);
        if (mtp_block_size_ < 2) {
            return false;
        }
        if (!weights_.load_directory_merged(mtp_dir, "mtp.")) {
            mtp_block_size_ = 0;
            return false;
        }
        // Refuse rather than discover it mid-generation: the head is addressed by key, so
        // a checkpoint laid out differently fails at the first draft, not at load.
        //
        // TWO KINDS OF KEY, AND THEY ARE NOT INTERCHANGEABLE. A norm is a single tensor
        // named in full. A linear is addressed by its BASE, and `linear()` resolves that
        // base to `.weight` (plus `.scales` / `.biases` when the tensor is quantized) --
        // there is no tensor at the bare base itself.
        //
        // Testing a base with has() therefore asks for a key no checkpoint on disk
        // contains. A real 4-bit head ships fc.weight, fc.scales and fc.biases and no
        // bare `fc`, so this refused EVERY quantized head it was ever handed --
        // Qwen3.8-27B-MTP-4bit among them -- and reported it as "not a usable MTP draft
        // head", which reads as a bad checkpoint rather than a bad check. It passed in
        // testing because the fixtures build unquantized heads, where `linear()` also
        // wants `.weight` and the base is still not a key. The check was never right; it
        // was only never exercised against a file.
        for (const char* key : {"mtp.norm.weight", "mtp.pre_fc_norm_hidden.weight",
                                "mtp.pre_fc_norm_embedding.weight"}) {
            if (!weights_.has(key)) {
                mtp_block_size_ = 0;
                return false;
            }
        }
        for (const char* base : {"mtp.fc", "mtp.layers.0.self_attn.q_proj"}) {
            if (!weights_.has(std::string(base) + ".weight")) {
                mtp_block_size_ = 0;
                return false;
            }
        }
        mtp_cache_ = KVCache{};
        mtp_qcache_ = QuantizedKVCache{};
        mtp_loaded_ = true;
        if (fuse_gate_up_enabled()) {
            fuse_quant_out_rows({"mtp.layers.0.mlp.gate_proj", "mtp.layers.0.mlp.up_proj"},
                                "mtp.layers.0.mlp.gate_up_proj");
            mx::clear_cache();
        }
        return true;
    }

    [[nodiscard]] bool is_dense() const noexcept { return ffn_ == FfnKind::Dense; }
    [[nodiscard]] bool has_mtp() const noexcept { return mtp_loaded_; }
    [[nodiscard]] int mtp_block_size() const noexcept { return mtp_block_size_; }

    // One MTP position: (token, target hidden) -> next hidden, appending to the head's own
    // KV cache. `hidden` is [1, n, hidden]; `token_ids` is [1, n].
    //
    // The concatenation order is EMBEDDING FIRST. It matches the reference and it is not
    // checkable by shape -- both halves are `hidden` wide, so getting it backwards
    // produces a running model whose drafts are noise.
    mx::array mtp_forward(const mx::array& token_ids, const mx::array& hidden) {
        const int seq_len = static_cast<int>(token_ids.shape()[1]);
        const mx::array e = embed_tokens(token_ids);
        const mx::array h_cast =
            hidden.dtype() == e.dtype() ? hidden : mx::astype(hidden, e.dtype());
        if (arch_ == BackboneArch::Qwen4) {
            // Matches mlx-vlm `Qwen4ExpMTPDraftModel` and llama.cpp `qwen4exp::graph_mtp`:
            // `h_cast` is the pre-mixer [1, S, hc * d] hyper-connection residual stream.
            const int B = static_cast<int>(e.shape()[0]);
            const int hc = cfg_.hc_count;
            const int d = cfg_.hidden_size;
            const mx::array proj_e = weights_.linear(
                rms_norm(e, "mtp.pre_fc_norm_embedding.weight"), "mtp.fc_embedding");
            const mx::array h_streams = mx::reshape(
                rms_norm(h_cast, "mtp.pre_fc_norm_hidden.weight"), {B, seq_len, hc, d});
            const mx::array proj_h = weights_.linear(h_streams, "mtp.fc_hidden");
            mx::array h = mx::reshape(
                mx::add(mx::expand_dims(proj_e, -2), proj_h), {B, seq_len, hc * d});

            const std::string p = "mtp.layers.0.";
            auto [attn_in, attn_inject] =
                forward_gated_residual(p + "attn_hyper_connection.", h, /*use_combine=*/true);
            const mx::array attn_out = forward_qsa_self_attn(
                p + "self_attn.", attn_in, mtp_cache_, mtp_idx_cache_, seq_len);
            h = hc_inject(h, attn_out, *attn_inject);

            auto [mlp_in, mlp_inject] =
                forward_gated_residual(p + "mlp_hyper_connection.", h, /*use_combine=*/true);
            const mx::array mlp_out = forward_moe_at(p + "mlp.", mlp_in, /*trace_layer=*/-1);
            return hc_inject(h, mlp_out, *mlp_inject);
        }

        mx::array h = mx::concatenate({rms_norm(e, "mtp.pre_fc_norm_embedding.weight"),
                                       rms_norm(h_cast, "mtp.pre_fc_norm_hidden.weight")},
                                      -1);
        h = weights_.linear(h, "mtp.fc");

        const std::string p = "mtp.layers.0.";
        const mx::array attn_in = rms_norm(h, p + "input_layernorm.weight");
        h = mx::add(h,
                    forward_self_attn(p + "self_attn.", attn_in, mtp_cache_, mtp_qcache_, seq_len));
        const mx::array mlp_in = rms_norm(h, p + "post_attention_layernorm.weight");
        h = mx::add(h, dense_mlp_at(p + "mlp.", mlp_in));
        return rms_norm(h, "mtp.norm.weight");
    }

    // Projects an MTP hidden state to vocab logits. On Qwen4 the MTP hidden state is
    // the pre-mixer [1, S, hc * d] stream so chaining stays exact, and `mtp.hyper_connection_mixer`
    // collapses it to [1, S, d] before `lm_head`.
    [[nodiscard]] mx::array mtp_logits_from_hidden(const mx::array& h) const {
        if (arch_ == BackboneArch::Qwen4) {
            const mx::Dtype target_dt =
                weights_.get("mtp.hyper_connection_mixer.hc_norm.weight").dtype();
            const mx::array h_cast = h.dtype() == target_dt ? h : mx::astype(h, target_dt);
            auto [mixed, _] =
                forward_gated_residual("mtp.hyper_connection_mixer.", h_cast, /*use_combine=*/false);
            return logits_from_hidden(mixed);
        }
        return logits_from_hidden(h);
    }

    // The head's cache is its own; the target's rollback never touches it, so partial
    // acceptance has to trim it explicitly (MtpProposer owns that decision).
    void mtp_trim(int n) {
        if (n > 0) {
            const int keep = mtp_cache_.offset > n ? mtp_cache_.offset - n : 0;
            mtp_cache_.truncate_to(keep);
            mtp_qcache_.truncate_to(keep);
            mtp_idx_cache_.truncate_to(keep);
        }
    }
    void mtp_reset() {
        mtp_cache_ = KVCache{};
        mtp_qcache_ = QuantizedKVCache{};
        mtp_idx_cache_.clear();
    }

    // Force the last hidden row onto the device BEFORE the prefill-chunk clear_cache.
    //
    // forward_logits() keeps last_hidden_ as the full chunk tensor, lazy. logits_to_host
    // only evals the final-position slice through the lm_head, so the rest of that graph
    // can still be sitting on reclaimable intermediates. clear_cache then drops them.
    // MTP's first propose() evals last_hidden; after a multi-kilotoken Restore prefill
    // that eval has been observed to never return (no [spec] line, no decode journals,
    // harness SIGKILL at the try cap). Propose only reads rows.back(), so keep that row
    // alone and materialize it now.
    void pin_last_hidden_for_decode() {
        if (!mtp_loaded_ || !last_hidden_.has_value()) {
            return;
        }
        mx::array& h = *last_hidden_;
        const int seq = static_cast<int>(h.shape()[1]);
        const int hidden = static_cast<int>(h.shape()[2]);
        mx::array last = mx::slice(h, {0, seq - 1, 0}, {1, seq, hidden});
        mx::eval(last);
        last_hidden_ = std::move(last);
    }

    // The final-normed hidden from the most recent forward, which is what the head
    // consumes and what the LM head consumes. Captured only while an MTP head is loaded:
    // holding it otherwise would keep a [1, seq, 5120] array alive for nothing.
    [[nodiscard]] const std::optional<mx::array>& last_hidden() const noexcept {
        return last_hidden_;
    }

    [[nodiscard]] mx::array logits_from_hidden_public(const mx::array& h) const {
        return logits_from_hidden(h);
    }

    // --- image embedding splice ------------------------------------------------
    //
    // Visual rows REPLACE the embeddings of the `<|image_pad|>` tokens they cover. That
    // is the WHOLE of the multimodal seam for this checkpoint: `deepstack_visual_indexes`
    // is empty, so nothing is injected at any later layer, and everything downstream --
    // 40 layers, the KV caches, the gated-delta recurrences, the sampler -- runs exactly
    // as it does for text.
    //
    // Set per forward by the backend, because prefill is chunked: an image runs to
    // hundreds of tokens and does not respect the 512-token chunk edge, so each chunk
    // receives the sub-range of rows that lands inside it.
    struct EmbedSplice {
        int offset = 0; // position within THIS chunk
        mx::array rows; // [count, hidden]
    };

    void set_embed_splices(std::vector<EmbedSplice> splices) {
        splices_ = std::move(splices);
    }
    void clear_embed_splices() { splices_.clear(); }

private:
    std::string prefix_;
    std::string lm_head_key_{"language_model.lm_head"};
    Qwen35MoeConfig cfg_{};
    BackboneArch arch_{BackboneArch::Qwen35};
    FfnKind ffn_{FfnKind::Moe};
    std::string load_error_;
    bool mtp_loaded_ = false;
    bool mtp_inline_ = false;
    int mtp_block_size_ = 0;
    bool keep_vision_ = false;
    bool vision_loaded_ = false;
    std::vector<EmbedSplice> splices_;
    Qwen35VisionConfig vision_cfg_{};
    Qwen35VisionTower vision_{};
    KVCache mtp_cache_{};
    // The draft head keeps its own pair for the same reason it keeps its own KVCache:
    // the target's rollback must never reach it.
    QuantizedKVCache mtp_qcache_{};
    QsaIndexerCache mtp_idx_cache_{};
    std::optional<mx::array> last_hidden_;
    WeightStore weights_;
    NgramStore ngram_store_;
    std::vector<KVCache> kv_caches_;
    // Parallel to kv_caches_ and empty until a context gets long enough to be worth
    // converting. `kv_caches_[l].offset` stays the single source of truth for the token
    // count either way -- rope reads it, cache_seq_len() reads it, and restore() rolls it
    // back -- so the quantized cache mirrors that number rather than owning a second one.
    std::vector<QuantizedKVCache> qkv_caches_;
    std::vector<QsaIndexerCache> idx_caches_;
    std::vector<SsmCache> ssm_caches_;
    std::vector<PleCache> ple_caches_;

    // LMP_FUSE_GATE_UP=0 is the control arm. Default on; read once, because a getenv
    // per layer would itself be a load-time cost and a getenv per token would be worse.
    static bool fuse_gate_up_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("LMP_FUSE_GATE_UP");
            return v == nullptr || std::string_view(v) != "0";
        }();
        return on;
    }

    // Stack each MoE layer's gate_proj and up_proj into one quantized weight so decode
    // issues one gather_qmm per layer instead of two. switch_glu.hpp explains why this is
    // numerically a no-op and why the launch count is what matters.
    //
    // Done at LOAD, not per step: concatenating 281 MB per layer on every token would
    // cost far more traffic than the dispatch it saves. The halves are erased as we go,
    // so the resident total is unchanged and the transient peak is one layer's copy.
    //
    // The eval() before the erase is load-bearing. mx::concatenate is lazy, so dropping
    // the map's references first would leave the fused array holding its inputs alive
    // through the graph and free nothing -- 11 GB of experts would be resident twice.
    void fuse_expert_gate_up_at(const std::string& p) {
        const std::string g = p + "gate_proj";
        const std::string u = p + "up_proj";
        const std::string f = p + "gate_up_proj";
        if (!weights_.is_quantized(g) || !weights_.is_quantized(u)) {
            return; // dense layer, or an unquantized export: nothing to fuse
        }
        const QuantWeight qg = weights_.quant(g);
        const QuantWeight qu = weights_.quant(u);
        if (qg.group_size != qu.group_size || qg.bits != qu.bits ||
            qg.mode != qu.mode || qg.biases.has_value() != qu.biases.has_value()) {
            return;
        }
        if (qg.weight.ndim() != 3 || qu.weight.ndim() != 3 ||
            qg.weight.shape()[0] != qu.weight.shape()[0] ||
            qg.weight.shape()[1] != qu.weight.shape()[1] ||
            qg.weight.shape()[2] != qu.weight.shape()[2]) {
            return; // unequal halves would make split(2) the wrong cut
        }
        mx::array w = mx::concatenate({qg.weight, qu.weight}, 1);
        mx::array sc = mx::concatenate({qg.scales, qu.scales}, 1);
        std::vector<mx::array> force{w, sc};
        std::optional<mx::array> bi;
        if (qg.biases && qu.biases) {
            bi = mx::concatenate({*qg.biases, *qu.biases}, 1);
            force.push_back(*bi);
        }
        mx::eval(force);
        weights_.set(f + ".weight", w);
        weights_.set(f + ".scales", sc);
        if (bi) {
            weights_.set(f + ".biases", *bi);
        }
        weights_.remap_quant_spec(g, f);
        for (const std::string& half : {g, u}) {
            weights_.erase(half + ".weight");
            weights_.erase(half + ".scales");
            weights_.erase(half + ".biases");
        }
    }

    void fuse_expert_gate_up() {
        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            fuse_expert_gate_up_at(prefix_ + "layers." + std::to_string(layer) +
                                   ".mlp.switch_mlp.");
        }
        if (arch_ == BackboneArch::Qwen4) {
            fuse_expert_gate_up_at("mtp.layers.0.mlp.switch_mlp.");
        }
        // Hand the halves back to the OS rather than leaving them in MLX's allocator
        // cache. Measured: without this the process finishes load holding 12.79 GB of
        // cache against 1.44 GB unfused, for the same 18.24 GB active and 19.00 GB peak.
        mx::clear_cache();
    }

    // Dense 2D affine-4: concat packed rows along the output axis. Same contract as
    // fuse_expert_gate_up (eval before erase) but axis 0, because these weights are
    // [out, in/8] rather than [experts, out, in].
    bool fuse_quant_out_rows(const std::vector<std::string>& bases, const std::string& out_key) {
        if (bases.size() < 2) {
            return false;
        }
        std::vector<QuantWeight> qs;
        qs.reserve(bases.size());
        for (const std::string& b : bases) {
            if (!weights_.is_quantized(b)) {
                return false;
            }
            qs.push_back(weights_.quant(b));
        }
        const QuantWeight& q0 = qs[0];
        if (q0.weight.ndim() != 2) {
            return false;
        }
        std::vector<mx::array> ws;
        std::vector<mx::array> scs;
        std::vector<mx::array> bis;
        for (const QuantWeight& q : qs) {
            if (q.group_size != q0.group_size || q.bits != q0.bits || q.mode != q0.mode ||
                q.biases.has_value() != q0.biases.has_value() || q.weight.ndim() != 2 ||
                q.weight.shape()[1] != q0.weight.shape()[1]) {
                return false;
            }
            ws.push_back(q.weight);
            scs.push_back(q.scales);
            if (q.biases) {
                bis.push_back(*q.biases);
            }
        }
        mx::array w = mx::concatenate(ws, 0);
        mx::array sc = mx::concatenate(scs, 0);
        std::vector<mx::array> force{w, sc};
        std::optional<mx::array> bi;
        if (!bis.empty()) {
            bi = mx::concatenate(bis, 0);
            force.push_back(*bi);
        }
        mx::eval(force);
        weights_.set(out_key + ".weight", w);
        weights_.set(out_key + ".scales", sc);
        if (bi) {
            weights_.set(out_key + ".biases", *bi);
        }
        for (const std::string& b : bases) {
            if (b == out_key) {
                continue;
            }
            weights_.erase(b + ".weight");
            weights_.erase(b + ".scales");
            weights_.erase(b + ".biases");
        }
        return true;
    }

    void fuse_dense_shared_x() {
        int n_glu = 0;
        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            const std::string lp = prefix_ + "layers." + std::to_string(layer) + ".";
            if (fuse_quant_out_rows({lp + "mlp.gate_proj", lp + "mlp.up_proj"},
                                    lp + "mlp.gate_up_proj")) {
                ++n_glu;
            }
        }
        std::fprintf(stderr, "dense concat: gate_up=%d qkv=0 / %d layers\n", n_glu,
                     cfg_.num_hidden_layers);
        mx::clear_cache();
    }

    void init_inline_mtp() {
        for (const char* key : {"mtp.pre_fc_norm_embedding.weight",
                                "mtp.pre_fc_norm_hidden.weight",
                                "mtp.hyper_connection_mixer.hc_norm.weight",
                                "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                                "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                                "mtp.fc_embedding.weight",
                                "mtp.fc_hidden.weight",
                                "mtp.layers.0.self_attn.q_proj.weight"}) {
            if (!weights_.has(key)) {
                return;
            }
        }
        mtp_cache_ = KVCache{};
        mtp_qcache_ = QuantizedKVCache{};
        mtp_idx_cache_.clear();
        mtp_block_size_ = cfg_.mtp_block_size >= 2 ? cfg_.mtp_block_size : 4;
        mtp_loaded_ = true;
        mtp_inline_ = true;
    }

    static bool is_qwen4_fold_one_norm(std::string_view key) noexcept {
        return key.ends_with(".q_layernorm.weight") ||
               key.ends_with(".k_layernorm.weight") ||
               key.ends_with(".q_norm.weight") ||
               key.ends_with(".k_norm.weight") ||
               key.ends_with(".hc_norm.weight") ||
               key.ends_with(".norm_key.weight") ||
               key.ends_with(".norm_query.weight") ||
               key.ends_with(".norm_conv.weight") ||
               key.ends_with(".pre_fc_norm_embedding.weight") ||
               key.ends_with(".pre_fc_norm_hidden.weight");
    }

    static std::string normalize_qwen4_key(std::string_view key) {
        if (key.rfind("model.language_model.", 0) == 0) {
            return "model." + std::string(key.substr(std::string_view("model.language_model.").size()));
        }
        if (key.rfind("language_model.model.", 0) == 0) {
            return "model." + std::string(key.substr(std::string_view("language_model.model.").size()));
        }
        if (key.rfind("language_model.", 0) == 0) {
            return std::string(key.substr(std::string_view("language_model.").size()));
        }
        if (key.rfind("model.vision_tower.", 0) == 0) {
            return "vision_tower." + std::string(key.substr(std::string_view("model.vision_tower.").size()));
        }
        if (key.rfind("model.visual.", 0) == 0) {
            return "vision_tower." + std::string(key.substr(std::string_view("model.visual.").size()));
        }
        if (key.rfind("visual.", 0) == 0) {
            return "vision_tower." + std::string(key.substr(std::string_view("visual.").size()));
        }
        if (key.rfind("model.mtp.", 0) == 0) {
            return "mtp." + std::string(key.substr(std::string_view("model.mtp.").size()));
        }
        return std::string(key);
    }

    void sanitize_qwen4_weights() {
        auto& w = weights_.mutable_weights();
        prefix_ = "model.";
        lm_head_key_ = "lm_head";

        // Detect whether zero-centered RMSNorms (`w` for `1 + w`) need folding BEFORE
        // normalizing prefixes. Mirrors ml-explore/mlx-lm `qwen4_exp/checkpoint.py`:
        //   - Raw HF (`model.language_model.*`, unsanitized conv1d, `shard_i`) -> fold
        //   - mlx-vlm (`language_model.*`, unmerged `block_inject_weight` / `shards.i`) -> fold
        //   - mlx-lm (`model.layers.*`, pre-merged `input_mix_weight_down`, per-head) -> already folded
        bool has_unsanitized_conv1d = false;
        bool has_hf_lm_prefix = false;
        bool has_vlm_lm_prefix = false;
        bool has_block_inject = false;
        for (const auto& [key, val] : w) {
            if (key.rfind("model.language_model.", 0) == 0) {
                has_hf_lm_prefix = true;
            } else if (key.rfind("language_model.", 0) == 0) {
                has_vlm_lm_prefix = true;
            }
            if (key.ends_with("block_inject_weight.weight")) {
                has_block_inject = true;
            }
            if (key.find("conv1d.weight") != std::string::npos && val.ndim() == 3 &&
                val.shape()[2] != 1) {
                has_unsanitized_conv1d = true;
            }
        }
        bool ngram_flat_shards = false;
        for (int ple_id : cfg_.ple_layer_ids) {
            if (const auto* lt = ngram_store_.layer(ple_id - 1)) {
                if (lt->layout == NgramStore::Layout::FlatShards) {
                    ngram_flat_shards = true;
                }
            }
        }
        const bool fold_one =
            has_unsanitized_conv1d || has_hf_lm_prefix ||
            (has_vlm_lm_prefix && (has_block_inject || ngram_flat_shards));

        // Normalize `quant_specs_` keys in lockstep so mixed-bit specs (e.g. oQ4e-mtp
        // 8-bit hyper-connections & MTP vs 4-bit experts) match after key normalization.
        {
            auto& qs = weights_.mutable_quant_specs();
            std::unordered_map<std::string, QuantSpec> normalized_qs;
            normalized_qs.reserve(qs.size());
            for (auto& [k, spec] : qs) {
                normalized_qs.emplace(normalize_qwen4_key(k), std::move(spec));
            }
            qs = std::move(normalized_qs);
        }

        std::unordered_map<std::string, mx::array> out;
        out.reserve(w.size());
        std::vector<mx::array> to_eval;

        for (auto& [orig_key, val] : w) {
            std::string key = normalize_qwen4_key(orig_key);

            const bool is_vision = key.rfind("vision_tower.", 0) == 0;
            if (is_vision && !keep_vision_) {
                continue;
            }
            if (is_vision) {
                out.emplace(std::move(key), std::move(val));
                continue;
            }
            // Drop n-gram hash constants (already verified by NgramStore) and any stray
            // n-gram weights.
            if (key.ends_with("ple_embedding.layer_multipliers") ||
                key.ends_with("ple_embedding.ngram_heads_vocab_sizes") ||
                key.ends_with("ple_embedding.ngram_heads_offsets") ||
                is_ngram_table_key(key)) {
                continue;
            }
            // Raw HF stacked expert weights -> switch_mlp.{gate,up,down}_proj.weight.
            if (key.ends_with("mlp.experts.gate_up_proj")) {
                const std::string base =
                    key.substr(0, key.size() - std::string_view("experts.gate_up_proj").size());
                const int E = static_cast<int>(val.shape()[0]);
                const int out2 = static_cast<int>(val.shape()[1]);
                const int in_d = static_cast<int>(val.shape()[2]);
                const int mid = out2 / 2;
                mx::array g = mx::slice(val, {0, 0, 0}, {E, mid, in_d});
                mx::array u = mx::slice(val, {0, mid, 0}, {E, out2, in_d});
                to_eval.push_back(g);
                to_eval.push_back(u);
                out.emplace(base + "switch_mlp.gate_proj.weight", std::move(g));
                out.emplace(base + "switch_mlp.up_proj.weight", std::move(u));
                continue;
            }
            if (key.ends_with("mlp.experts.down_proj")) {
                const std::string base =
                    key.substr(0, key.size() - std::string_view("experts.down_proj").size());
                out.emplace(base + "switch_mlp.down_proj.weight", std::move(val));
                continue;
            }

            mx::array v = std::move(val);
            if (key.find("conv1d.weight") != std::string::npos && v.ndim() == 3 &&
                v.shape()[2] != 1) {
                v = mx::moveaxis(v, 2, 1);
                to_eval.push_back(v);
            }
            if (fold_one && is_qwen4_fold_one_norm(key) && v.ndim() == 1) {
                v = mx::add(v, mx::astype(mx::array(1.0f), v.dtype()));
                to_eval.push_back(v);
            }
            out.emplace(std::move(key), std::move(v));
        }

        if (!to_eval.empty()) {
            mx::eval(to_eval);
        }
        w = std::move(out);

        // Merge `block_inject_weight` into `input_mix_weight_down` along axis 0 when
        // both exist with compatible layouts (single matmul per hyper-connection).
        std::vector<std::string> inject_prefixes;
        for (const auto& [k, _] : w) {
            if (k.ends_with("block_inject_weight.weight")) {
                inject_prefixes.push_back(
                    k.substr(0, k.size() - std::string_view("block_inject_weight.weight").size()));
            }
        }
        for (const std::string& p : inject_prefixes) {
            const std::string down = p + "input_mix_weight_down";
            const std::string inj = p + "block_inject_weight";
            if (!weights_.has(down + ".weight")) {
                continue;
            }
            if (weights_.is_quantized(down) && weights_.is_quantized(inj)) {
                (void)fuse_quant_out_rows({down, inj}, down);
            } else if (!weights_.is_quantized(down) && !weights_.is_quantized(inj)) {
                mx::array merged = mx::concatenate(
                    {weights_.get(down + ".weight"), weights_.get(inj + ".weight")}, 0);
                mx::eval(merged);
                weights_.set(down + ".weight", std::move(merged));
                weights_.erase(inj + ".weight");
            }
        }
    }

    void sanitize_weights() {
        if (arch_ == BackboneArch::Qwen4) {
            sanitize_qwen4_weights();
            return;
        }
        auto& w = weights_.mutable_weights();

        // Mirrors mlx-lm's Qwen3.5-MoE sanitize(): the RMSNorm "+1" shift and the
        // conv1d axis fixup are only needed for raw (unconverted) HF checkpoints,
        // detected strictly from unsanitized conv1d layout `(C, 1, K)` (never from
        // `mtp.*` presence, which would corrupt pre-converted checkpoints with inline MTP).
        bool has_unsanitized_conv1d = false;
        for (const auto& [key, val] : w) {
            if (key.find("conv1d.weight") != std::string::npos && val.ndim() == 3 &&
                val.shape()[2] != 1) {
                has_unsanitized_conv1d = true;
            }
        }
        const bool should_shift_norm_weights = has_unsanitized_conv1d;

        std::vector<std::pair<std::string, mx::array>> updated;
        std::vector<std::string> to_erase;

        for (auto& [key, val] : w) {
            const bool is_vision = key.find("vision_tower") != std::string::npos;
            if (key.find("mtp.") != std::string::npos || (is_vision && !keep_vision_)) {
                to_erase.push_back(key);
                continue;
            }
            if (is_vision) {
                continue;
            }
            if (key.find("conv1d.weight") != std::string::npos && val.ndim() == 3 &&
                val.shape()[2] != 1) {
                updated.emplace_back(key, mx::moveaxis(val, 2, 1));
                to_erase.push_back(key);
            }
            if (should_shift_norm_weights &&
                (key.ends_with(".input_layernorm.weight") ||
                 key.ends_with(".post_attention_layernorm.weight") ||
                 key.ends_with("model.norm.weight") ||
                 key.ends_with(".q_norm.weight") ||
                 key.ends_with(".k_norm.weight"))) {
                if (val.ndim() == 1) {
                    updated.emplace_back(key, mx::add(val, mx::astype(mx::array(1.0f),
                                                                      val.dtype())));
                    to_erase.push_back(key);
                }
            }
        }
        for (const auto& k : to_erase) {
            w.erase(k);
        }
        for (auto& [k, v] : updated) {
            w.insert_or_assign(std::move(k), std::move(v));
        }
    }

    // Qwen4 GatedResidual (hyper-connection stream mix + optional per-stream inject gate).
    std::pair<mx::array, std::optional<mx::array>> forward_gated_residual(
        const std::string& p, const mx::array& hyper, bool use_combine) const {
        const int B = static_cast<int>(hyper.shape()[0]);
        const int S = static_cast<int>(hyper.shape()[1]);
        const int hc = cfg_.hc_count;
        const int d = cfg_.hidden_size;
        const int lr = cfg_.hc_lowrank;

        const mx::array normed = group_rms_norm(
            hyper, weights_.get(p + "hc_norm.weight"), d, cfg_.rms_norm_eps);
        const mx::array down_full = weights_.linear(normed, p + "input_mix_weight_down");
        const mx::array inv_hc = mx::array(1.0f / static_cast<float>(hc), normed.dtype());
        const int down_cols = static_cast<int>(down_full.shape()[2]);
        const mx::array down_lo =
            down_cols > lr ? mx::slice(down_full, {0, 0, 0}, {B, S, lr}) : down_full;
        mx::array w = silu(mx::multiply(down_lo, inv_hc));
        w = mx::sigmoid(weights_.linear(w, p + "input_mix_weight_up"));
        w = mx::reshape(w, {B, S, hc, d});
        mx::array mixed =
            mx::mean(mx::multiply(w, mx::reshape(normed, {B, S, hc, d})), -2);
        if (!use_combine) {
            return {std::move(mixed), std::nullopt};
        }
        const mx::array inject_raw =
            down_cols >= lr + hc
                ? mx::slice(down_full, {0, 0, lr}, {B, S, lr + hc})
                : weights_.linear(normed, p + "block_inject_weight");
        const mx::array two = mx::array(2.0f, normed.dtype());
        mx::array inject = mx::multiply(two, mx::sigmoid(mx::multiply(inject_raw, inv_hc)));
        return {std::move(mixed), std::move(inject)};
    }

    [[nodiscard]] mx::array hc_inject(const mx::array& hyper, const mx::array& x,
                                      const mx::array& inject) const {
        const int B = static_cast<int>(x.shape()[0]);
        const int S = static_cast<int>(x.shape()[1]);
        const int hc_dim = cfg_.hc_count * cfg_.hidden_size;
        const mx::array scaled =
            mx::multiply(mx::expand_dims(x, -2), mx::expand_dims(inject, -1));
        return mx::add(hyper, mx::reshape(scaled, {B, S, hc_dim}));
    }

    mx::array forward_ple_layer(int layer, const mx::array& hidden,
                                const std::vector<std::int32_t>& host_ids) {
        const std::string p = prefix_ + "layers." + std::to_string(layer) + ".ple.";
        const int B = static_cast<int>(hidden.shape()[0]);
        const int S = static_cast<int>(hidden.shape()[1]);
        const int d = cfg_.hidden_size;
        const int hc = cfg_.hc_count;
        const int hc_dim = hc * d;

        PleCache& cache = ple_caches_[static_cast<std::size_t>(layer)];
        const mx::array emb = ngram_store_.lookup_mlx(
            layer, host_ids.data(), host_ids.size(), cache.prev_tokens, hidden.dtype());

        const mx::array key = mx::reshape(
            group_rms_norm(weights_.linear(emb, p + "key_proj"),
                           weights_.get(p + "norm_key.weight"), d, cfg_.rms_norm_eps),
            {B, S, hc, d});
        const mx::array value = weights_.linear(emb, p + "value_proj");
        const mx::array query = mx::reshape(
            group_rms_norm(hidden, weights_.get(p + "norm_query.weight"), d, cfg_.rms_norm_eps),
            {B, S, hc, d});

        const mx::array inv_sqrt_d =
            mx::array(1.0f / std::sqrt(static_cast<float>(d)), mx::float32);
        mx::array gate = mx::multiply(
            mx::sum(mx::multiply(mx::astype(key, mx::float32), mx::astype(query, mx::float32)),
                    -1, /*keepdims=*/true),
            inv_sqrt_d);
        gate = mx::multiply(
            mx::sqrt(mx::maximum(mx::abs(gate), mx::array(1e-6f, mx::float32))),
            mx::sign(gate));
        const mx::array sig = mx::astype(mx::sigmoid(gate), value.dtype());
        const mx::array gated =
            mx::reshape(mx::multiply(sig, mx::expand_dims(value, -2)), {B, S, hc_dim});

        const mx::array normed_gated = group_rms_norm(
            gated, weights_.get(p + "norm_conv.weight"), d, cfg_.rms_norm_eps);
        const int state_len = (cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size;
        const mx::array conv_state = cache.conv_state.value_or(
            mx::zeros({B, state_len, hc_dim}, hidden.dtype()));
        const mx::array full = mx::concatenate({conv_state, normed_gated}, 1);
        cache.conv_state = mx::contiguous(
            mx::slice(full, {0, full.shape()[1] - state_len, 0}, {B, full.shape()[1], hc_dim}));
        const mx::array conv_out = silu(mx::conv1d(
            full, weights_.get(p + "conv1d.weight"), /*stride=*/1, /*padding=*/0,
            /*dilation=*/cfg_.ngram_size, /*groups=*/hc_dim));
        return mx::add(gated, conv_out);
    }

    mx::array forward_qsa_self_attn(const std::string& p, const mx::array& h,
                                    KVCache& kv_cache, QsaIndexerCache& idx_cache,
                                    int /*seq_len*/) {
        namespace ff = mx::fast;
        const int B = static_cast<int>(h.shape()[0]);
        const int L = static_cast<int>(h.shape()[1]);
        const int n_heads = cfg_.num_attention_heads;
        const int n_kv = cfg_.num_key_value_heads;
        const int head_dim = cfg_.head_dim;
        const int rotary_dim = static_cast<int>(head_dim * cfg_.partial_rotary_factor);

        mx::array q_out = weights_.linear(h, p + "q_proj");
        mx::array k = weights_.linear(h, p + "k_proj");
        mx::array v = weights_.linear(h, p + "v_proj");

        const mx::array q_heads = mx::reshape(q_out, {B, L, n_heads, head_dim * 2});
        const std::vector<mx::array> qg = mx::split(q_heads, 2, -1);
        mx::array queries = mx::reshape(qg[0], {B, L, n_heads * head_dim});
        mx::array gate = mx::reshape(qg[1], {B, L, n_heads * head_dim});

        queries = mx::transpose(
            mx::reshape(ff::rms_norm(
                            mx::reshape(queries, {B, L, n_heads, head_dim}),
                            weights_.get(p + "q_norm.weight"), cfg_.rms_norm_eps),
                        {B, L, n_heads, head_dim}),
            {0, 2, 1, 3});
        k = mx::transpose(
            mx::reshape(ff::rms_norm(
                            mx::reshape(k, {B, L, n_kv, head_dim}),
                            weights_.get(p + "k_norm.weight"), cfg_.rms_norm_eps),
                        {B, L, n_kv, head_dim}),
            {0, 2, 1, 3});
        v = mx::transpose(mx::reshape(v, {B, L, n_kv, head_dim}), {0, 2, 1, 3});

        const int offset = kv_cache.offset;
        queries = ff::rope(queries, rotary_dim, false, cfg_.rope_theta, 1.0f, offset);
        k = ff::rope(k, rotary_dim, false, cfg_.rope_theta, 1.0f, offset);

        auto [k_cat, v_cat] = kv_cache.update_and_fetch(k, v);
        const std::optional<QsaSelection> selection =
            qsa_select_blocks(cfg_, weights_, p, h, idx_cache);

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        mx::array attn = mx::zeros({1}, h.dtype());
        if (selection.has_value()) {
            attn = qsa_sparse_sdpa(queries, k_cat, v_cat, *selection, scale);
        } else {
            if (idx_cache.kv.keys && idx_cache.kv.values) {
                kv_cache.keys =
                    mx::depends({*kv_cache.keys}, {*idx_cache.kv.keys, *idx_cache.kv.values})[0];
            }
            attn = ff::scaled_dot_product_attention(
                queries, k_cat, v_cat, scale, (L > 1) ? "causal" : "");
        }
        attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, L, n_heads * head_dim});
        attn = mx::multiply(attn, mx::sigmoid(gate));
        return weights_.linear(attn, p + "o_proj");
    }

    mx::array forward_qwen4_hidden(const mx::array& input_ids, int seq_len) {
        std::vector<std::int32_t> host_ids;
        if (!cfg_.ple_layer_ids.empty()) {
            mx::array ids_i32 = mx::astype(mx::reshape(input_ids, {-1}), mx::int32);
            mx::eval(ids_i32);
            const std::int32_t* p = ids_i32.data<std::int32_t>();
            host_ids.assign(p, p + static_cast<std::size_t>(seq_len));
        }
        mx::array h = apply_embed_splices(embed_tokens(input_ids), seq_len);
        if (MoeTrace::instance().enabled() && seq_len == 1) {
            if (!host_ids.empty()) {
                MoeTrace::instance().set_token(host_ids[0]);
            } else {
                mx::array t = mx::astype(mx::reshape(input_ids, {-1}), mx::int32);
                mx::eval(t);
                MoeTrace::instance().set_token(t.data<int>()[0]);
            }
        }
        h = mx::tile(h, {1, 1, cfg_.hc_count});

        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            if (cfg_.ple_index_for(layer) >= 0) {
                h = mx::add(h, forward_ple_layer(layer, h, host_ids));
            }
            const std::string lp = prefix_ + "layers." + std::to_string(layer) + ".";
            auto [attn_in, attn_inject] =
                forward_gated_residual(lp + "attn_hyper_connection.", h, /*use_combine=*/true);
            mx::array attn_out = mx::zeros_like(attn_in);
            if (cfg_.is_linear_layer(layer)) {
                if (ablation() != Ablate::delta) {
                    attn_out = forward_gated_delta(
                        lp + "linear_attn.", attn_in,
                        ssm_caches_[static_cast<std::size_t>(layer)], seq_len);
                }
            } else {
                attn_out = forward_qsa_self_attn(
                    lp + "self_attn.", attn_in,
                    kv_caches_[static_cast<std::size_t>(layer)],
                    idx_caches_[static_cast<std::size_t>(layer)], seq_len);
            }
            h = hc_inject(h, attn_out, *attn_inject);

            auto [mlp_in, mlp_inject] =
                forward_gated_residual(lp + "mlp_hyper_connection.", h, /*use_combine=*/true);
            h = hc_inject(h, forward_ffn(layer, mlp_in), *mlp_inject);
        }

        if (mtp_loaded_) {
            // Qwen4 MTP consumes the pre-mixer [1, S, hc_count * hidden_size] state.
            last_hidden_ = h;
        }
        auto [out, _] =
            forward_gated_residual(prefix_ + "hyper_connection_mixer.", h, /*use_combine=*/false);
        return out;
    }

    // The layer stack, shared verbatim by forward_logits and forward_logits_all so the two
    // cannot drift apart. Returns the final-normed hidden state, [1, seq_len, hidden].
    mx::array forward_hidden(const mx::array& input_ids, int seq_len) {
        if (arch_ == BackboneArch::Qwen4) {
            return forward_qwen4_hidden(input_ids, seq_len);
        }
        mx::array h = apply_embed_splices(embed_tokens(input_ids), seq_len);
        if (MoeTrace::instance().enabled() && seq_len == 1) {
            mx::array t = mx::astype(mx::reshape(input_ids, {-1}), mx::int32);
            mx::eval(t);
            MoeTrace::instance().set_token(t.data<int>()[0]);
        }

        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            if (cfg_.is_linear_layer(layer)) {
                h = forward_linear_layer(layer, h, seq_len);
            } else {
                h = forward_full_attn_layer(layer, h, seq_len);
            }
        }

        mx::array out = rms_norm(h, prefix_ + "norm.weight");
        if (mtp_loaded_) {
            last_hidden_ = out;
        }
        return out;
    }

    [[nodiscard]] mx::array embed_tokens(const mx::array& ids) const {
        return weights_.embed_lookup(ids, prefix_ + "embed_tokens");
    }


    // Rebuilt by concatenation rather than scatter: an image is a CONTIGUOUS run of pads,
    // so a chunk carrying k images is at most 2k+1 pieces, and concatenate keeps the
    // whole thing one graph node the compiler can fuse. A scatter over row indices would
    // express the same edit as a gather-modify-write over the full [1, L, hidden] block.
    [[nodiscard]] mx::array apply_embed_splices(mx::array h, int seq_len) const {
        if (splices_.empty()) {
            return h;
        }
        const int hidden = static_cast<int>(h.shape()[2]);
        std::vector<mx::array> pieces;
        int cursor = 0;
        for (const EmbedSplice& s : splices_) {
            const int count = static_cast<int>(s.rows.shape()[0]);
            if (s.offset < cursor || s.offset + count > seq_len) {
                // The backend computed these from the same chunk bounds it passed in, so
                // this is a programming error rather than bad input -- and a silently
                // dropped splice is an image the model never sees while everything
                // downstream reports success.
                throw std::runtime_error(
                    "embed splice [" + std::to_string(s.offset) + "," +
                    std::to_string(s.offset + count) + ") does not fit a chunk of " +
                    std::to_string(seq_len) + " starting at " + std::to_string(cursor));
            }
            if (s.offset > cursor) {
                pieces.push_back(mx::slice(h, {0, cursor, 0}, {1, s.offset, hidden}));
            }
            pieces.push_back(
                mx::astype(mx::reshape(s.rows, {1, count, hidden}), h.dtype()));
            cursor = s.offset + count;
        }
        if (cursor < seq_len) {
            pieces.push_back(mx::slice(h, {0, cursor, 0}, {1, seq_len, hidden}));
        }
        return mx::concatenate(pieces, 1);
    }

    [[nodiscard]] mx::array rms_norm(const mx::array& x, const std::string& wkey) const {
        return mx::fast::rms_norm(x, weights_.get(wkey), cfg_.rms_norm_eps);
    }

    [[nodiscard]] mx::array logits_from_hidden(const mx::array& h) const {
        if (cfg_.tie_word_embeddings) {
            return weights_.tied_logits(h, prefix_ + "embed_tokens");
        }
        return weights_.linear(h, lm_head_key_);
    }

    mx::array forward_gated_delta(const std::string& p, const mx::array& inputs, SsmCache& cache, int /*seq_len*/) {
        const int B = static_cast<int>(inputs.shape()[0]);
        const int S = static_cast<int>(inputs.shape()[1]);
        const int key_dim = cfg_.linear_num_key_heads * cfg_.linear_key_head_dim;
        const int value_dim = cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
        const int conv_dim = key_dim * 2 + value_dim;

        mx::array qkv = weights_.linear(inputs, p + "in_proj_qkv");
        mx::array z = weights_.linear(inputs, p + "in_proj_z");
        mx::array b = weights_.linear(inputs, p + "in_proj_b");
        mx::array a = weights_.linear(inputs, p + "in_proj_a");

        mx::array conv_state = cache.conv_state.value_or(
            mx::zeros({B, cfg_.linear_conv_kernel_dim - 1, conv_dim}, inputs.dtype()));
        mx::array conv_input = mx::concatenate({conv_state, qkv}, 1);
        // mx::contiguous, as mlx-lm does: a bare slice is a strided view that both keeps
        // the whole parent conv_input buffer alive across the step boundary and makes
        // next step's concatenate read from a strided source.
        cache.conv_state = mx::contiguous(
            mx::slice(conv_input, {0, conv_input.shape()[1] - (cfg_.linear_conv_kernel_dim - 1), 0},
                      {B, conv_input.shape()[1], conv_dim}));

        mx::array conv_w = weights_.get(p + "conv1d.weight");
        mx::array conv_out = lmp::model::mlxl::silu(
            mx::conv1d(conv_input, conv_w, /*stride=*/1, /*padding=*/0, /*dilation=*/1, conv_dim));

        // One split, not three slices. mlx-lm splits here and `lmp_diag graph` counted
        // the difference: 110 Slice nodes against the reference's 40 Split, for the same
        // partition of the same buffer.
        const std::vector<mx::array> qkv_parts =
            mx::split(conv_out, mx::Shape{key_dim, 2 * key_dim}, 2);

        mx::array q = mx::reshape(qkv_parts[0], {B, S, cfg_.linear_num_key_heads, cfg_.linear_key_head_dim});
        mx::array k = mx::reshape(qkv_parts[1], {B, S, cfg_.linear_num_key_heads, cfg_.linear_key_head_dim});
        mx::array v = mx::reshape(qkv_parts[2], {B, S, cfg_.linear_num_value_heads, cfg_.linear_value_head_dim});
        z = mx::reshape(z, {B, S, cfg_.linear_num_value_heads, cfg_.linear_value_head_dim});

        const float inv_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.linear_key_head_dim));
        // In the dtype of q/k, not float32. mlx-lm writes `(inv_scale**2) * rms_norm(q)`
        // with a Python float, which is weakly typed and leaves q in bf16; the obvious
        // C++ transcription, mx::array(inv_scale), is a strongly typed float32 scalar and
        // promotes instead. That promotion does not stay local -- q and k go float32 into
        // the delta kernel, y comes back float32, the gated norm returns float32, out_proj
        // emits float32, and `h + attn_out` makes the residual stream float32 from layer 1
        // to the end of the model. Every quantized matmul downstream then runs its float32
        // activation path against bf16 weights.
        //
        // Built in the target dtype rather than cast into it: mx::array(v, dtype) is the
        // same scalar as astype(mx::array(v), dtype) but is a constant, where the cast was
        // an AsType node in the graph. Sixty of them a step, per `lmp_diag graph`.
        const mx::array inv2 = mx::array(inv_scale * inv_scale, qkv.dtype());
        const mx::array inv1 = mx::array(inv_scale, qkv.dtype());
        // std::nullopt, not ones(): mlx-lm passes no weight here. A literal ones vector is
        // arithmetically the same, but it allocates and evaluates a fresh array on every
        // one of these calls (twice per layer, 30 linear layers per token) and takes
        // rms_norm's weighted path instead of its unweighted one.
        q = mx::multiply(inv2, mx::fast::rms_norm(q, std::nullopt, 1e-6f));
        k = mx::multiply(inv1, mx::fast::rms_norm(k, std::nullopt, 1e-6f));

        mx::array a_log = weights_.get(p + "A_log");
        mx::array dt_bias = weights_.get(p + "dt_bias");
        // deltakernel keeps the projections, the conv and the norms and removes only the
        // fused recurrence, to split "the custom Metal kernel" from "everything else in
        // this block". Removing the whole block (LMP_ABLATE=delta) cannot tell them apart.
        // inputs.dtype(), not float32. A float32 stand-in here re-promotes the residual
        // stream exactly the way the real bug did and costs 11.8 -> 32.8 ms/token, which
        // makes the ablation measure the promotion instead of the kernel. Kept as a
        // comment rather than a footnote because it is a live trap: any substitute value
        // spliced into this block has to carry the block's own dtype.
        mx::array out = mx::zeros({B, S, cfg_.linear_num_value_heads, cfg_.linear_value_head_dim},
                                  inputs.dtype());
        if (ablation() != Ablate::deltakernel) {
            auto [o, state] =
                lmp::model::mlxl::gated_delta_update(q, k, v, a, b, a_log, dt_bias, cache.delta_state);
            out = o;
            cache.delta_state = state;
        }
        cache.offset += S;

        mx::array norm_w = weights_.get(p + "norm.weight");
        mx::array gated = lmp::model::mlxl::precise_rms_norm_gated(
            out, z, norm_w, cfg_.rms_norm_eps, cfg_.uses_sigmoid_gdn_gate());
        mx::array flat = mx::reshape(gated, {B, S, value_dim});
        return weights_.linear(flat, p + "out_proj");
    }

    // 0 disables it entirely (the reference path). 8 is the only width worth having:
    // 4-bit KV is a visible quality loss on a model that spends its context on code, and
    // the bandwidth it saves over 8-bit is small once the per-group scales are counted.
    static int kv_quant_bits() {
        static const int b = [] {
            const char* v = std::getenv("LMP_KV_BITS");
            if (v == nullptr || *v == '\0') {
                return 0;
            }
            const int parsed = std::atoi(v);
            if (parsed != 0 && parsed != 4 && parsed != 8) {
                std::fprintf(stderr,
                             "warning: ignoring unsupported LMP_KV_BITS=%d (expected 0, 4, or 8)\n",
                             parsed);
                return 0;
            }
            return parsed;
        }();
        return b;
    }

    // Below this many tokens the fused bf16 SDPA wins and the KV term is not what decode
    // is spending its time on. Above it the cache read dominates. The default is where
    // the roofline arithmetic says the two cross on this machine, not a tuned constant --
    // re-derive it rather than nudging it if the model or the host changes.
    static int kv_quant_after() {
        static const int n = [] {
            const char* v = std::getenv("LMP_KV_QUANT_AFTER");
            return v == nullptr ? 8192 : std::atoi(v);
        }();
        return n;
    }

    mx::array forward_self_attn(const std::string& p, const mx::array& h, KVCache& cache,
                                QuantizedKVCache& qcache, int /*seq_len*/) {
        namespace ff = mx::fast;
        const int B = static_cast<int>(h.shape()[0]);
        const int L = static_cast<int>(h.shape()[1]);
        const int n_heads = cfg_.num_attention_heads;
        const int n_kv = cfg_.num_key_value_heads;
        const int head_dim = cfg_.head_dim;
        const int rotary_dim = static_cast<int>(head_dim * cfg_.partial_rotary_factor);

        mx::array q_out = weights_.linear(h, p + "q_proj");
        mx::array k = weights_.linear(h, p + "k_proj");
        mx::array v = weights_.linear(h, p + "v_proj");

        // q_proj emits [q_h0, g_h0, q_h1, g_h1, ...] per head — not [all_q, all_g].
        const mx::array q_heads = mx::reshape(q_out, {B, L, n_heads, head_dim * 2});
        const std::vector<mx::array> qg = mx::split(q_heads, 2, -1);
        mx::array queries = mx::reshape(qg[0], {B, L, n_heads * head_dim});
        mx::array gate = mx::reshape(qg[1], {B, L, n_heads * head_dim});

        queries = mx::transpose(
            mx::reshape(ff::rms_norm(
                            mx::reshape(queries, {B, L, n_heads, head_dim}),
                            weights_.get(p + "q_norm.weight"), cfg_.rms_norm_eps),
                        {B, L, n_heads, head_dim}),
            {0, 2, 1, 3});
        k = mx::transpose(
            mx::reshape(ff::rms_norm(
                            mx::reshape(k, {B, L, n_kv, head_dim}),
                            weights_.get(p + "k_norm.weight"), cfg_.rms_norm_eps),
                        {B, L, n_kv, head_dim}),
            {0, 2, 1, 3});
        v = mx::transpose(mx::reshape(v, {B, L, n_kv, head_dim}), {0, 2, 1, 3});

        const int offset = cache.offset;
        queries = ff::rope(queries, rotary_dim, false, cfg_.rope_theta, 1.0f, offset);
        k = ff::rope(k, rotary_dim, false, cfg_.rope_theta, 1.0f, offset);

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        // The conversion happens ONCE, on the first decode step of a long context, and
        // never during prefill. L == 1 is exactly the "prefill is behind us" signal: the
        // explicit [L, S] score matrix the quantized path builds is a loss against the
        // fused kernel's tiling at L = 2048 and a win at L = 1, so converting any earlier
        // would pay the cost in the phase that cannot use it.
        if (kv_quant_bits() > 0 && !qcache.active() && L == 1 &&
            cache.offset >= kv_quant_after()) {
            qcache.adopt_from(cache, /*gs=*/64, kv_quant_bits());
            // Once-per-session breadcrumb so Benchbot B1 cannot be a silent no-op:
            // adopt runs per full-attention layer; grep the line, not a per-layer flood.
            if (qcache.active()) {
                static std::atomic<bool> kv_quant_adopt_logged{false};
                bool expected = false;
                if (kv_quant_adopt_logged.compare_exchange_strong(expected, true)) {
                    std::fprintf(stderr, "kv_quant adopt bits=%d after=%d offset=%d gs=64\n",
                                 kv_quant_bits(), kv_quant_after(), cache.offset);
                    std::fflush(stderr);
                }
            }
            // Drop the bf16 copy. Keeping it would leave the cache costing 20 KB/token
            // AND 10.6 KB/token on a host where the KV budget is what decides how long a
            // run can get -- the bandwidth win would be real and the memory win lost.
            // `offset` deliberately survives: it is still the token count everything reads.
            cache.keys.reset();
            cache.values.reset();
        }

        mx::array attn = mx::zeros({1}, h.dtype());
        if (qcache.active()) {
            auto [qk, qv] = qcache.update_and_fetch(k, v);
            cache.offset = qcache.offset;
            attn = quantized_sdpa(queries, qk, qv, scale, /*causal=*/L > 1,
                                  qcache.group_size, qcache.bits);
        } else {
            auto [k_cat, v_cat] = cache.update_and_fetch(k, v);
            // A single query attends to the whole cache, so decode wants no mask at all.
            // Say that with mask_mode rather than an empty mask argument: the type of that
            // argument changed between MLX 0.29 and 0.31 (vector<array> -> optional<array>),
            // and naming it here is what made the build version-specific.
            attn = ff::scaled_dot_product_attention(
                queries, k_cat, v_cat, scale, (L > 1) ? "causal" : "");
        }
        attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, L, n_heads * head_dim});
        attn = mx::multiply(attn, mx::sigmoid(gate));
        return weights_.linear(attn, p + "o_proj");
    }
};

} // namespace lmp::model::mlxl

#endif // LMP_HAVE_MLX

#endif // LLM_MODELS_QWEN35_MOE_MODEL_HPP
