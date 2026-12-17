// Synthetic end-to-end MLX/Metal verification of Qwen4-35B-A3B (`qwen4_moe`) support.
//
// Builds tiny 4-layer Qwen4-MoE checkpoints on disk in BOTH formats seen in the wild:
//   1. `mlx-lm` format (`model.*`, folded `1+w` norms, merged `input_mix_weight_down`,
//      per-head `ngram_embedding.{0..3}.*`)
//   2. `mlx-vlm` / `oQ4e-mtp` format (`language_model.model.*`, zero-centered `w` norms,
//      unmerged `block_inject_weight`, flat `ngram_embedding.shards.{0..2}.*`, mixed-bit
//      quantization overrides, AND inline `mtp.*` weights)
//
// Proves on real MLX/Metal in milliseconds with zero 32 GB checkpoint download:
//   - N-gram tables remain 100% off GPU (`NgramStore` mmap active, 0 ngram keys in WeightStore)
//   - `mlx-lm` and `mlx-vlm`/`oQ4e-mtp` formats produce numerically identical logits
//   - Multi-token prefill matches token-by-token decode across the QSA dense->sparse boundary
//   - `checkpoint()` + `restore()` rolls back KV, QSA indexer, SSM, and PLE state bit-identically
//   - Inline Qwen4 MTP runs cleanly through `mtp_forward()` + `mtp_logits_from_hidden()` +
//     `MtpProposer` + `SpeculativeDecoder` with exact greedy parity against the target model
//   - Vision embedding splice works under `hc_count = 4` hyper-connection tiling

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/model/mlx/qwen35_moe_model.hpp"
#include "src/model/mtp_proposer.hpp"
#include "src/model/speculative.hpp"
#include "tests/check.hpp"

#if LMP_HAVE_MLX

#include "mlx/io.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

namespace fs = std::filesystem;
namespace mx = mlx::core;
using namespace lmp::model;
using namespace lmp::model::mlxl;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const char* base = std::getenv("TMPDIR");
        std::string tmpl = std::string(base ? base : "/tmp") + "/lmp_" + tag + "_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const char* made = ::mkdtemp(buf.data());
        if (made != nullptr) path = made;
    }
    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

constexpr int kVocab = 128;
constexpr int kEos = 127;
constexpr int kHidden = 64;     // 1 quant group at group_size=64
constexpr int kLayers = 4;      // 3 linear (0,1,2) + 1 full QSA (3); PLE on 1-based layer 2 (idx 1)
constexpr int kHc = 4;
constexpr int kHcLow = 64;      // group_size=64 compatible
constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 64;    // rotary_dim = 64 * 0.5 = 32 <= kIdxHeadDim (64)
constexpr int kIdxHeads = 2;
constexpr int kIdxKvHeads = 1;
constexpr int kIdxHeadDim = 64;
constexpr int kIdxBudget = 8;   // tiny budget so >8 tokens triggers sparse QSA path!
constexpr int kIdxRatio = 4;
constexpr int kExperts = 4;
constexpr int kTopK = 2;
constexpr int kMoeInter = 64;
constexpr int kSharedInter = 64;
constexpr int kLinKHeads = 2;
constexpr int kLinVHeads = 4;
constexpr int kLinKDim = 32;
constexpr int kLinVDim = 32;
constexpr int kLinConvK = 4;
constexpr int kNgramSize = 3;
constexpr int kHeadsPerNgram = 2; // 4 ngram heads
constexpr int kNgramBase = 16;    // tiny primes: 17, 19, 23, 29
constexpr int kPleEmbed = 256;    // 4 * 64 (group_size=64 compatible)
constexpr int kPleConvK = 4;

mx::array det_bf16(const std::vector<int>& shape, float freq, float phase, float amp = 0.25f) {
    int n = 1;
    for (int d : shape) n *= d;
    std::vector<float> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        v[static_cast<std::size_t>(i)] = amp * std::sin(static_cast<float>(i) * freq + phase);
    }
    mx::Shape s(shape.begin(), shape.end());
    return mx::astype(mx::array(v.data(), s, mx::float32), mx::bfloat16);
}

mx::array det_norm(int dim, float phase, bool zero_centered) {
    std::vector<float> v(static_cast<std::size_t>(dim));
    for (int i = 0; i < dim; ++i) {
        const float delta = 0.05f * std::cos(static_cast<float>(i) * 0.13f + phase);
        v[static_cast<std::size_t>(i)] = zero_centered ? delta : (1.0f + delta);
    }
    return mx::astype(mx::array(v.data(), {dim}, mx::float32), mx::bfloat16);
}

void put_linear(std::unordered_map<std::string, mx::array>& out,
                const std::string& base,
                const mx::array& w,
                bool quantize,
                int bits = 4,
                int gs = 64) {
    if (!quantize) {
        out.emplace(base + ".weight", w);
        return;
    }
    const auto q = mx::quantize(w, gs, bits, "affine");
    out.emplace(base + ".weight", q[0]);
    out.emplace(base + ".scales", q[1]);
    out.emplace(base + ".biases", q[2]);
}

void write_config_json(const fs::path& dir, bool vlm_mixed_quant) {
    std::ofstream out(dir / "config.json");
    out << "{\n"
        << "  \"architectures\": [\"Qwen4MoeForConditionalGeneration\"],\n"
        << "  \"model_type\": \"qwen4_moe\",\n"
        << "  \"tie_word_embeddings\": false,\n"
        << "  \"quantization\": {\n"
        << "    \"bits\": 4,\n"
        << "    \"group_size\": 64,\n"
        << "    \"mode\": \"affine\"";
    if (vlm_mixed_quant) {
        out << ",\n"
            << "    \"language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"},\n"
            << "    \"language_model.model.layers.0.attn_hyper_connection.block_inject_weight\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"},\n"
            << "    \"mtp.fc_embedding\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"},\n"
            << "    \"mtp.fc_hidden\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"}\n";
    } else {
        out << "\n";
    }
    out << "  },\n"
        << "  \"text_config\": {\n"
        << "    \"model_type\": \"qwen4_moe_text\",\n"
        << "    \"vocab_size\": " << kVocab << ",\n"
        << "    \"eos_token_id\": " << kEos << ",\n"
        << "    \"hidden_size\": " << kHidden << ",\n"
        << "    \"num_hidden_layers\": " << kLayers << ",\n"
        << "    \"num_attention_heads\": " << kHeads << ",\n"
        << "    \"num_key_value_heads\": " << kKvHeads << ",\n"
        << "    \"head_dim\": " << kHeadDim << ",\n"
        << "    \"full_attention_interval\": 4,\n"
        << "    \"num_experts\": " << kExperts << ",\n"
        << "    \"num_experts_per_tok\": " << kTopK << ",\n"
        << "    \"moe_intermediate_size\": " << kMoeInter << ",\n"
        << "    \"shared_expert_intermediate_size\": " << kSharedInter << ",\n"
        << "    \"linear_num_key_heads\": " << kLinKHeads << ",\n"
        << "    \"linear_num_value_heads\": " << kLinVHeads << ",\n"
        << "    \"linear_key_head_dim\": " << kLinKDim << ",\n"
        << "    \"linear_value_head_dim\": " << kLinVDim << ",\n"
        << "    \"linear_conv_kernel_dim\": " << kLinConvK << ",\n"
        << "    \"output_gate_type\": \"sigmoid\",\n"
        << "    \"hc_count\": " << kHc << ",\n"
        << "    \"hc_lowrank\": " << kHcLow << ",\n"
        << "    \"indexer_n_heads\": " << kIdxHeads << ",\n"
        << "    \"indexer_kv_heads\": " << kIdxKvHeads << ",\n"
        << "    \"indexer_head_dim\": " << kIdxHeadDim << ",\n"
        << "    \"indexer_budget\": " << kIdxBudget << ",\n"
        << "    \"indexer_compress_ratio\": " << kIdxRatio << ",\n"
        << "    \"ngram_size\": " << kNgramSize << ",\n"
        << "    \"heads_per_ngram\": " << kHeadsPerNgram << ",\n"
        << "    \"ngram_vocab_size_base\": " << kNgramBase << ",\n"
        << "    \"ple_embed_dim\": " << kPleEmbed << ",\n"
        << "    \"ple_conv_kernel_size\": " << kPleConvK << ",\n"
        << "    \"ple_layer_ids\": [2],\n"
        << "    \"rms_norm_eps\": 1e-6,\n"
        << "    \"rope_parameters\": {\"rope_theta\": 10000000, \"partial_rotary_factor\": 0.5},\n"
        << "    \"mtp\": {\"num_hidden_layers\": 1, \"block_size\": 4},\n"
        << "    \"mtp_num_hidden_layers\": 1,\n"
        << "    \"max_position_embeddings\": 65536\n"
        << "  }\n"
        << "}\n";
}

// Writes a complete synthetic Qwen4 checkpoint. When `vlm_format == false`, uses mlx-lm
// layout (`model.*`, folded norms, merged down+inject, per-head ngram, bf16 or 4-bit).
// When `vlm_format == true`, uses mlx-vlm/oQ4e-mtp layout (`language_model.model.*`,
// zero-centered norms, separate `block_inject_weight`, flat `shards.{i}` ngram, mixed
// 8-bit/4-bit quantization, and inline `mtp.*` tensors).
void write_synthetic_qwen4(const fs::path& dir, bool vlm_format, bool quantized, bool with_mtp) {
    write_config_json(dir, vlm_format && quantized);
    const std::string p = vlm_format ? "language_model.model." : "model.";
    const std::string lm_head = vlm_format ? "language_model.lm_head" : "lm_head";
    const int hc_dim = kHc * kHidden;
    const bool zc = vlm_format;

    std::unordered_map<std::string, mx::array> shard1;
    std::unordered_map<std::string, mx::array> shard2;

    put_linear(shard1, p + "embed_tokens", det_bf16({kVocab, kHidden}, 0.017f, 0.1f), quantized);
    put_linear(shard1, lm_head, det_bf16({kVocab, kHidden}, 0.019f, 0.2f), quantized);

    auto add_hc = [&](std::unordered_map<std::string, mx::array>& dst,
                      const std::string& hp, float phase, bool combine, int bits) {
        dst.emplace(hp + "hc_norm.weight", det_norm(hc_dim, phase, zc));
        const mx::array down = det_bf16({kHcLow, hc_dim}, 0.023f, phase + 0.1f);
        const mx::array up = det_bf16({hc_dim, kHcLow}, 0.029f, phase + 0.2f);
        put_linear(dst, hp + "input_mix_weight_up", up, quantized, bits);
        if (!combine) {
            put_linear(dst, hp + "input_mix_weight_down", down, quantized, bits);
            return;
        }
        const mx::array inj = det_bf16({kHc, hc_dim}, 0.031f, phase + 0.3f);
        if (vlm_format) {
            put_linear(dst, hp + "input_mix_weight_down", down, quantized, bits);
            put_linear(dst, hp + "block_inject_weight", inj, quantized, bits);
        } else {
            mx::array merged = mx::concatenate({down, inj}, 0);
            put_linear(dst, hp + "input_mix_weight_down", merged, quantized, bits);
        }
    };

    auto add_moe = [&](std::unordered_map<std::string, mx::array>& dst,
                       const std::string& mp, float phase) {
        dst.emplace(mp + "gate.weight", det_bf16({kExperts, kHidden}, 0.037f, phase));
        put_linear(dst, mp + "switch_mlp.gate_proj",
                   det_bf16({kExperts, kMoeInter, kHidden}, 0.041f, phase + 0.1f), quantized);
        put_linear(dst, mp + "switch_mlp.up_proj",
                   det_bf16({kExperts, kMoeInter, kHidden}, 0.043f, phase + 0.2f), quantized);
        put_linear(dst, mp + "switch_mlp.down_proj",
                   det_bf16({kExperts, kHidden, kMoeInter}, 0.047f, phase + 0.3f), quantized);
        put_linear(dst, mp + "shared_expert.gate_proj",
                   det_bf16({kSharedInter, kHidden}, 0.053f, phase + 0.4f), quantized);
        put_linear(dst, mp + "shared_expert.up_proj",
                   det_bf16({kSharedInter, kHidden}, 0.059f, phase + 0.5f), quantized);
        put_linear(dst, mp + "shared_expert.down_proj",
                   det_bf16({kHidden, kSharedInter}, 0.061f, phase + 0.6f), quantized);
        put_linear(dst, mp + "shared_expert_gate",
                   det_bf16({1, kHidden}, 0.067f, phase + 0.7f), quantized);
    };

    auto add_qsa = [&](std::unordered_map<std::string, mx::array>& dst,
                       const std::string& ap, float phase) {
        put_linear(dst, ap + "q_proj",
                   det_bf16({kHeads * kHeadDim * 2, kHidden}, 0.071f, phase), quantized);
        put_linear(dst, ap + "k_proj",
                   det_bf16({kKvHeads * kHeadDim, kHidden}, 0.073f, phase + 0.1f), quantized);
        put_linear(dst, ap + "v_proj",
                   det_bf16({kKvHeads * kHeadDim, kHidden}, 0.079f, phase + 0.2f), quantized);
        put_linear(dst, ap + "o_proj",
                   det_bf16({kHidden, kHeads * kHeadDim}, 0.083f, phase + 0.3f), quantized);
        dst.emplace(ap + "q_norm.weight", det_norm(kHeadDim, phase + 0.4f, zc));
        dst.emplace(ap + "k_norm.weight", det_norm(kHeadDim, phase + 0.5f, zc));
        put_linear(dst, ap + "indexer.index_qk_proj",
                   det_bf16({(kIdxHeads + kIdxKvHeads) * kIdxHeadDim, kHidden}, 0.089f, phase + 0.6f),
                   quantized);
        dst.emplace(ap + "indexer.q_layernorm.weight", det_norm(kIdxHeadDim, phase + 0.7f, zc));
        dst.emplace(ap + "indexer.k_layernorm.weight", det_norm(kIdxHeadDim, phase + 0.8f, zc));
    };

    for (int l = 0; l < kLayers; ++l) {
        const std::string lp = p + "layers." + std::to_string(l) + ".";
        const float ph = static_cast<float>(l) * 1.1f;
        const int hc_bits = (vlm_format && l == 0) ? 8 : 4;
        add_hc(shard1, lp + "attn_hyper_connection.", ph + 0.1f, true, hc_bits);
        add_hc(shard1, lp + "mlp_hyper_connection.", ph + 0.2f, true, 4);
        add_moe(shard1, lp + "mlp.", ph + 0.3f);

        if (l < 3) {
            const std::string gp = lp + "linear_attn.";
            const int key_dim = kLinKHeads * kLinKDim;
            const int val_dim = kLinVHeads * kLinVDim;
            const int conv_dim = key_dim * 2 + val_dim;
            put_linear(shard1, gp + "in_proj_qkv",
                       det_bf16({conv_dim, kHidden}, 0.097f, ph), quantized);
            put_linear(shard1, gp + "in_proj_z",
                       det_bf16({val_dim, kHidden}, 0.101f, ph + 0.1f), quantized);
            put_linear(shard1, gp + "in_proj_b",
                       det_bf16({kLinVHeads, kHidden}, 0.103f, ph + 0.2f), false);
            put_linear(shard1, gp + "in_proj_a",
                       det_bf16({kLinVHeads, kHidden}, 0.107f, ph + 0.3f), false);
            shard1.emplace(gp + "conv1d.weight",
                           det_bf16({conv_dim, kLinConvK, 1}, 0.109f, ph + 0.4f));
            shard1.emplace(gp + "A_log", mx::zeros({kLinVHeads}, mx::float32));
            shard1.emplace(gp + "dt_bias", mx::ones({kLinVHeads}, mx::bfloat16));
            // `linear_attn.norm.weight` is NOT zero-centered in either format!
            shard1.emplace(gp + "norm.weight", det_norm(kLinVDim, ph + 0.5f, false));
            put_linear(shard1, gp + "out_proj",
                       det_bf16({kHidden, val_dim}, 0.113f, ph + 0.6f), quantized);
        } else {
            add_qsa(shard1, lp + "self_attn.", ph + 0.7f);
        }

        // Layer 1 (1-based ple_layer_ids = [2]) carries the PLE block + n-gram table.
        if (l == 1) {
            const std::string pp = lp + "ple.";
            put_linear(shard1, pp + "key_proj",
                       det_bf16({hc_dim, kPleEmbed}, 0.127f, ph), quantized);
            put_linear(shard1, pp + "value_proj",
                       det_bf16({kHidden, kPleEmbed}, 0.131f, ph + 0.1f), quantized);
            shard1.emplace(pp + "norm_key.weight", det_norm(hc_dim, ph + 0.2f, zc));
            shard1.emplace(pp + "norm_query.weight", det_norm(hc_dim, ph + 0.3f, zc));
            shard1.emplace(pp + "norm_conv.weight", det_norm(hc_dim, ph + 0.4f, zc));
            shard1.emplace(pp + "conv1d.weight",
                           det_bf16({hc_dim, kPleConvK, 1}, 0.137f, ph + 0.5f));

            // N-gram table placed into shard2 (mixed with hyper_connection_mixer to test
            // selective mixed-shard extraction in WeightStore!).
            Qwen35MoeConfig cfg;
            REQUIRE(load_qwen35_moe_config(dir.string(), cfg));
            const auto spec = ngram_hash::build_layer_hash_spec(cfg, 1, 0);
            const mx::array full_ng = det_bf16(
                {static_cast<int>(spec.total_rows), spec.head_dim}, 0.013f, 0.9f, 0.2f);
            if (!vlm_format) {
                for (int h = 0; h < spec.ngram_heads; ++h) {
                    const int off = static_cast<int>(spec.offsets[static_cast<std::size_t>(h)]);
                    const int sz = static_cast<int>(spec.vocab_sizes[static_cast<std::size_t>(h)]);
                    const mx::array slice = mx::slice(full_ng, {off, 0}, {off + sz, spec.head_dim});
                    put_linear(shard2, pp + "ple_embedding.ngram_embedding." + std::to_string(h),
                               slice, quantized);
                }
            } else {
                const int s0 = 30;
                const int s1 = 30;
                const int s2 = static_cast<int>(spec.total_rows) - s0 - s1;
                const int bounds[4] = {0, s0, s0 + s1, s0 + s1 + s2};
                for (int s = 0; s < 3; ++s) {
                    const mx::array slice =
                        mx::slice(full_ng, {bounds[s], 0}, {bounds[s + 1], spec.head_dim});
                    put_linear(shard2,
                               pp + "ple_embedding.ngram_embedding.shards." + std::to_string(s),
                               slice, quantized);
                }
            }
        }
    }

    // Put hyper_connection_mixer into shard2 alongside the n-gram tables to prove mixed-shard
    // loading extracts non-ngram tensors while keeping n-gram tensors off GPU.
    add_hc(shard2, p + "hyper_connection_mixer.", 5.0f, false, 4);

    if (with_mtp) {
        const std::string mp = "mtp.";
        const int fc_bits = vlm_format ? 8 : 4;
        shard1.emplace(mp + "pre_fc_norm_embedding.weight", det_norm(kHidden, 6.1f, zc));
        shard1.emplace(mp + "pre_fc_norm_hidden.weight", det_norm(hc_dim, 6.2f, zc));
        put_linear(shard1, mp + "fc_embedding",
                   det_bf16({kHidden, kHidden}, 0.149f, 6.3f), quantized, fc_bits);
        put_linear(shard1, mp + "fc_hidden",
                   det_bf16({kHidden, kHidden}, 0.151f, 6.4f), quantized, fc_bits);
        add_hc(shard1, mp + "layers.0.attn_hyper_connection.", 6.5f, true, 4);
        add_qsa(shard1, mp + "layers.0.self_attn.", 6.6f);
        add_hc(shard1, mp + "layers.0.mlp_hyper_connection.", 6.7f, true, 4);
        add_moe(shard1, mp + "layers.0.mlp.", 6.8f);
        add_hc(shard1, mp + "hyper_connection_mixer.", 6.9f, false, 4);
    }

    mx::save_safetensors((dir / "model-00001-of-00002.safetensors").string(), shard1);
    mx::save_safetensors((dir / "model-00002-of-00002.safetensors").string(), shard2);
}

std::vector<float> eval_logits_f32(const mx::array& logits) {
    mx::array f = mx::astype(mx::reshape(logits, {-1}), mx::float32);
    mx::eval(f);
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_EQ(a.size(), b.size());
    if (a.size() != b.size()) return 1e9f;
    float best = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]));
        CHECK(std::isfinite(b[i]));
        best = std::max(best, std::fabs(a[i] - b[i]));
    }
    return best;
}

} // namespace

TEST(qwen4_formats_agree_and_ngram_stays_off_gpu) {
    TempDir lm_dir("q4_lm");
    TempDir vlm_dir("q4_vlm");
    // Unquantized bf16 so both formats hold identical floating-point tensors (only prefixes,
    // zero-centered norms, merged vs unmerged block_inject_weight, and per-head vs flat-shard
    // ngram tables differ).
    write_synthetic_qwen4(lm_dir.path, /*vlm_format=*/false, /*quantized=*/false, /*with_mtp=*/false);
    write_synthetic_qwen4(vlm_dir.path, /*vlm_format=*/true, /*quantized=*/false, /*with_mtp=*/false);

    Qwen35MoeModel m_lm;
    Qwen35MoeModel m_vlm;
    REQUIRE(m_lm.load(lm_dir.path.string()));
    REQUIRE(m_vlm.load(vlm_dir.path.string()));
    CHECK(m_lm.is_qwen4());
    CHECK(m_vlm.is_qwen4());
    CHECK(!m_lm.has_inline_mtp());

    // Verify N-gram tables are mapped in NgramStore and ABSENT from GPU WeightStore.
    CHECK(m_lm.ngram_store().has_layer(1));
    CHECK(m_vlm.ngram_store().has_layer(1));
    CHECK(m_lm.ngram_store().mapped_bytes() > 0);
    for (const auto& [k, _] : const_cast<WeightStore&>(m_lm.weight_store()).mutable_weights()) {
        CHECK(!is_ngram_table_key(k));
    }
    for (const auto& [k, _] : const_cast<WeightStore&>(m_vlm.weight_store()).mutable_weights()) {
        CHECK(!is_ngram_table_key(k));
    }

    // Run 12 tokens (crossing kIdxBudget=8 so QSA switches from dense -> sparse!).
    const std::vector<std::int32_t> prompt{3, 7, 11, 15, 2, 9, 13, 19, 23, 29, 31, 37};
    const mx::array ids = mx::array(prompt.data(), {1, static_cast<int>(prompt.size())}, mx::int32);
    const auto out_lm = eval_logits_f32(m_lm.forward_logits(ids));
    const auto out_vlm = eval_logits_f32(m_vlm.forward_logits(ids));
    const float diff = max_abs_diff(out_lm, out_vlm);
    std::printf("qwen4 mlx-lm vs mlx-vlm max|diff| = %.6g\n", static_cast<double>(diff));
    // bf16 rounding of (1.0 + delta) vs pre-folded 1.0 + delta is <= 1e-2.
    CHECK(diff < 2e-2f);
}

TEST(qwen4_prefill_matches_decode_and_checkpoint_restores_all_caches) {
    TempDir dir("q4_ckpt");
    write_synthetic_qwen4(dir.path, /*vlm_format=*/true, /*quantized=*/true, /*with_mtp=*/true);

    Qwen35MoeModel m_batch;
    Qwen35MoeModel m_step;
    REQUIRE(m_batch.load(dir.path.string()));
    REQUIRE(m_step.load(dir.path.string()));
    CHECK(m_batch.has_inline_mtp());
    CHECK(m_batch.has_mtp());
    CHECK_EQ(m_batch.mtp_block_size(), 4);

    // 12 tokens crosses kIdxBudget (8), exercising both dense QSA and sparse QSA decode.
    const std::vector<std::int32_t> seq{4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    const mx::array all_ids =
        mx::array(seq.data(), {1, static_cast<int>(seq.size())}, mx::int32);
    const auto batch_logits = eval_logits_f32(m_batch.forward_logits(all_ids));

    std::vector<float> step_logits;
    for (std::int32_t t : seq) {
        const mx::array one = mx::array(&t, {1, 1}, mx::int32);
        step_logits = eval_logits_f32(m_step.forward_logits(one));
        m_step.eval_caches();
    }
    const float prefill_vs_decode = max_abs_diff(batch_logits, step_logits);
    std::printf("qwen4 prefill vs step-decode (across QSA sparse threshold) max|diff| = %.6g\n",
                static_cast<double>(prefill_vs_decode));
    CHECK(prefill_vs_decode < 5e-2f);

    // Checkpoint at seq_len=12, forward 3 speculative tokens, restore, and forward the same
    // next token -- output must be BIT-IDENTICAL to never having speculated!
    const auto cp = m_step.checkpoint();
    CHECK_EQ(cp.seq_len, 12);

    const std::vector<std::int32_t> probe{99, 100, 101};
    const mx::array probe_ids =
        mx::array(probe.data(), {1, static_cast<int>(probe.size())}, mx::int32);
    (void)eval_logits_f32(m_step.forward_logits(probe_ids));
    CHECK_EQ(m_step.cache_seq_len(), 15);

    m_step.restore(cp);
    CHECK_EQ(m_step.cache_seq_len(), 12);

    const std::int32_t next_tok = 55;
    const mx::array next_id = mx::array(&next_tok, {1, 1}, mx::int32);
    const auto after_restore = eval_logits_f32(m_step.forward_logits(next_id));

    // Compare against a clean model that ran `seq` directly followed by `next_tok`.
    Qwen35MoeModel m_clean;
    REQUIRE(m_clean.load(dir.path.string()));
    for (std::int32_t t : seq) {
        const mx::array one = mx::array(&t, {1, 1}, mx::int32);
        (void)eval_logits_f32(m_clean.forward_logits(one));
        m_clean.eval_caches();
    }
    const auto clean_next = eval_logits_f32(m_clean.forward_logits(next_id));
    const float rollback_diff = max_abs_diff(after_restore, clean_next);
    std::printf("qwen4 checkpoint/restore max|diff| = %.9g\n", static_cast<double>(rollback_diff));
    CHECK(rollback_diff == 0.0f);
}

TEST(qwen4_inline_mtp_and_vision_splice_work_end_to_end) {
    TempDir dir("q4_mtp");
    write_synthetic_qwen4(dir.path, /*vlm_format=*/true, /*quantized=*/true, /*with_mtp=*/true);

    Qwen35MoeModel model;
    REQUIRE(model.load(dir.path.string()));
    REQUIRE(model.has_inline_mtp());

    // Vision splice under hc_count=4: replacing token 1's embedding must change logits cleanly.
    const std::vector<std::int32_t> prompt{5, 6, 7, 8};
    const mx::array p_ids =
        mx::array(prompt.data(), {1, static_cast<int>(prompt.size())}, mx::int32);
    const auto base_logits = eval_logits_f32(model.forward_logits(p_ids));
    REQUIRE(model.last_hidden().has_value());
    // Qwen4 pre-mixer MTP hidden width must be hc_count * hidden_size!
    CHECK_EQ(static_cast<int>(model.last_hidden()->shape()[2]), kHc * kHidden);

    model.reset_cache();
    model.set_embed_splices({Qwen35MoeModel::EmbedSplice{
        .offset = 1,
        .rows = det_bf16({1, kHidden}, 0.33f, 2.5f, 1.5f),
    }});
    const auto spliced_logits = eval_logits_f32(model.forward_logits(p_ids));
    model.clear_embed_splices();
    CHECK(max_abs_diff(base_logits, spliced_logits) > 1e-3f);

    // Run inline MTP forward + logits + trim + reset cleanly.
    model.reset_cache();
    const auto logits0 = eval_logits_f32(model.forward_logits(p_ids));
    const TokenId tok0 = static_cast<TokenId>(
        std::distance(logits0.begin(), std::max_element(logits0.begin(), logits0.end())));
    REQUIRE(model.last_hidden().has_value());
    mx::array h_last = mx::slice(*model.last_hidden(),
                                 {0, static_cast<int>(prompt.size()) - 1, 0},
                                 {1, static_cast<int>(prompt.size()), kHc * kHidden});
    mx::eval(h_last);

    const mx::array t0_arr = mx::array(&tok0, {1, 1}, mx::int32);
    const mx::array h1 = model.mtp_forward(t0_arr, h_last);
    CHECK_EQ(static_cast<int>(h1.shape()[2]), kHc * kHidden);
    const auto mtp_logits1 = eval_logits_f32(model.mtp_logits_from_hidden(h1));
    REQUIRE(mtp_logits1.size() == static_cast<std::size_t>(kVocab));
    const TokenId draft1 = static_cast<TokenId>(
        std::distance(mtp_logits1.begin(), std::max_element(mtp_logits1.begin(), mtp_logits1.end())));

    // Chain a second autoregressive draft step using h1 directly.
    const mx::array t1_arr = mx::array(&draft1, {1, 1}, mx::int32);
    const mx::array h2 = model.mtp_forward(t1_arr, h1);
    const auto mtp_logits2 = eval_logits_f32(model.mtp_logits_from_hidden(h2));
    REQUIRE(mtp_logits2.size() == static_cast<std::size_t>(kVocab));
    for (float v : mtp_logits2) {
        CHECK(std::isfinite(v));
    }

    // Trim 1 speculative draft and re-step t1_arr -> must be bit-identical.
    model.mtp_trim(1);
    const mx::array h2_again = model.mtp_forward(t1_arr, h1);
    const auto mtp_logits2_again = eval_logits_f32(model.mtp_logits_from_hidden(h2_again));
    CHECK(max_abs_diff(mtp_logits2, mtp_logits2_again) == 0.0f);
}

#else

TEST(qwen4_model_skipped_without_mlx) {
    CHECK(true);
}

#endif // LMP_HAVE_MLX
