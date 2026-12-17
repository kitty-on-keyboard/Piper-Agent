// Pure-CPU verification of Qwen4 PLE n-gram hashing and POSIX mmap safetensors storage.
// Runs in the gate (no GPU, no MLX, no checkpoint download) and under ASan/TSan/leaks.

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "src/model/mlx/ngram_store.hpp"
#include "src/model/mlx/qwen35_moe_config.hpp"
#include "src/model/mlx/safetensors_mmap.hpp"
#include "tests/check.hpp"

namespace fs = std::filesystem;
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

struct TensorBlob {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors(const fs::path& file, const std::vector<TensorBlob>& blobs) {
    std::string hdr = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < blobs.size(); ++i) {
        const auto& b = blobs[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < b.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(b.shape[d]);
        }
        const std::uint64_t end = offset + static_cast<std::uint64_t>(b.bytes.size());
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    hdr += "}";

    std::ofstream out(file, std::ios::binary);
    const std::uint64_t hlen = static_cast<std::uint64_t>(hdr.size());
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& b : blobs) {
        if (!b.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(b.bytes.data()),
                      static_cast<std::streamsize>(b.bytes.size()));
        }
    }
}

Qwen35MoeConfig make_toy_qwen4_config() {
    Qwen35MoeConfig cfg;
    cfg.model_type = "qwen4_moe_text";
    cfg.vocab_size = 1000;
    cfg.eos_token_id = 99;
    cfg.num_hidden_layers = 4;
    cfg.hidden_size = 32;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 8;
    cfg.ngram_size = 3;
    cfg.heads_per_ngram = 2;
    cfg.ngram_vocab_size_base = 100;
    cfg.ple_embed_dim = 16; // 4 heads * head_dim 4
    cfg.ple_conv_kernel_size = 4;
    cfg.ple_layer_ids = {2}; // 1-based -> layer_idx 1
    cfg.ngram_seed = 1234;
    return cfg;
}

} // namespace

TEST(ngram_hash_matches_reference_qwen4_35b_a3b_and_eos_reset) {
    // Exact production Qwen4-35B-A3B reference values from ml-explore/mlx-lm.
    const auto mults = ngram_hash::build_multipliers(248320, 3, 1234ULL, 0);
    REQUIRE(mults.size() == std::size_t{3});
    CHECK_EQ(mults[0], std::int64_t{23703573157769LL});
    CHECK_EQ(mults[1], std::int64_t{20109073645365LL});
    CHECK_EQ(mults[2], std::int64_t{8052911324071LL});

    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 1), std::int64_t{10000019});
    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 2), std::int64_t{10000079});
    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 3), std::int64_t{10000103});
    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 4), std::int64_t{10000121});
    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 15), std::int64_t{10000303});
    CHECK_EQ(ngram_hash::nth_prime_after(10000000 - 1, 16), std::int64_t{10000339});

    // Toy sequence crossing EOS (token 99): verify exact rows + chunked vs single-step parity.
    const Qwen35MoeConfig cfg = make_toy_qwen4_config();
    const auto spec = ngram_hash::build_layer_hash_spec(cfg, /*layer_idx=*/1, /*ple_idx=*/0);
    REQUIRE(spec.vocab_sizes.size() == std::size_t{4});
    CHECK_EQ(spec.vocab_sizes[0], std::int64_t{101});
    CHECK_EQ(spec.vocab_sizes[1], std::int64_t{103});
    CHECK_EQ(spec.vocab_sizes[2], std::int64_t{107});
    CHECK_EQ(spec.vocab_sizes[3], std::int64_t{109});

    const std::vector<std::int32_t> ids{10, 20, 99, 30, 40};
    std::vector<std::int32_t> prev_batch;
    std::vector<std::int64_t> rows_batch;
    ngram_hash::compute_rows(spec, ids.data(), ids.size(), prev_batch, rows_batch);

    const std::vector<std::int64_t> expected{
        2,  11, 52,  33,
        87, 26, 99,  15,
        21, 15, 101, 80,
        53, 68, 103, 3,
        7,  2,  54,  67,
    };
    REQUIRE(rows_batch.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK_EQ(rows_batch[i], expected[i]);
    }

    // Token-by-token streaming must produce identical rows and final prev_tokens.
    std::vector<std::int32_t> prev_step;
    std::vector<std::int64_t> rows_step;
    for (std::size_t t = 0; t < ids.size(); ++t) {
        std::vector<std::int64_t> one;
        ngram_hash::compute_rows(spec, &ids[t], 1, prev_step, one);
        rows_step.insert(rows_step.end(), one.begin(), one.end());
    }
    CHECK(rows_step == rows_batch);
    CHECK(prev_step == prev_batch);
}

TEST(ngram_store_maps_per_head_and_flat_shard_layouts_identically) {
    const Qwen35MoeConfig cfg = make_toy_qwen4_config();
    const auto spec = ngram_hash::build_layer_hash_spec(cfg, 1, 0);
    // Build deterministic float32 table [total_rows, head_dim] where entry (global_row, col)
    // equals global_row * 10 + col.
    const std::int64_t head_dim = spec.head_dim; // 4
    std::vector<float> full_table(static_cast<std::size_t>(spec.total_rows * head_dim));
    for (std::int64_t r = 0; r < spec.total_rows; ++r) {
        for (std::int64_t c = 0; c < head_dim; ++c) {
            full_table[static_cast<std::size_t>(r * head_dim + c)] =
                static_cast<float>(r * 10 + c);
        }
    }

    // 1. Per-head mlx-lm layout (`model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight`)
    TempDir per_head_dir("ngram_ph");
    {
        std::vector<TensorBlob> blobs;
        for (int h = 0; h < spec.ngram_heads; ++h) {
            const std::int64_t off = spec.offsets[static_cast<std::size_t>(h)];
            const std::int64_t sz = spec.vocab_sizes[static_cast<std::size_t>(h)];
            TensorBlob b;
            b.name = "model.layers.1.ple.ple_embedding.ngram_embedding." + std::to_string(h) +
                     ".weight";
            b.dtype = "F32";
            b.shape = {sz, head_dim};
            b.bytes.resize(static_cast<std::size_t>(sz * head_dim) * sizeof(float));
            std::memcpy(b.bytes.data(), &full_table[static_cast<std::size_t>(off * head_dim)],
                        b.bytes.size());
            blobs.push_back(std::move(b));
        }
        write_safetensors(per_head_dir.path / "model-00001-of-00001.safetensors", blobs);
    }

    // 2. Flat-shard mlx-vlm layout (`language_model.model...ngram_embedding.shards.{s}.weight`)
    // Split into 3 shards (150, 150, remaining 120) + hash constant verification tensors.
    TempDir flat_dir("ngram_fs");
    {
        const std::vector<std::int64_t> shard_rows{150, 150, spec.total_rows - 300};
        std::int64_t cursor = 0;
        for (std::size_t s = 0; s < shard_rows.size(); ++s) {
            TensorBlob b;
            b.name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards." +
                     std::to_string(s) + ".weight";
            b.dtype = "F32";
            b.shape = {shard_rows[s], head_dim};
            b.bytes.resize(static_cast<std::size_t>(shard_rows[s] * head_dim) * sizeof(float));
            std::memcpy(b.bytes.data(), &full_table[static_cast<std::size_t>(cursor * head_dim)],
                        b.bytes.size());
            std::vector<TensorBlob> blobs{std::move(b)};
            if (s == 0) {
                TensorBlob mc;
                mc.name = "language_model.model.layers.1.ple.ple_embedding.layer_multipliers";
                mc.dtype = "I64";
                mc.shape = {static_cast<std::int64_t>(spec.multipliers.size())};
                mc.bytes.resize(spec.multipliers.size() * sizeof(std::int64_t));
                std::memcpy(mc.bytes.data(), spec.multipliers.data(), mc.bytes.size());
                blobs.push_back(std::move(mc));
            }
            write_safetensors(
                flat_dir.path / ("model-0000" + std::to_string(s + 1) + "-of-00003.safetensors"),
                blobs);
            cursor += shard_rows[s];
        }
    }

    NgramStore ph_store;
    NgramStore fs_store;
    std::string err;
    REQUIRE(ph_store.load_directory(per_head_dir.path.string(), cfg, err));
    REQUIRE(fs_store.load_directory(flat_dir.path.string(), cfg, err));
    CHECK(ph_store.mapped_bytes() == fs_store.mapped_bytes());
    CHECK(ph_store.layer(1)->layout == NgramStore::Layout::PerHead);
    CHECK(fs_store.layer(1)->layout == NgramStore::Layout::FlatShards);

    // Every single (head, row) across shard boundaries must match identically.
    std::vector<std::uint8_t> w1, s1, b1, w2, s2, b2;
    for (int h = 0; h < spec.ngram_heads; ++h) {
        const std::int64_t sz = spec.vocab_sizes[static_cast<std::size_t>(h)];
        for (std::int64_t r : {std::int64_t{0}, sz / 2, sz - 1}) {
            REQUIRE(ph_store.read_row_raw(1, h, r, w1, s1, b1));
            REQUIRE(fs_store.read_row_raw(1, h, r, w2, s2, b2));
            CHECK(w1 == w2);
            float got[4]{};
            std::memcpy(got, w1.data(), sizeof(got));
            const std::int64_t gr = spec.offsets[static_cast<std::size_t>(h)] + r;
            CHECK(got[0] == static_cast<float>(gr * 10 + 0));
            CHECK(got[3] == static_cast<float>(gr * 10 + 3));
        }
    }
}

TEST(safetensors_mmap_rejects_corrupt_header_and_out_of_range_offsets) {
    TempDir dir("st_bad");
    const fs::path bad = dir.path / "bad.safetensors";
    {
        std::string hdr =
            R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,9999]}})";
        std::ofstream out(bad, std::ios::binary);
        const std::uint64_t hlen = static_cast<std::uint64_t>(hdr.size());
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const std::uint64_t pad = 0;
        out.write(reinterpret_cast<const char*>(&pad), sizeof(pad));
    }
    SafetensorsMmap mm;
    std::string err;
    CHECK(!mm.open(bad.string(), true, err));
    CHECK(!err.empty());
    CHECK(!mm.is_open());

    // Mismatched hash constant in checkpoint must refuse at NgramStore load.
    const Qwen35MoeConfig cfg = make_toy_qwen4_config();
    TempDir bad_const("ngram_bad_const");
    {
        TensorBlob mc;
        mc.name = "model.layers.1.ple.ple_embedding.layer_multipliers";
        mc.dtype = "I64";
        mc.shape = {3};
        const std::int64_t wrong[3] = {1, 2, 3};
        mc.bytes.resize(sizeof(wrong));
        std::memcpy(mc.bytes.data(), wrong, sizeof(wrong));
        write_safetensors(bad_const.path / "model.safetensors", {mc});
    }
    NgramStore store;
    CHECK(!store.load_directory(bad_const.path.string(), cfg, err));
    CHECK(err.find("hash constant") != std::string::npos);
}
