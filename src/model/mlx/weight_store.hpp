#ifndef LLM_MLX_WEIGHT_STORE_HPP
#define LLM_MLX_WEIGHT_STORE_HPP

#if LMP_HAVE_MLX

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <simdjson.h>

#include "src/model/mlx/safetensors_mmap.hpp"
#include "src/platform/fs.hpp"

#include "mlx/array.h"
#include "mlx/io.h"
#include "mlx/ops.h"
// mx::eval lives here. This header calls it and used to rely on some other include in
// the translation unit having pulled it in -- which held only because every existing
// includer reached weight_store.hpp through qwen35_moe_model.hpp. Included first, it
// failed to compile, and not with a missing-declaration error: `mx::eval(buf)` parses as
// a DECLARATION of `buf` with type `mx::eval`, so the diagnostic was "no type named
// 'eval'" plus a shadowing warning, several lines from the cause.
#include "mlx/transforms.h"

namespace lmp::model::mlxl {

namespace mx = mlx::core;

struct QuantWeight {
    mx::array weight;
    mx::array scales;
    std::optional<mx::array> biases;
    int group_size{64};
    int bits{4};
    std::string mode{"affine"};
};

struct QuantSpec {
    int group_size{64};
    int bits{4};
    std::string mode{"affine"};
};

class WeightStore {
public:
    bool load_directory(const std::string& model_dir,
                        const std::function<bool(std::string_view)>& skip_key = {}) {
        namespace fs = std::filesystem;
        weights_.clear();
        quant_specs_.clear();
        default_quant_ = QuantSpec{};
        load_quantization_config(model_dir);

        std::vector<fs::path> shard_paths;
        for (const auto& entry : fs::directory_iterator(model_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());

        for (const fs::path& shard_path : shard_paths) {
            if (!skip_key) {
                auto loaded = mx::load_safetensors(shard_path.string());
                for (auto& [key, tensor] : loaded.first) {
                    weights_.emplace(std::move(key), std::move(tensor));
                }
                continue;
            }
            SafetensorsMmap mm;
            std::string err;
            if (!mm.open(shard_path.string(), /*random_access=*/false, err)) {
                throw std::runtime_error(err);
            }
            std::size_t n_skip = 0;
            std::size_t n_keep = 0;
            for (const auto& [k, _] : mm.tensors()) {
                if (skip_key(k)) {
                    ++n_skip;
                } else {
                    ++n_keep;
                }
            }
            if (n_keep == 0) {
                continue; // Entire shard is offloaded (e.g. pure PLE n-gram shard).
            }
            if (n_skip == 0) {
                mm.close();
                auto loaded = mx::load_safetensors(shard_path.string());
                for (auto& [key, tensor] : loaded.first) {
                    weights_.emplace(std::move(key), std::move(tensor));
                }
                continue;
            }
            // Mixed shard: extract ONLY non-skipped tensors directly from mmap so huge
            // offloaded tensors (e.g. multi-GB PLE n-gram shards) never touch Metal RAM.
            std::vector<mx::array> kept_buf;
            kept_buf.reserve(n_keep);
            for (const auto& [k, meta] : mm.tensors()) {
                if (skip_key(k)) {
                    continue;
                }
                mx::array arr = array_from_mmap(mm, meta);
                kept_buf.push_back(arr);
                weights_.emplace(k, std::move(arr));
            }
            if (!kept_buf.empty()) {
                mx::eval(kept_buf);
            }
        }
        if (weights_.empty()) {
            return false;
        }
        std::vector<mx::array> eval_buf;
        eval_buf.reserve(weights_.size());
        for (auto& [_, v] : weights_) {
            eval_buf.push_back(v);
        }
        mx::eval(eval_buf);
        return true;
    }

    // Load an ADDITIONAL checkpoint into this store under `prefix`, keeping everything
    // already here. The MTP head ships as its own directory but has to share the target's
    // store: it carries no embedding table and no lm_head, and its one decoder layer is
    // addressed by the same forward_self_attn the target uses, which resolves weights by
    // key. Giving it a separate store would mean duplicating that path.
    //
    // Quantization falls through to this store's defaults (4-bit, group 64, affine),
    // which is what the MTP checkpoint's own config declares; lookup_quant still infers
    // per-tensor bits from shape where a tensor disagrees.
    bool load_directory_merged(const std::string& model_dir, const std::string& prefix) {
        namespace fs = std::filesystem;
        std::vector<mx::array> eval_buf;
        for (const auto& entry : fs::directory_iterator(model_dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".safetensors") {
                continue;
            }
            auto loaded = mx::load_safetensors(entry.path().string());
            for (auto& [key, tensor] : loaded.first) {
                eval_buf.push_back(tensor);
                weights_.emplace(prefix + key, std::move(tensor));
            }
        }
        if (eval_buf.empty()) {
            return false;
        }
        mx::eval(eval_buf);
        return true;
    }

    [[nodiscard]] bool has(const std::string& key) const {
        return weights_.find(key) != weights_.end();
    }

    [[nodiscard]] const mx::array& get(const std::string& key) const {
        const auto it = weights_.find(key);
        if (it == weights_.end()) {
            throw std::runtime_error("Missing weight: " + key);
        }
        return it->second;
    }

    [[nodiscard]] const mx::array* try_get(const std::string& key) const {
        const auto it = weights_.find(key);
        if (it == weights_.end()) {
            return nullptr;
        }
        return &it->second;
    }

    void set(std::string key, mx::array value) { weights_.insert_or_assign(std::move(key), std::move(value)); }

    void erase(const std::string& key) { weights_.erase(key); }

    void remap_quant_spec(const std::string& old_base, const std::string& new_base) {
        if (old_base == new_base) return;
        const auto it = quant_specs_.find(old_base);
        if (it != quant_specs_.end()) {
            QuantSpec spec = it->second;
            quant_specs_.erase(it);
            quant_specs_.insert_or_assign(new_base, std::move(spec));
        }
    }

    [[nodiscard]] std::unordered_map<std::string, QuantSpec>& mutable_quant_specs() {
        return quant_specs_;
    }

    [[nodiscard]] std::unordered_map<std::string, mx::array>& mutable_weights() { return weights_; }

    [[nodiscard]] const QuantSpec& default_quant() const noexcept { return default_quant_; }

    [[nodiscard]] std::string quant_label() const {
        return std::to_string(default_quant_.bits) + "bit_" + default_quant_.mode + "_g" +
               std::to_string(default_quant_.group_size);
    }

    [[nodiscard]] bool is_quantized(const std::string& base_key) const {
        return has(base_key + ".weight") && has(base_key + ".scales");
    }

    [[nodiscard]] QuantWeight quant(const std::string& base_key) const {
        const QuantSpec spec = lookup_quant(base_key);
        const mx::array& weight = get(base_key + ".weight");
        const mx::array& scales = get(base_key + ".scales");
        QuantWeight qw{
            .weight = weight,
            .scales = scales,
            .group_size = spec.group_size,
            .bits = spec.bits,
            .mode = spec.mode,
        };
        if (has(base_key + ".biases")) {
            qw.biases = get(base_key + ".biases");
        }
        return qw;
    }

    [[nodiscard]] mx::array linear(const mx::array& x, const std::string& base_key) const {
        if (is_quantized(base_key)) {
            const QuantWeight qw = quant(base_key);
            return mx::quantized_matmul(
                x, qw.weight, qw.scales, qw.biases, /*transpose=*/true,
                qw.group_size, qw.bits, qw.mode);
        }
        const mx::array& w = get(base_key + ".weight");
        return mx::matmul(x, mx::transpose(w, {1, 0}));
    }

    // Token embedding lookup — quantized checkpoints store affine-quantized rows
    // and must be gathered then dequantized (not matmul'd against token ids).
    [[nodiscard]] mx::array embed_lookup(const mx::array& ids, const std::string& base_key) const {
        if (is_quantized(base_key)) {
            const QuantWeight qw = quant(base_key);
            const mx::array w_rows = mx::take(qw.weight, ids, 0);
            const mx::array s_rows = mx::take(qw.scales, ids, 0);
            std::optional<mx::array> b_rows;
            if (qw.biases) {
                b_rows = mx::take(*qw.biases, ids, 0);
            }
            return mx::dequantize(w_rows, s_rows, b_rows, qw.group_size, qw.bits, qw.mode);
        }
        return mx::take(get(base_key + ".weight"), ids, 0);
    }

    // Tied lm_head projection from hidden states onto the embedding table.
    [[nodiscard]] mx::array tied_logits(const mx::array& h, const std::string& base_key) const {
        if (is_quantized(base_key)) {
            const QuantWeight qw = quant(base_key);
            return mx::quantized_matmul(
                h, qw.weight, qw.scales, qw.biases, /*transpose=*/true,
                qw.group_size, qw.bits, qw.mode);
        }
        const mx::array& w = get(base_key + ".weight");
        return mx::matmul(h, mx::transpose(w, {1, 0}));
    }

private:
    void load_quantization_config(const std::string& model_dir) {
        constexpr std::size_t kMaxConfigBytes = 4ULL * 1024ULL * 1024ULL;
        const lmp::platform::FileContents fc =
            lmp::platform::read_file_whole(model_dir + "/config.json", kMaxConfigBytes);
        if (!fc.ok()) {
            return;
        }
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        if (parser.parse(fc.bytes).get(root)) {
            return;
        }
        simdjson::dom::element quant;
        if (root["quantization"].get(quant)) {
            if (root["quantization_config"].get(quant)) {
                return;
            }
        }
        int64_t default_bits = default_quant_.bits;
        int64_t default_group = default_quant_.group_size;
        (void)quant["bits"].get_int64().get(default_bits);
        (void)quant["group_size"].get_int64().get(default_group);
        if (default_bits > 0 && default_bits <= 32) {
            default_quant_.bits = static_cast<int>(default_bits);
        }
        if (default_group > 0) {
            default_quant_.group_size = static_cast<int>(default_group);
        }
        std::string_view mode;
        if (!quant["mode"].get_string().get(mode)) {
            default_quant_.mode = std::string(mode);
        }
        simdjson::dom::object quant_obj;
        if (quant.get_object().get(quant_obj)) {
            return;
        }
        for (simdjson::dom::key_value_pair field : quant_obj) {
            const std::string key(field.key);
            if (key == "bits" || key == "group_size" || key == "mode") {
                continue;
            }
            simdjson::dom::object spec_obj;
            if (field.value.get_object().get(spec_obj)) {
                continue;
            }
            QuantSpec spec = default_quant_;
            int64_t bits = spec.bits;
            int64_t group = spec.group_size;
            (void)spec_obj["bits"].get_int64().get(bits);
            (void)spec_obj["group_size"].get_int64().get(group);
            if (bits > 0 && bits <= 32) {
                spec.bits = static_cast<int>(bits);
            }
            if (group > 0) {
                spec.group_size = static_cast<int>(group);
            }
            std::string_view m;
            if (!spec_obj["mode"].get_string().get(m)) {
                spec.mode = std::string(m);
            }
            quant_specs_.emplace(key, spec);
        }
    }

    static mx::array array_from_mmap(const SafetensorsMmap& mm, const StTensorMeta& meta) {
        const std::uint8_t* ptr = mm.tensor_bytes(meta);
        if (ptr == nullptr) {
            throw std::runtime_error("WeightStore: invalid mmap tensor slice");
        }
        mx::Shape shape;
        shape.reserve(meta.shape.size());
        std::size_t numel = 1;
        for (std::int64_t d : meta.shape) {
            shape.push_back(static_cast<int>(d));
            numel *= static_cast<std::size_t>(d);
        }
        auto copy_typed = [&]<typename T>(mx::Dtype dt) -> mx::array {
            std::vector<T> buf(numel);
            if (numel > 0) {
                std::memcpy(buf.data(), ptr, numel * sizeof(T));
            }
            return mx::array(buf.data(), shape, dt);
        };
        switch (meta.dtype) {
            case StDtype::Bool:
                return copy_typed.template operator()<std::uint8_t>(mx::bool_);
            case StDtype::U8:
                return copy_typed.template operator()<std::uint8_t>(mx::uint8);
            case StDtype::I8:
                return copy_typed.template operator()<std::int8_t>(mx::int8);
            case StDtype::U16:
                return copy_typed.template operator()<std::uint16_t>(mx::uint16);
            case StDtype::I16:
                return copy_typed.template operator()<std::int16_t>(mx::int16);
            case StDtype::U32:
                return copy_typed.template operator()<std::uint32_t>(mx::uint32);
            case StDtype::I32:
                return copy_typed.template operator()<std::int32_t>(mx::int32);
            case StDtype::U64:
                return copy_typed.template operator()<std::uint64_t>(mx::uint64);
            case StDtype::I64:
                return copy_typed.template operator()<std::int64_t>(mx::int64);
            case StDtype::F32:
                return copy_typed.template operator()<float>(mx::float32);
            case StDtype::BF16:
                return mx::view(copy_typed.template operator()<std::uint16_t>(mx::uint16),
                                mx::bfloat16);
            case StDtype::F16:
                return mx::view(copy_typed.template operator()<std::uint16_t>(mx::uint16),
                                mx::float16);
            case StDtype::F64:
            case StDtype::Unknown:
                break;
        }
        throw std::runtime_error("WeightStore: unsupported mmap safetensors dtype");
    }

    [[nodiscard]] QuantSpec lookup_quant(const std::string& base_key) const {
        const auto it = quant_specs_.find(base_key);
        if (it != quant_specs_.end()) {
            return it->second;
        }
        const mx::array& weight = get(base_key + ".weight");
        const mx::array& scales = get(base_key + ".scales");
        if (weight.ndim() == 0 || scales.ndim() == 0) {
            throw std::runtime_error("Quantized tensor has rank 0: " + base_key);
        }
        const int packed_cols = static_cast<int>(weight.shape().back());
        const int scale_cols = static_cast<int>(scales.shape().back());
        QuantSpec spec = default_quant_;
        if (scale_cols <= 0 || spec.group_size <= 0) {
            throw std::runtime_error("Invalid quantization shape/group_size for: " + base_key);
        }
        const std::int64_t denom =
            static_cast<std::int64_t>(scale_cols) * static_cast<std::int64_t>(spec.group_size);
        const std::int64_t bits = (static_cast<std::int64_t>(packed_cols) * 32LL) / denom;
        spec.bits = static_cast<int>(std::clamp<std::int64_t>(bits, 1LL, 32LL));
        return spec;
    }

    std::unordered_map<std::string, mx::array> weights_;
    std::unordered_map<std::string, QuantSpec> quant_specs_;
    QuantSpec default_quant_{};
};

} // namespace lmp::model::mlxl

#endif // LMP_HAVE_MLX

#endif // LLM_MLX_WEIGHT_STORE_HPP
