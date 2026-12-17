#ifndef LLM_MLX_SAFETENSORS_MMAP_HPP
#define LLM_MLX_SAFETENSORS_MMAP_HPP

// Read-only POSIX mmap reader for `.safetensors` files.
//
// Used in two places:
//   1. `NgramStore` keeps Qwen4's ~20.48B-parameter PLE n-gram tables mapped read-only
//      with `MADV_RANDOM` (never `mlock()`), gathering only the handful of rows needed
//      for the active tokens so 10-40 GB of lookup tables never touch wired Metal RAM.
//   2. `WeightStore` selectively extracts non-ngram tensors from mixed shards without
//      asking `mx::load_safetensors()` to materialize the multi-GB n-gram tables first.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <simdjson.h>

namespace lmp::model::mlxl {

enum class StDtype : std::uint8_t {
    Unknown = 0,
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
};

[[nodiscard]] inline StDtype parse_st_dtype(std::string_view s) noexcept {
    if (s == "BOOL") return StDtype::Bool;
    if (s == "U8") return StDtype::U8;
    if (s == "I8") return StDtype::I8;
    if (s == "U16") return StDtype::U16;
    if (s == "I16") return StDtype::I16;
    if (s == "U32") return StDtype::U32;
    if (s == "I32") return StDtype::I32;
    if (s == "U64") return StDtype::U64;
    if (s == "I64") return StDtype::I64;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "F32") return StDtype::F32;
    if (s == "F64") return StDtype::F64;
    return StDtype::Unknown;
}

[[nodiscard]] inline std::size_t st_dtype_bytes(StDtype d) noexcept {
    switch (d) {
        case StDtype::Bool:
        case StDtype::U8:
        case StDtype::I8:
            return 1;
        case StDtype::U16:
        case StDtype::I16:
        case StDtype::F16:
        case StDtype::BF16:
            return 2;
        case StDtype::U32:
        case StDtype::I32:
        case StDtype::F32:
            return 4;
        case StDtype::U64:
        case StDtype::I64:
        case StDtype::F64:
            return 8;
        case StDtype::Unknown:
            return 0;
    }
    return 0;
}

struct StTensorMeta {
    StDtype dtype = StDtype::Unknown;
    std::vector<std::int64_t> shape;
    std::uint64_t data_begin = 0; // relative to payload_offset
    std::uint64_t data_end = 0;   // relative to payload_offset

    [[nodiscard]] std::uint64_t nbytes() const noexcept { return data_end - data_begin; }
};

class SafetensorsMmap {
public:
    static constexpr std::uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;

    SafetensorsMmap() = default;
    ~SafetensorsMmap() { close(); }

    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;

    SafetensorsMmap(SafetensorsMmap&& other) noexcept
        : path_(std::move(other.path_)),
          data_(other.data_),
          file_size_(other.file_size_),
          payload_offset_(other.payload_offset_),
          tensors_(std::move(other.tensors_)) {
        other.data_ = nullptr;
        other.file_size_ = 0;
        other.payload_offset_ = 0;
    }

    SafetensorsMmap& operator=(SafetensorsMmap&& other) noexcept {
        if (this != &other) {
            close();
            path_ = std::move(other.path_);
            data_ = other.data_;
            file_size_ = other.file_size_;
            payload_offset_ = other.payload_offset_;
            tensors_ = std::move(other.tensors_);
            other.data_ = nullptr;
            other.file_size_ = 0;
            other.payload_offset_ = 0;
        }
        return *this;
    }

    bool open(const std::string& path, bool random_access, std::string& error) {
        close();
        error.clear();

        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            error = "safetensors: failed to open " + path;
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
            ::close(fd);
            error = "safetensors: invalid regular file " + path;
            return false;
        }
        const std::uint64_t fsize = static_cast<std::uint64_t>(st.st_size);
        if (fsize > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            ::close(fd);
            error = "safetensors: file too large to map " + path;
            return false;
        }

        void* mapped = ::mmap(nullptr, static_cast<std::size_t>(fsize), PROT_READ, MAP_PRIVATE,
                              fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            error = "safetensors: mmap failed for " + path;
            return false;
        }
        // Advisory only; never call mlock() so macOS treats pages as reclaimable page cache.
        (void)::madvise(mapped, static_cast<std::size_t>(fsize),
                        random_access ? MADV_RANDOM : MADV_SEQUENTIAL);

        path_ = path;
        data_ = static_cast<const std::uint8_t*>(mapped);
        file_size_ = static_cast<std::size_t>(fsize);

        std::uint64_t header_len = 0;
        std::memcpy(&header_len, data_, sizeof(header_len));
        if (header_len == 0 || header_len > kMaxHeaderBytes ||
            header_len > file_size_ - sizeof(header_len)) {
            close();
            error = "safetensors: invalid header length in " + path;
            return false;
        }
        payload_offset_ = sizeof(header_len) + static_cast<std::size_t>(header_len);
        const std::uint64_t payload_bytes =
            static_cast<std::uint64_t>(file_size_ - payload_offset_);

        simdjson::dom::parser parser;
        simdjson::dom::object hdr;
        std::string header_copy(reinterpret_cast<const char*>(data_ + sizeof(header_len)),
                                static_cast<std::size_t>(header_len));
        if (parser.parse(header_copy).get_object().get(hdr)) {
            close();
            error = "safetensors: malformed JSON header in " + path;
            return false;
        }

        for (simdjson::dom::key_value_pair field : hdr) {
            if (field.key == "__metadata__") {
                continue;
            }
            simdjson::dom::object entry;
            if (field.value.get_object().get(entry)) {
                close();
                error = "safetensors: non-object tensor metadata in " + path;
                return false;
            }
            std::string_view dt_str;
            if (entry["dtype"].get_string().get(dt_str)) {
                close();
                error = "safetensors: missing dtype for " + std::string(field.key);
                return false;
            }
            const StDtype dt = parse_st_dtype(dt_str);
            const std::size_t elem_bytes = st_dtype_bytes(dt);
            if (dt == StDtype::Unknown || elem_bytes == 0) {
                close();
                error = "safetensors: unsupported dtype " + std::string(dt_str) + " for " +
                        std::string(field.key);
                return false;
            }

            simdjson::dom::array shape_arr;
            if (entry["shape"].get_array().get(shape_arr)) {
                close();
                error = "safetensors: missing shape for " + std::string(field.key);
                return false;
            }
            StTensorMeta meta;
            meta.dtype = dt;
            std::uint64_t numel = 1;
            for (simdjson::dom::element dim_el : shape_arr) {
                std::int64_t d = 0;
                if (dim_el.get_int64().get(d) || d < 0) {
                    close();
                    error = "safetensors: invalid dim for " + std::string(field.key);
                    return false;
                }
                const std::uint64_t ud = static_cast<std::uint64_t>(d);
                if (ud != 0 && numel > std::numeric_limits<std::uint64_t>::max() / ud) {
                    close();
                    error = "safetensors: shape overflow for " + std::string(field.key);
                    return false;
                }
                numel *= ud;
                meta.shape.push_back(d);
            }
            if (numel > std::numeric_limits<std::uint64_t>::max() / elem_bytes) {
                close();
                error = "safetensors: byte-size overflow for " + std::string(field.key);
                return false;
            }
            const std::uint64_t expected_bytes = numel * elem_bytes;

            simdjson::dom::array off_arr;
            if (entry["data_offsets"].get_array().get(off_arr)) {
                close();
                error = "safetensors: missing data_offsets for " + std::string(field.key);
                return false;
            }
            std::vector<std::uint64_t> offs;
            for (simdjson::dom::element o_el : off_arr) {
                std::uint64_t o = 0;
                if (o_el.get_uint64().get(o)) {
                    close();
                    error = "safetensors: invalid data_offsets for " + std::string(field.key);
                    return false;
                }
                offs.push_back(o);
            }
            if (offs.size() != 2 || offs[0] > offs[1] || offs[1] > payload_bytes ||
                (offs[1] - offs[0]) != expected_bytes) {
                close();
                error = "safetensors: out-of-range or mismatched data_offsets for " +
                        std::string(field.key);
                return false;
            }
            meta.data_begin = offs[0];
            meta.data_end = offs[1];
            tensors_.emplace(std::string(field.key), std::move(meta));
        }
        return true;
    }

    void close() noexcept {
        if (data_ != nullptr && file_size_ > 0) {
            ::munmap(const_cast<std::uint8_t*>(data_), file_size_);
        }
        data_ = nullptr;
        file_size_ = 0;
        payload_offset_ = 0;
        path_.clear();
        tensors_.clear();
    }

    [[nodiscard]] bool is_open() const noexcept { return data_ != nullptr; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] const std::unordered_map<std::string, StTensorMeta>& tensors() const noexcept {
        return tensors_;
    }

    [[nodiscard]] const std::uint8_t* tensor_bytes(const StTensorMeta& meta) const noexcept {
        if (data_ == nullptr || meta.data_end > file_size_ - payload_offset_) {
            return nullptr;
        }
        return data_ + payload_offset_ + static_cast<std::size_t>(meta.data_begin);
    }

private:
    std::string path_;
    const std::uint8_t* data_ = nullptr;
    std::size_t file_size_ = 0;
    std::size_t payload_offset_ = 0;
    std::unordered_map<std::string, StTensorMeta> tensors_;
};

} // namespace lmp::model::mlxl

#endif // LLM_MLX_SAFETENSORS_MMAP_HPP
