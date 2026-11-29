#pragma once

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kokoro_hip {

constexpr uint32_t KHIP_DTYPE_FP32 = 0;
constexpr uint32_t KHIP_DTYPE_FP16 = 1;
constexpr uint32_t KHIP_DTYPE_INT32 = 2;

struct KhipTensorMeta {
    std::string name;
    uint32_t dtype = 0;
    uint32_t ndim = 0;
    uint32_t shape[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    uint64_t nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};

class KhipFile {
public:
    KhipFile() = default;
    ~KhipFile() { close(); }

    KhipFile(const KhipFile&) = delete;
    KhipFile& operator=(const KhipFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open .khip file: " + path);
        }
        struct stat st {};
        if (fstat(fd_, &st) != 0) {
            close();
            throw std::runtime_error("Failed to stat .khip file: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        data_ = static_cast<const uint8_t*>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            close();
            throw std::runtime_error("Failed to mmap .khip file: " + path);
        }
        if (size_ < 16 || std::memcmp(data_, "KHIP", 4) != 0) {
            close();
            throw std::runtime_error("Invalid .khip magic: " + path);
        }
        uint32_t version = 0, num_tensors = 0;
        std::memcpy(&version, data_ + 4, 4);
        std::memcpy(&num_tensors, data_ + 8, 4);
        if (version != 1) {
            close();
            throw std::runtime_error("Unsupported .khip version: " + std::to_string(version));
        }
        constexpr size_t kEntrySize = 168;
        if (size_ < 16 + static_cast<size_t>(num_tensors) * kEntrySize) {
            close();
            throw std::runtime_error("Truncated .khip directory: " + path);
        }
        const uint8_t* ptr = data_ + 16;
        tensors_.reserve(num_tensors);
        for (uint32_t i = 0; i < num_tensors; ++i, ptr += kEntrySize) {
            KhipTensorMeta m;
            char name_buf[129];
            std::memcpy(name_buf, ptr, 128);
            name_buf[128] = '\0';
            m.name = name_buf;
            std::memcpy(&m.dtype, ptr + 128, 4);
            std::memcpy(&m.ndim, ptr + 132, 4);
            std::memcpy(m.shape, ptr + 136, 16);
            std::memcpy(&m.offset, ptr + 152, 8);
            std::memcpy(&m.nbytes, ptr + 160, 8);
            if (m.offset + m.nbytes > size_) {
                close();
                throw std::runtime_error("Out-of-bounds tensor in .khip: " + m.name);
            }
            tensors_.emplace(m.name, std::move(m));
        }
    }

    void close() {
        if (data_) {
            munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        tensors_.clear();
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    const KhipTensorMeta& meta(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in .khip: " + name);
        }
        return it->second;
    }

    const void* raw_ptr(const std::string& name) const {
        const auto& m = meta(name);
        return data_ + m.offset;
    }

    const float* f32_ptr(const std::string& name) const {
        const auto& m = meta(name);
        if (m.dtype != KHIP_DTYPE_FP32) {
            throw std::runtime_error("Expected FP32 tensor: " + name);
        }
        return reinterpret_cast<const float*>(data_ + m.offset);
    }

    const int32_t* i32_ptr(const std::string& name) const {
        const auto& m = meta(name);
        if (m.dtype != KHIP_DTYPE_INT32) {
            throw std::runtime_error("Expected INT32 tensor: " + name);
        }
        return reinterpret_cast<const int32_t*>(data_ + m.offset);
    }

private:
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, KhipTensorMeta> tensors_;
};

}  // namespace kokoro_hip
