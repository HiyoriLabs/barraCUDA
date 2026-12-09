#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Device memory of the CUDA backend's, and its errors.

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "backend/cuda/unsupported.hpp"

namespace barracuda::backend::cuda {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("the CUDA backend: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

// Refuses a computation whose arrays' sizes overflow 64 bits, which can't
// run (cuda_backend.cu).
[[noreturn]] void sizes_overflow();

// a times b and a plus b, checked.
inline std::size_t times(std::size_t a, std::size_t b) {
    std::size_t result = 0;
    if (__builtin_mul_overflow(a, b, &result)) {
        sizes_overflow();
    }
    return result;
}
inline std::size_t plus(std::size_t a, std::size_t b) {
    std::size_t result = 0;
    if (__builtin_add_overflow(a, b, &result)) {
        sizes_overflow();
    }
    return result;
}

// Elements of T on the device, which name names in messages.
template <typename T>
class Buffer {
public:
    explicit Buffer(const char* name) : name_(name) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&&) = delete;
    Buffer& operator=(Buffer&&) = delete;
    ~Buffer() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }

    // Room for n elements, whose values are undefined.
    void resize(std::size_t n) {
        if (n == size_) {
            return;
        }
        if (data_ != nullptr) {
            check(cudaFree(data_), "cudaFree");
            data_ = nullptr;
        }
        size_ = 0;
        if (n > 0) {
            const std::size_t bytes = times(n, sizeof(T));
            if (const cudaError_t status = cudaMalloc(&data_, bytes); status != cudaSuccess) {
                data_ = nullptr;
                std::size_t free = 0;
                std::size_t total = 0;
                (void)cudaMemGetInfo(&free, &total);
                throw std::runtime_error(std::string("the CUDA backend: cudaMalloc of ") +
                                         std::to_string(bytes) + " bytes for " + name_ + ", with " +
                                         std::to_string(free) +
                                         " bytes free: " + cudaGetErrorString(status));
            }
            size_ = n;
        }
    }
    // The bytes it holds now and with n elements, for the memory check.
    [[nodiscard]] Allocation allocation(std::size_t n) const {
        return {.name = name_, .now = size_ * sizeof(T), .next = times(n, sizeof(T))};
    }
    void upload(const T* host, std::size_t n) {
        resize(n);
        if (n > 0) {
            check(cudaMemcpy(data_, host, n * sizeof(T), cudaMemcpyHostToDevice),
                  "copy to the device");
        }
    }
    // n elements from host into the buffer from element offset on, which
    // keeps its size and place.
    void upload_at(const T* host, std::size_t offset, std::size_t n) {
        if (n > 0) {
            check(cudaMemcpy(data_ + offset, host, n * sizeof(T), cudaMemcpyHostToDevice),
                  "copy to the device");
        }
    }
    void download(T* host) const {
        if (size_ > 0) {
            check(cudaMemcpy(host, data_, size_ * sizeof(T), cudaMemcpyDeviceToHost),
                  "copy from the device");
        }
    }
    // Copies as many elements as it holds from host.
    void copy_in(const T* host) {
        if (size_ > 0) {
            check(cudaMemcpy(data_, host, size_ * sizeof(T), cudaMemcpyHostToDevice),
                  "copy to the device");
        }
    }
    void zero() {
        if (size_ > 0) {
            check(cudaMemset(data_, 0, size_ * sizeof(T)), "cudaMemset");
        }
    }
    [[nodiscard]] T* get() const { return data_; }
    [[nodiscard]] std::size_t size() const { return size_; }

private:
    const char* name_;
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

// A count from SWAN's sizes, none where SWAN's is not positive.
inline std::size_t count(int n) {
    return static_cast<std::size_t>(n > 0 ? n : 0);
}

}  // namespace barracuda::backend::cuda
