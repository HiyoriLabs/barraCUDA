#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Checks math.hpp's functions on the device against the same functions on
// the host. A case maps each index to one call, which the device and the host
// both make, and their results must have the same bits. The one exception is
// NaN, which matches any NaN: the device's single-precision arithmetic turns
// every NaN into the canonical NaN 0x7fffffff, where the host's keeps the
// operand's sign and payload, so no device code can give the host's NaN.
//
// A case is a functor whose call operator runs on the host and the device:
//
//   struct Case {
//       __host__ __device__ Result operator()(std::uint64_t i) const;
//       std::string describe(std::uint64_t i) const;  // call i, for messages
//   };

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mathlib/math.hpp"

namespace barracuda::math::testing {

template <typename T>
using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

// The value with the bits b.
template <typename T>
__host__ __device__ T from_bits(Bits<T> b) {
    T v;
    memcpy(&v, &b, sizeof v);
    return v;
}

// 64 random bits for each index (SplitMix64).
__host__ __device__ inline std::uint64_t random_bits(std::uint64_t i) {
    std::uint64_t z = (i + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// The arguments of a function of two variables, in its order.
template <typename T>
struct Pair {
    T first;
    T second;
};

// A list of inputs, which the host reads from its own copy and the device
// from a copy in device memory.
template <typename T>
class Inputs {
public:
    explicit Inputs(std::vector<T> values) : host_(std::move(values)) {
        if (cudaMalloc(&device_, host_.size() * sizeof(T)) != cudaSuccess ||
            cudaMemcpy(device_, host_.data(), host_.size() * sizeof(T), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            ADD_FAILURE() << "Cannot copy " << host_.size() << " inputs to the device";
        }
    }
    Inputs(const Inputs&) = delete;
    Inputs& operator=(const Inputs&) = delete;
    ~Inputs() { cudaFree(device_); }

    std::uint64_t size() const { return host_.size(); }

    // What a case holds to read the list.
    struct View {
        const T* host;
        const T* device;
        __host__ __device__ const T& operator[](std::uint64_t i) const {
#if defined(__CUDA_ARCH__)
            return device[i];
#else
            return host[i];
#endif
        }
    };
    View view() const { return {host_.data(), device_}; }

private:
    std::vector<T> host_;
    T* device_ = nullptr;
};

template <typename T>
std::string show(T v) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::format("{:a}", v);
    } else {
        return std::format("{}", v);
    }
}

template <typename T>
bool same(T a, T b) {
    if constexpr (std::is_floating_point_v<T>) {
        return (a != a && b != b) || std::memcmp(&a, &b, sizeof a) == 0;
    } else {
        return a == b;
    }
}

template <typename Case>
using Result = decltype(std::declval<const Case&>()(0));

// A call of the function object F, which names itself in F::name, with one
// argument or a pair.
template <typename F, typename T>
__host__ __device__ auto call(F f, T x) {
    return f(x);
}
template <typename F, typename T>
__host__ __device__ auto call(F f, Pair<T> p) {
    return f(p.first, p.second);
}
template <typename T>
std::string arguments(T x) {
    return show(x);
}
template <typename T>
std::string arguments(Pair<T> p) {
    return show(p.first) + ", " + show(p.second);
}

// F at each input of a list.
template <typename F, typename Args>
struct AtEach {
    typename Inputs<Args>::View inputs;
    __host__ __device__ auto operator()(std::uint64_t i) const { return call(F{}, inputs[i]); }
    std::string describe(std::uint64_t i) const {
        return std::string(F::name) + "(" + arguments(inputs[i]) + ")";
    }
};

// F at the inputs that the function object Generate makes from each index.
template <typename F, typename Generate>
struct AtGenerated {
    __host__ __device__ auto operator()(std::uint64_t i) const { return call(F{}, Generate{}(i)); }
    std::string describe(std::uint64_t i) const {
        return std::string(F::name) + "(" + arguments(Generate{}(i)) + ")";
    }
};

template <typename Case>
__global__ void evaluate(Case c, std::uint64_t first, std::uint64_t count, Result<Case>* results) {
    const std::uint64_t k = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x;
    if (k < count) results[k] = c(first + k);
}

// Expects the device and the host to agree on calls first to first + count - 1.
template <typename Case>
void expect_device_matches_host(const Case& c, std::uint64_t first, std::uint64_t count) {
    using R = Result<Case>;
    constexpr std::uint64_t batch = std::uint64_t{1} << 24;
    R* device = nullptr;
    ASSERT_EQ(cudaMalloc(&device, batch * sizeof(R)), cudaSuccess);
    std::vector<R> on_device(batch);
    std::uint64_t wrong = 0;
    for (std::uint64_t start = first; start < first + count; start += batch) {
        const std::uint64_t n = std::min(batch, first + count - start);
        evaluate<<<static_cast<unsigned>((n + 255) / 256), 256>>>(c, start, n, device);
        const cudaError_t status =
            cudaMemcpy(on_device.data(), device, n * sizeof(R), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) {
            ADD_FAILURE() << "The device failed on calls from " << c.describe(start) << ": "
                          << cudaGetErrorString(status);
            break;
        }
        for (std::uint64_t k = 0; k < n; ++k) {
            const R on_host = c(start + k);
            if (!same(on_host, on_device[k]) && ++wrong <= 5) {
                ADD_FAILURE() << c.describe(start + k) << " is " << show(on_host)
                              << " on the host but " << show(on_device[k]) << " on the device";
            }
        }
    }
    cudaFree(device);
    EXPECT_EQ(wrong, 0U) << "The device and the host differ on " << wrong << " of " << count
                         << " calls";
}

// Expects the device and the host to agree on F at each input.
template <typename F, typename Args>
void expect_device_matches_host_at(std::vector<Args> inputs) {
    const Inputs<Args> list(std::move(inputs));
    expect_device_matches_host(AtEach<F, Args>{list.view()}, 0, list.size());
}

// The pairs of arguments in an array of CORE-MATH's worst cases.
template <typename T, std::size_t n>
std::vector<Pair<T>> pairs(const T (&cases)[n][2]) {
    std::vector<Pair<T>> p;
    for (const auto& c : cases)
        p.push_back({c[0], c[1]});
    return p;
}

}  // namespace barracuda::math::testing
