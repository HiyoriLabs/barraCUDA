// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/scratch.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "fortran/automatic.hpp"

namespace barracuda {

namespace {

__device__ backend::cuda::ScratchArenas g_arenas;

// Every Automatic takes a multiple of this, so each starts aligned for any
// element type.
constexpr std::size_t kAlignment = 16;

__device__ std::size_t rounded(std::size_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

__device__ int thread_index() {
    return static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ int warp_index() {
    return thread_index() / warpSize;
}

}  // namespace

namespace fortran {

__device__ void* device_scratch_take(std::size_t bytes) {
    const backend::cuda::ScratchArenas& a = g_arenas;
    const int w = warp_index();
    if (w >= a.count) {
        __trap();
    }
    std::size_t& top = a.tops[thread_index()];
    std::byte* const start = a.base + static_cast<std::size_t>(w) * a.bytes + top;
    top += rounded(bytes);
    if (top > a.bytes) {
        __trap();
    }
    return start;
}

__device__ void device_scratch_give(std::size_t bytes) {
    g_arenas.tops[thread_index()] -= rounded(bytes);
}

}  // namespace fortran

namespace backend::cuda {

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA scratch: ") + cudaGetErrorString(status));
    }
}

}  // namespace

ScratchArenas scratch_arenas(std::byte* base, std::size_t bytes, int count, std::size_t* tops) {
    const auto lanes = static_cast<std::size_t>(count) * kScratchTopsPerWarp;
    check(cudaMemset(tops, 0, lanes * sizeof(std::size_t)));
    return {.base = base, .bytes = bytes - bytes % kAlignment, .count = count, .tops = tops};
}

void set_scratch(const ScratchArenas& arenas) {
    check(cudaMemcpyToSymbol(g_arenas, &arenas, sizeof arenas));
}

}  // namespace backend::cuda

}  // namespace barracuda

#if defined(BARRACUDA_DEVICE_DIAGNOSTICS) || defined(BARRACUDA_MESH_IMAGE)
// A loaded image's arenas, the diagnostic image's or a mesh image's, which
// its own copy of g_arenas holds.
extern "C" __global__ void barracuda_set_scratch(barracuda::backend::cuda::ScratchArenas arenas) {
    barracuda::g_arenas = arenas;
}
#endif
