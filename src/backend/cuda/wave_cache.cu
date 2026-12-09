// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/wave_cache.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "numerics/swapar.hpp"

namespace barracuda {

namespace {

struct WaveCache {
    const float* kwaveg = nullptr;
    const float* cgog = nullptr;
    const float* cgo1g = nullptr;
    const float* dmwg = nullptr;
};

__device__ WaveCache g_wave_cache;

// swan::wave_numbers at the compact grid point of each block, a warp, with
// KSCIP1's and KSCIP2's other results in the block's shared memory.
__global__ void wave_numbers_at_points(model::Sweep* m, fortran::Io* io, const float* dep,
                                       const float* mudl, const float* spcsig, int msc,
                                       float* kwaveg, float* cgog, float* dmwg) {
    extern __shared__ float others[];
    const auto point = static_cast<std::size_t>(blockIdx.x);
    const std::size_t first = point * static_cast<std::size_t>(msc);
    // The layer of mud at the point, as SWAPAR takes it.
    const float dm = m->swcomm2.varmud ? mudl[point] : m->swcomm3.pmud(1);
    swan::wave_numbers(*m, *io, dep[point], dm, spcsig, kwaveg + first, cgog + first, others,
                       others + msc, dmwg == nullptr ? nullptr : dmwg + first);
}

}  // namespace

namespace swan {

__device__ const float* device_kwaveg() {
    return g_wave_cache.kwaveg;
}

__device__ const float* device_cgog() {
    return g_wave_cache.cgog;
}

__device__ const float* device_cgo1g() {
    return g_wave_cache.cgo1g;
}

__device__ const float* device_dmwg() {
    return g_wave_cache.dmwg;
}

}  // namespace swan

namespace backend::cuda {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA wave numbers: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

}  // namespace

void fill_wave_cache(model::Sweep* m, fortran::Io* io, const model::Swcomm3& c3, const float* dep,
                     const float* mudl, const float* spcsig, float* kwaveg, float* cgog,
                     float* dmwg) {
    constexpr unsigned int kWarp = 32;
    // KSCIP1's N and ND, which KSCIP2 overwrites, take 8 bytes of the block's
    // shared memory a frequency: within the 48 KiB a launch may give without
    // opting in, up to 6,144 frequencies. A larger spectrum stops the launch
    // with an error.
    const auto others = 2 * static_cast<std::size_t>(c3.msc) * sizeof(float);
    wave_numbers_at_points<<<static_cast<unsigned int>(c3.mcgrd), kWarp, others>>>(
        m, io, dep, mudl, spcsig, c3.msc, kwaveg, cgog, dmwg);
    check(cudaGetLastError(), "launch");
}

void set_wave_cache(const float* kwaveg, const float* cgog, const float* cgo1g, const float* dmwg) {
    const WaveCache cache{.kwaveg = kwaveg, .cgog = cgog, .cgo1g = cgo1g, .dmwg = dmwg};
    check(cudaMemcpyToSymbol(g_wave_cache, &cache, sizeof cache), "cudaMemcpyToSymbol");
}

}  // namespace backend::cuda

}  // namespace barracuda
