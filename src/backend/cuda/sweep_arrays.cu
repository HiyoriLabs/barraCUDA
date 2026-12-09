// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/sweep_arrays.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace barracuda {

namespace {

__device__ model::SweepArrays g_sweep_arrays;

}  // namespace

namespace model {

__device__ const GenarrView& genarr(const Sweep& /*m*/) {
    return g_sweep_arrays.genarr;
}

__device__ const BraggView& bragg(const Sweep& /*m*/) {
    return g_sweep_arrays.bragg;
}

__device__ const ObstacleView& obstacle(const Sweep& /*m*/, int nmpo) {
    return g_sweep_arrays.obstacles[obstacle_at(nmpo, g_sweep_arrays.nobstacles)];
}

__device__ const float* ebig(const Sweep& /*m*/) {
    return g_sweep_arrays.ebig;
}

__device__ DeviceMesh device_mesh() {
    return {g_sweep_arrays.mesh, g_sweep_arrays.mesh.vs[blockIdx.x]};
}

__device__ const QcmView& qcm(const Sweep& /*m*/) {
    return g_sweep_arrays.qcm;
}

__device__ const QcWork& qc_work(const Sweep& /*m*/) {
    return g_sweep_arrays.qc_work;
}

__device__ const XnlView& xnl(const Sweep& /*m*/) {
    return g_sweep_arrays.xnl;
}

}  // namespace model

namespace backend::cuda {

void set_sweep_arrays(const model::SweepArrays& arrays) {
    const cudaError_t status = cudaMemcpyToSymbol(g_sweep_arrays, &arrays, sizeof arrays);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA sweep arrays: cudaMemcpyToSymbol: ") +
                                 cudaGetErrorString(status));
    }
}

}  // namespace backend::cuda

}  // namespace barracuda

#if defined(BARRACUDA_DEVICE_DIAGNOSTICS) || defined(BARRACUDA_MESH_IMAGE)
// A loaded image's module arrays, the diagnostic image's or a mesh image's,
// which its own copy of g_sweep_arrays holds.
extern "C" __global__ void barracuda_set_sweep_arrays(barracuda::model::SweepArrays arrays) {
    barracuda::g_sweep_arrays = arrays;
}
#endif
