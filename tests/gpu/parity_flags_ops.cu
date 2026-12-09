// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "gpu/parity_flags_ops.hpp"

namespace barracuda::parity_flags {

__host__ __device__ float multiply(float x, float y) {
    return x * y;
}

__host__ __device__ double multiply(double x, double y) {
    return x * y;
}

__host__ __device__ float add(float x, float y) {
    return x + y;
}

__host__ __device__ float divide(float x, float y) {
    return x / y;
}

}  // namespace barracuda::parity_flags
