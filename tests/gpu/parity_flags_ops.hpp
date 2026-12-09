// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Operations that parity_flags_test.cu applies from another translation
// unit, so that only the device link sees them beside the operations they
// feed.

#pragma once

namespace barracuda::parity_flags {

__host__ __device__ float multiply(float x, float y);
__host__ __device__ double multiply(double x, double y);
__host__ __device__ float add(float x, float y);
__host__ __device__ float divide(float x, float y);

}  // namespace barracuda::parity_flags
