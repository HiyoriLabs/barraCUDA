#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BARRACUDA_HD marks code that both backends run: __host__ __device__ under
// nvcc, and nothing under a host compiler. Inside such a function, code
// between #ifndef __CUDA_ARCH__ and #endif compiles for the host only, such
// as Fortran I/O, which no device run reaches.

#if defined(__CUDACC__)
#define BARRACUDA_HD __host__ __device__
#else
#define BARRACUDA_HD
#endif

// BARRACUDA_DEVICE_FAST marks the device's shortcuts, code that computes what
// the host's does another way: the CUDA backend's normal device image takes
// them. Its diagnostic image, the device code compiled again with
// BARRACUDA_DEVICE_DIAGNOSTICS (backend/cuda/cuda_backend.hpp), runs the
// host's code there instead, so the runs that need SWAN's every step on a
// device have them.
#if defined(__CUDA_ARCH__) && !defined(BARRACUDA_DEVICE_DIAGNOSTICS)
#define BARRACUDA_DEVICE_FAST 1
#endif
