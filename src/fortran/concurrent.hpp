#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DO CONCURRENT, for the code both backends run: a DO loop whose iterations
// are independent of each other. On the host the iterations run one after
// another, in the order of the DO loops SWAN wrote. On a device the 32 lanes
// of the warp that runs a point of a sweep share them out, lane l taking
// iterations l, l + 32, ... They wait for each other before the loop, so no
// lane writes what another still reads before it, and after it, so that what
// the loop wrote is there for every lane.
//
// Every lane runs the code outside these loops, the same code on the same
// values: each lane holds its own copy of each local variable, all equal. So
// an iteration may write only what no other iteration reads or writes, such
// as its own elements of an array, and never a variable declared outside the
// loop. A floating-point sum over the elements, or a loop whose iterations
// depend on earlier ones, stays an ordinary DO loop, which every lane runs in
// full, in Fortran's order.
//
// A build that defines BARRACUDA_REVERSED_CONCURRENT runs each DO CONCURRENT
// loop on the host from its last iteration to its first, for tests that look
// for a loop whose iterations depend on each other's order.

#include "mathlib/hd.hpp"

namespace barracuda::fortran {

// The lane that runs this code, and how many share a loop. In the CUDA
// backend's diagnostic image (backend/cuda/cuda_backend.hpp) the lanes are a
// block's threads: a warp, or the one thread of its serial mode.
BARRACUDA_HD inline int lane() {
#ifdef __CUDA_ARCH__
    return static_cast<int>(threadIdx.x % warpSize);
#else
    return 0;
#endif
}
BARRACUDA_HD inline int lanes() {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    return static_cast<int>(blockDim.x);
#elif defined(__CUDA_ARCH__)
    return warpSize;
#else
    return 1;
#endif
}

// Waits for every lane, and makes what each wrote visible to all.
BARRACUDA_HD inline void sync_lanes() {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    __syncwarp(blockDim.x >= 32 ? 0xFFFFFFFFU : (1U << blockDim.x) - 1U);
#elif defined(__CUDA_ARCH__)
    __syncwarp();
#endif
}

// x as the first lane holds it, for a value that a collective callee, such
// as a DO CONCURRENT of one iteration, set on that lane only.
template <typename T>
BARRACUDA_HD T broadcast(T x) {
#ifdef __CUDA_ARCH__
    const auto mask = static_cast<unsigned>((1ULL << lanes()) - 1ULL);
    return __shfl_sync(mask, x, 0);
#else
    return x;
#endif
}

// DO CONCURRENT (I = FIRST:LAST)
template <typename Body>
BARRACUDA_HD void do_concurrent(int first, int last, Body&& body) {
    sync_lanes();
#if defined(BARRACUDA_REVERSED_CONCURRENT) && !defined(__CUDA_ARCH__)
    for (int i = last; i >= first; --i) {
        body(i);
    }
#else
    for (int i = first + lane(); i <= last; i += lanes()) {
        body(i);
    }
#endif
    sync_lanes();
}

// DO CONCURRENT (J = FIRST_J:LAST_J, I = FIRST_I:LAST_I): on the host the
// nest DO J, DO I. On a device consecutive lanes take consecutive I, the
// first index of SWAN's spectral arrays.
template <typename Body>
BARRACUDA_HD void do_concurrent(int first_i, int last_i, int first_j, int last_j, Body&& body) {
#ifdef __CUDA_ARCH__
    sync_lanes();
    const int ni = last_i - first_i + 1;
    if (ni > 0) {
        int i = first_i + lane() % ni;
        int j = first_j + lane() / ni;
        while (j <= last_j) {
            body(i, j);
            i += lanes();
            while (i > last_i) {
                i -= ni;
                ++j;
            }
        }
    }
    sync_lanes();
#elif defined(BARRACUDA_REVERSED_CONCURRENT)
    for (int j = last_j; j >= first_j; --j) {
        for (int i = last_i; i >= first_i; --i) {
            body(i, j);
        }
    }
#else
    for (int j = first_j; j <= last_j; ++j) {
        for (int i = first_i; i <= last_i; ++i) {
            body(i, j);
        }
    }
#endif
}

// DO CONCURRENT (I = FIRST:LAST) where concurrent, and otherwise the ordinary
// DO loop, for a loop whose iterations depend on earlier ones in some runs
// only. On the host both run in the DO loop's order, as one loop, so the host
// compiles the body once, as do_concurrent's, and a test build reverses only
// the concurrent loop. On a device the ordinary loop runs on lane 0 while the
// others wait, so its body follows on_one_lane's rules.
template <typename Body>
BARRACUDA_HD void do_concurrent_if(bool concurrent, int first, int last, Body&& body) {
    sync_lanes();
#if defined(BARRACUDA_REVERSED_CONCURRENT) && !defined(__CUDA_ARCH__)
    const int step = concurrent ? -1 : 1;
    for (int i = concurrent ? last : first; concurrent ? i >= first : i <= last; i += step) {
        body(i);
    }
#else
    if (concurrent || lane() == 0) {
        const int step = concurrent ? lanes() : 1;
        for (int i = first + (concurrent ? lane() : 0); i <= last; i += step) {
            body(i);
        }
    }
#endif
    sync_lanes();
}

// Work whose order matters and that no split of its elements between the
// lanes keeps, such as a sum: on the host the body itself, and on a device
// the body on lane 0 while the others wait, before and after. So it is right
// too where lane 0 is a block's only lane. The body gives its results only
// through memory, and starts no Automatic and nothing that every lane must
// run, such as do_concurrent, itself or through what it calls.
template <typename Body>
BARRACUDA_HD void on_one_lane(Body&& body) {
#ifdef __CUDA_ARCH__
    sync_lanes();
    if (lane() == 0) {
        body();
    }
    sync_lanes();
#else
    body();
#endif
}

}  // namespace barracuda::fortran
