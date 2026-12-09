#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GAMMAF (swanser.ftn): the Gamma function of xx, as the exponential of
// GAMMLN with the logarithm limited to [-30, 30].

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD float gammaf(model::Sweep& m, fortran::Io& io, float xx);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device. It runs the routine on the
// module state itself, copying no Sweep.
float gammaf(model::Modules& m, fortran::Io& io, float xx);

namespace detail {
// The host's count of GAMMAF's entries for STRACE, which the CUDA backend
// shares when it replays the traces of the device's GAMMAF
// (backend/cuda/ring.hpp), as SWAN has one GAMMAF.
int& gammaf_entries();
}  // namespace detail

}  // namespace barracuda::swan
