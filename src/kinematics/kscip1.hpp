#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KSCIP1 (swanser.ftn): the wave number k, group velocity cg, ratio n of
// group to phase velocity, and dn/dd from the linear dispersion relation, for
// mmt relative frequencies sig at depth d.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void kscip1(model::Sweep& m, fortran::Io& io, int mmt, const float* sig_, float d,
                         float* k_, float* cg_, float* n_, float* nd_);
BARRACUDA_SWEEP_HOST(kscip1)

namespace detail {
// The host's count of KSCIP1's entries for STRACE, which the CUDA backend
// shares when it replays the traces of the device's KSCIP1
// (backend/cuda/ring.hpp), as SWAN has one KSCIP1.
int& kscip1_entries();
}  // namespace detail

}  // namespace barracuda::swan
