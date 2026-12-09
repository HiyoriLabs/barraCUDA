#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DEGCNV (swanser.ftn): converts a direction in degrees from nautical to
// Cartesian convention when the nautical convention is in use, and brings
// it into [0, 360).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD float degcnv(model::Sweep& m, fortran::Io& io, float degree);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device. It runs the routine on the
// module state itself, copying no Sweep.
float degcnv(model::Modules& m, fortran::Io& io, float degree);

namespace detail {
// The host's count of DEGCNV's entries for STRACE, which the CUDA backend
// shares when it replays the traces of the device's DEGCNV
// (backend/cuda/ring.hpp), as SWAN has one DEGCNV.
int& degcnv_entries();
}  // namespace detail

}  // namespace barracuda::swan
