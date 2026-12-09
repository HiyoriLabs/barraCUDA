#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWRBC (swanmain.ftn): fills COMPDA with the depths, water levels,
// currents, friction, winds and other input fields at the computational
// grid points, interpolated from the input grids, limits the currents to
// a fraction of the shallow water wave speed, and resets the fields the
// computation accumulates.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swrbc(model::Modules& m, fortran::Io& io, float* compda_);

}  // namespace barracuda::swan
