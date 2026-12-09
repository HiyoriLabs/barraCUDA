#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EVALF (swanser.ftn): the problem coordinates (xvc, yvc) of the point
// (xc, yc) given in computational grid coordinates, interpolated bilinearly
// in the curvilinear grid's coordinates xcgrid and ycgrid.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void evalf(model::Modules& m, fortran::Io& io, float xc, float yc, float& xvc, float& yvc,
           const float* xcgrid_, const float* ycgrid_);

}  // namespace barracuda::swan
