#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOINA (swanout1.ftn): the action density acloc at the output point
// (xc, yc), in computational grid coordinates, interpolated bilinearly from
// the four surrounding grid points. A corner on land, or behind an obstacle
// (cross) unless the point nearly coincides with it, drops out; a dry
// corner or too little weight sets excpt.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoina(model::Modules& m, fortran::Io& io, float xc, float yc, const float* ac2_,
            float* acloc_, const int* kgrpnt_, const float* depxy_, const bool* cross_,
            bool& excpt);

}  // namespace barracuda::swan
