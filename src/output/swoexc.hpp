#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXC (swanout1.ftn): the mip output points of point set type pstype,
// in user coordinates (xp, yp) and in computational grid coordinates
// (xc, yc). Frames ('F') are laid out from opi/opr, curves, point lists,
// nested and unstructured sets ('C', 'P', 'N', 'U') come as (x, y), and
// 'H' frames are given in grid coordinates and mapped back to user
// coordinates through the grid (exception values off the grid or on land).
// Sets the frame's geometry in SWCOMM1 and OCPCOMM3. cross is not used.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoexc(model::Modules& m, fortran::Io& io, char pstype, const int* opi_, const float* opr_,
            const float* x_, const float* y_, int mip, float* xp_, float* yp_, float* xc_,
            float* yc_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_,
            const bool* cross_);

}  // namespace barracuda::swan
