#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWODDC (swanout1.ftn): decodes the output point set psname of type
// pstype: frame ('F'), its 'H' variant, curve or points ('C', 'P'), nested
// grid ('N') or unstructured ('U'). Sets the number of output points mip
// and, for frames, the mxk by myk layout, the frame's origin, rotation and
// mesh sizes in SWCOMM1; for nested grids, the grid's size, origin and
// angle. xcgrid, ycgrid and rtype are not used.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoddc(model::Modules& m, fortran::Io& io, const int* opi_, const float* opr_,
            std::string_view psname, char pstype, int& mip, int& mxk, int& myk, float& xnlen,
            float& ynlen, int& mxn, int& myn, float& xpcn, float& ypcn, float& alpcn,
            const float* xcgrid_, const float* ycgrid_, std::string_view rtype);

}  // namespace barracuda::swan
