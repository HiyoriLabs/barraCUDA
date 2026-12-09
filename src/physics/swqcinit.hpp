#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCINIT (SwanQCM.ftn90): sets up the quasi-coherent model. From the
// incoming spectra at the boundary points BGRIDP marks as such, it finds the
// largest significant wave height, which scales the stopping criterion
// PNUMS(2), the largest mean wave number and the smallest standard deviation
// in wave number. From them, or the user's SCAT settings, it builds the wave
// number grid KX, KY of the scattering (MKXC by MKYC), the coherent
// scattering region XPSC of NCOZ points, and, for QC surf breaking (ISURF > 0
// and IGEN 4), the spatial lag grids XPD, YPD and their wave numbers KXD,
// KYD (MXD by MYD), with the bulk dissipation DISBK0 and DISBK1 at zero. It
// also sets the lengths of the FFTs' work arrays.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swqcinit(model::Modules& m, fortran::Io& io, const int* bgridp_, const float* compda_);

}  // namespace barracuda::swan
