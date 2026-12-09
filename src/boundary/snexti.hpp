#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SNEXTI (swanmain.ftn): brings the boundary conditions and the
// nonstationary input fields to the next time step. The master node reads
// each boundary file (RBFILE), and the spectra of the boundary grid points
// are interpolated from the boundary spectra into ac2, with their Hs in
// COMPDA. Then each field that varies in time is read on (FLFILE): wind,
// friction, water level (which updates the depth), current (limited to a
// fraction of the shallow-water wave speed), vegetation, turbulent
// viscosity, mud, ice, and the sea-swell fields. ac1 takes ac2 first in a
// stationary computation that iterates.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void snexti(model::Modules& m, fortran::Io& io, float* bspecs_, const int* bgridp_, float* compda_,
            float* ac1_, float* ac2_, const float* spcsig_, const float* spcdir_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* xytst_,
            const float* depth_, float* wlevl_, float* fric_, float* uxb_, float* uyb_,
            float* nplaf_, float* turbf_, float* mudlf_, float* wxi_, float* aicef_, float* hicef_,
            float* hssf_, float* tssf_, float* dssf_, float* wyi_);

}  // namespace barracuda::swan
