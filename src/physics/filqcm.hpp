#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILQCM (SwanQCM.ftn90): adds the quasi-coherent source terms at point
// KCGRD(1), stored for the whole spectrum, to imatra over the bins of the
// sweep (frequencies up to isstop, directions idcmin..idcmax): QC scattering
// from memqcm when IQCM > 0, also into redc0(:,:,4), and QC surf breaking
// from memqcb when ISURF > 0 and IGEN = 4, also into dissc0(:,:,2). With
// TESTFL it records them in plqcs and plwbrk at test point IPTST. Only the
// host records redc0 and dissc0 (model::kRecordAdddis).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void filqcm(model::Modules& m, fortran::Io& io, float* imatra_, const int* idcmin_,
            const int* idcmax_, int isstop, const float* memqcm_, const float* memqcb_,
            float* plqcs_, float* plwbrk_, float* redc0_, float* dissc0_);
#if defined(__CUDACC__)
// From the sweep, where QCSOURCE calls it: the same, a lane per frequency.
BARRACUDA_HD void filqcm(model::Sweep& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                         const int* idcmax_, int isstop, const float* memqcm_, const float* memqcb_,
                         float* plqcs_, float* plwbrk_, float* redc0_, float* dissc0_);
#endif

}  // namespace barracuda::swan
