#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSURF (swancom2.ftn): depth-induced (surf) breaking at point KCGRD(1). The
// rate follows Battjes and Janssen with the mean frequency smebrk, or
// M_WCAP's SIGM_WAM when ISURF is 6, for ISURF up to 3, 6 and 7, and Thornton
// and Guza for ISURF 4; other ISURF values add nothing. For each frequency up
// to isstop it adds the coefficients, times kteta and the frequency factor of
// IFRSRF 1, to imatda, imatra and, on the host (model::kRecordAdddis),
// dissc0/dissc1(:,:,2) over the directions
// idcmin..idcmax, and when TESTFL is set records them in plwbrk(:,:,IPTST).
// disbk is minus the rate, or zero when etot is not positive. Nothing is added
// when IGEN is 4 after the first iteration. kmespc is unused.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void ssurf(model::Sweep& m, fortran::Io& io, float etot, float hm, float qb,
                        float smebrk, float kteta, float kmespc, const float* spcsig_,
                        const float* ac2_, float* imatra_, float* imatda_, const int* idcmin_,
                        const int* idcmax_, float* plwbrk_, int isstop, float* dissc0_,
                        float* dissc1_, float& disbk, int iter);
BARRACUDA_SWEEP_HOST(ssurf)

}  // namespace barracuda::swan
