#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCAP (swancom2.ftn): whitecapping dissipation at point KCGRD(1). For each
// frequency up to isstop it adds the coefficient to the diagonal imatda and,
// on the host (model::kRecordAdddis), to dissc1 over the directions
// idcmin..idcmax of the sweep, and when TESTFL
// is set records the source term in plwcap(:,:,IPTST). IWCAP selects the
// coefficient:
// - 1 and 2: Komen;
// - 3: Longuet Higgins;
// - 4: Battjes-Janssen, whose implicit part is also added to imatra and
//   dissc0 times the action density;
// - 5: Komen or Battjes-Janssen, whichever is larger;
// - 7: Alves and Banner, with extra dissipation on an opposing current when
//   ICUR and IWCCUR are 1.
// Nothing is added unless etot and M_WCAP's ETOT2, ETOT4, ACTOT and EDRKTOT
// are positive. For other IWCAP values SWAN adds an undefined coefficient,
// after an error message when IWCAP is below 7; the port adds zero. spcdir and
// dep2 are unused.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swcap(model::Sweep& m, fortran::Io& io, const float* spcdir_,
                        const float* spcsig_, const float* kwave_, const float* ac2_,
                        const int* idcmin_, const int* idcmax_, int isstop, float etot,
                        float* imatda_, float* imatra_, float* plwcap_, const float* cgo_,
                        float ufric, const float* cas_, const float* dep2_, float* dissc1_,
                        float* dissc0_);
BARRACUDA_SWEEP_HOST(swcap)

}  // namespace barracuda::swan
