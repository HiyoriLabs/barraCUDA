#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMSRFBEAT (SwanIEM.ftn90, module SwanIEM): the bound infragravity
// energy EBIG of the short-wave pairs that SWANIEMNCALC selected, at most
// NTF frequencies 2 pi DFIEM apart, from the offshore spectrum E0. Along
// each row of the rectilinear grid, from the west boundary shoreward, the
// energy flux and the biphase are integrated (Reniers and Zijlema, 2022).
//
// SWAN shares the bound energy between direction indices JDL and JDL+1
// without wrapping round, with JDL from the bound wave direction as on the
// full circle. For JDL = MDC it adds to the element after EBIG(MDC,JFL,IND):
// EBIG(1,JFL+1,IND), or EBIG(1,1,IND+1) after the last frequency. On a
// directional sector narrower than about 90 degrees JDL can also fall
// outside 1 to MDC, where SWAN adds to other elements of EBIG, or outside
// it. The port adds to the same elements, but skips the shares that fall
// outside EBIG, past its end or before its start.
//
// The alongshore bound wave number KBLY of every row is that of the last
// row's west point. A west point that is land or dry leaves CGX and KBLX
// there undefined, and CI1, CI2 and KBLY are left from an earlier row or
// pair, or undefined; the port has zeros where SWAN reads undefined values.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaniemsrfbeat(model::Modules& m, fortran::Io& io, const float* hs_, const float* ac2_,
                    const float* dep2_, const float* spcdir_, const float* spcsig_,
                    const int* kgrpnt_);

}  // namespace barracuda::swan
