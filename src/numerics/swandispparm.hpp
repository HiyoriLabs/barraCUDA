#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanDispParm (SwanDispParm.ftn90): at the ICMAX vertices vs of the
// computational stencil of an unstructured grid, the wave numbers kwave and
// group velocities cgo of the MSC relative frequencies spcsig, from the depths
// dep2 by the linear dispersion relation (KSCIP1), and with mud (IMUD 1) over
// a mud layer of thickness mudl2 or PMUD(1) (KSCIP2), with its dissipation
// rates dmw. A vertex no deeper than DEPMIN gets wave numbers -1, and zero
// group velocities and dissipation rates; a wet vertex without mud keeps its
// dmw.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swandispparm(model::Sweep& m, fortran::Io& io, float* kwave_, float* cgo_,
                               float* dmw_, const float* dep2_, const float* mudl2_,
                               const float* spcsig_);
BARRACUDA_SWEEP_HOST(swandispparm)

}  // namespace barracuda::swan
