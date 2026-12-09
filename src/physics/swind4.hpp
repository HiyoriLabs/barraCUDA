#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND4 (swancom3.ftn): Janssen's (1989, 1991) quasi-linear wind input. At
// the first iteration it starts from the Charnock roughness. Later it
// recomputes the friction velocity and roughness length from the wave stress
// of the spectrum, with a tail of up to 50 frequencies beyond the last, by
// Newton-Raphson. It adds the input to imatra and, on the host
// (model::kRecordAdddis), genc0 for the bins of the current sweep, scaled
// down by the local ice fraction aiceloc.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swind4(model::Sweep& m, fortran::Io& io, int idwmin, int idwmax,
                         const float* spcsig_, float wind10, float thetaw, float xis, float dd,
                         const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
                         const int* idcmax_, const float* ac2_, float& ufric, float* plwnds_,
                         int isstop, int iter, float* ustar_, float* zelen_, const float* spcdir_,
                         const bool* anywnd_, int it, float* tauwv_, float aiceloc);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swind4(model::Modules& m, fortran::Io& io, int idwmin, int idwmax, const float* spcsig_,
            float wind10, float thetaw, float xis, float dd, const float* kwave_, float* imatra_,
            float* genc0_, const int* idcmin_, const int* idcmax_, const float* ac2_, float& ufric,
            float* plwnds_, int isstop, int iter, float* ustar_, float* zelen_,
            const float* spcdir_, const bool* anywnd_, int it, float* tauwv_, float aiceloc);

}  // namespace barracuda::swan
