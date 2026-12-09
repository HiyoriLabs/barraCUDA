#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CALC_SDS (SdsBabanin.f90): the whitecapping of Babanin et al. after Rogers
// et al. (2012) as a rate kds = Sds(f)/E(f) at the first nfreq frequencies f
// (Hz) of the spectrum edens E(f) (m2/Hz). Waves break where E exceeds the
// threshold ET = 2 pi Bnt / (cg k^3) of the first grid point of kwave and cg;
// the excess is normalised by ET with UPWARDS and by E otherwise. The
// inherent part is A1SDS f excess^P1SDS and, with A2SDS > 0, the cumulative
// part is A2SDS times the integral of excess^P2SDS over the frequencies up to
// f. anar_in and testfl are not used.
//
// INTEGRATE (SdsBabanin.f90), its helper: the trapezoidal integral ansnum of
// y over x from x(1) to x(np).

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void calc_sds(model::Sweep& m, int nfreq, fortran::ArrayView<const float, 1> edens,
                           fortran::ArrayView<const float, 1> f, fortran::ArrayView<float, 1> kds,
                           fortran::ArrayView<const float, 1> anar_in, bool testfl,
                           fortran::ArrayView<const float, 2> kwave,
                           fortran::ArrayView<const float, 2> cg);
#endif
// The overload that host code calls with the whole module state, which runs
// the routine on the module state itself, copying no Sweep.
void calc_sds(model::Modules& m, int nfreq, fortran::ArrayView<const float, 1> edens,
              fortran::ArrayView<const float, 1> f, fortran::ArrayView<float, 1> kds,
              fortran::ArrayView<const float, 1> anar_in, bool testfl,
              fortran::ArrayView<const float, 2> kwave, fortran::ArrayView<const float, 2> cg);

#if defined(__CUDACC__)
BARRACUDA_HD void integrate(model::Sweep& m, float& ansnum, fortran::ArrayView<const float, 1> x,
                            fortran::ArrayView<const float, 1> y, int np);
#endif
// The overload that host code calls with the whole module state, which runs
// the routine on the module state itself, copying no Sweep.
void integrate(model::Modules& m, float& ansnum, fortran::ArrayView<const float, 1> x,
               fortran::ArrayView<const float, 1> y, int np);

}  // namespace barracuda::swan
