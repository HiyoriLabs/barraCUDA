#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CALC_LFACTOR (SdsBabanin.f90): the factor lfactor_l that reduces the wind
// input s_in, extended to 10 Hz with an f^-2 tail, so that the total stress
// does not exceed the stress rho_a ufric^2 of the friction velocity, and the
// effective roughness length ze of the remaining wave stress. Where the
// unreduced stress is already lower, lfactor_l is 1 up to the last
// frequency and 0 beyond it, and ze is left as it was.
//
// CALC_TAU_TOTAL (SdsBabanin.f90), its helper: the total stress tau_total of
// the input s_in reduced by lfactor = min(1, exp((1 - U/c) reduc)), with the
// viscous stress tau_visc_x, tau_visc_y and the stress taux_l, tauy_l of the
// linear input. tau_sin_x and tau_sin_y return the stress of the reduced
// input alone.
//
// lfactor_frequencies: CALC_LFACTOR's count of frequencies NF_NEW, those of
// a grid of nf_old frequencies whose last is sigma_last, extended at the
// ratio 1 + frintf to the first above 10 Hz; -99 if the next 100 are all
// below. The CUDA backend sizes its scratch with it.

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD int lfactor_frequencies(int nf_old, float sigma_last, float frintf);

#if defined(__CUDACC__)
BARRACUDA_HD void calc_lfactor(model::Sweep& m, fortran::Io& io, float taux_linear,
                               float tauy_linear, fortran::ArrayView<float, 1> lfactor_l,
                               fortran::ArrayView<const float, 2> s_in, float ufric,
                               fortran::ArrayView<const float, 1> pwind, float ddir_rad,
                               fortran::ArrayView<const float, 1> sigma_s, float frintf,
                               fortran::ArrayView<const float, 1> cinv_s, float grav, float wind10,
                               bool testfl, fortran::ArrayView<const float, 2> spcdir,
                               bool vector_tau, bool true_u10, float ctheta_wind, float stheta_wind,
                               float& ze);
#endif
// The overload that host code calls with the whole module state, which runs
// the routine on the module state itself, copying no Sweep.
void calc_lfactor(model::Modules& m, fortran::Io& io, float taux_linear, float tauy_linear,
                  fortran::ArrayView<float, 1> lfactor_l, fortran::ArrayView<const float, 2> s_in,
                  float ufric, fortran::ArrayView<const float, 1> pwind, float ddir_rad,
                  fortran::ArrayView<const float, 1> sigma_s, float frintf,
                  fortran::ArrayView<const float, 1> cinv_s, float grav, float wind10, bool testfl,
                  fortran::ArrayView<const float, 2> spcdir, bool vector_tau, bool true_u10,
                  float ctheta_wind, float stheta_wind, float& ze);

BARRACUDA_HD void calc_tau_total(
    model::Sweep& m, fortran::Io& io, float& tau_total, fortran::ArrayView<float, 1> lfactor,
    float reduc, fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau, bool true_u10,
    float ufric, float tau_visc_x, float tau_visc_y, float& tau_sin_x, float& tau_sin_y,
    float taux_l, float tauy_l, fortran::ArrayView<const float, 1> sigma, bool testfl);
// The overload that host code calls with the whole module state, which runs
// the routine on the module state itself, copying no Sweep.
void calc_tau_total(model::Modules& m, fortran::Io& io, float& tau_total,
                    fortran::ArrayView<float, 1> lfactor, float reduc,
                    fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
                    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
                    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau,
                    bool true_u10, float ufric, float tau_visc_x, float tau_visc_y,
                    float& tau_sin_x, float& tau_sin_y, float taux_l, float tauy_l,
                    fortran::ArrayView<const float, 1> sigma, bool testfl);

}  // namespace barracuda::swan
