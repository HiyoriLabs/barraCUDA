// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "kinematics/ng.hpp"

#include "command/ocpmix.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// NG for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void ng_body(M& m, fortran::Io& io, [[maybe_unused]] float sigma, float h_wdepth,
                          float dtilde, float zeta, float sbltm, float gamma, float wk, float& wkdr,
                          float& diss) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "NG");
    }

    const float dm = dtilde * sbltm;
    const float sh = math::sinh(dtilde);
    const float ch = math::cosh(dtilde);
    const float s = math::sin(dtilde);
    const float c = math::cos(dtilde);
    const float gm1 = gamma - 1.F;
    const float b1 =
        (((((gamma * ((((-(2.F * (gamma * gamma))) + 2.F * gamma) - 1.F) - zeta * zeta)) * sh) *
           ch) -
          ((gamma * gamma) * zeta) * ((ch * ch) + (sh * sh))) -
         ((gm1 * gm1) * zeta) * (((ch * ch) * (c * c)) + ((sh * sh) * (s * s)))) -
        (((2.F * gamma) * (1.F - gamma)) * ((zeta * ch) + (gamma * sh))) * c;
    const float b2 =
        (((gamma * ((((-(2.F * (gamma * gamma))) + 2.F * gamma) - 1.F) + zeta * zeta)) * s) * c) -
        (((2.F * gamma) * (1.F - gamma)) * ((zeta * sh) + (gamma * ch))) * s;
    const float v1 = (zeta * ch) + (gamma * sh);
    const float v2 = (zeta * sh) + (gamma * ch);
    const float b3 = ((v1 * v1) * (c * c)) + ((v2 * v2) * (s * s));
    const float br = (((wk * sbltm) * (b1 - b2)) / (2.F * b3)) + ((gamma * wk) * dm);
    [[maybe_unused]] const float bi = ((wk * sbltm) * (b1 + b2)) / (2.F * b3);
    const float brp = b1 / b3;
    const float bip = b2 / b3;

    diss = -(((sbltm * (brp + bip)) * (wk * wk)) /
             (math::sinh((2.F * wk) * h_wdepth) + (2.F * wk) * h_wdepth));
    wkdr = wk - ((br * wk) /
                 ((math::sinh(wk * h_wdepth) * math::cosh(wk * h_wdepth)) + (wk * h_wdepth)));
}

}  // namespace

BARRACUDA_HD void ng(model::Sweep& m, fortran::Io& io, float sigma, float h_wdepth, float dtilde,
                     float zeta, float sbltm, float gamma, float wk, float& wkdr, float& diss) {
    ng_body(m, io, sigma, h_wdepth, dtilde, zeta, sbltm, gamma, wk, wkdr, diss);
}

void ng(model::Modules& m, fortran::Io& io, float sigma, float h_wdepth, float dtilde, float zeta,
        float sbltm, float gamma, float wk, float& wkdr, float& diss) {
    ng_body(m, io, sigma, h_wdepth, dtilde, zeta, sbltm, gamma, wk, wkdr, diss);
}

}  // namespace barracuda::swan
