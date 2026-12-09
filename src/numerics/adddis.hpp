#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ADDDIS (swancom5.ftn): adds to the energy budgets of the current point,
// kcgrd(1), the dissipation, generation, redistribution, propagation and
// radiation-stress contributions of the bins of the sweep, anybin, and
// clears the propagation matrix coefficients imatla, imatua, imat5l and
// imat6u.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void adddis(model::Modules& m, fortran::Io& io, float* dissxy_, float* leakxy_, const float* ac2_,
            const bool* anybin_, const float* disc0_, const float* disc1_, const float* genc0_,
            const float* genc1_, const float* redc0_, const float* redc1_, const float* trac0_,
            const float* trac1_, float* imatla_, float* imatua_, float* imat5l_, float* imat6u_,
            float* dsxbot_, float* dsxsrf_, float* dsxwcp_, float* dsxveg_, float* dsxtur_,
            float* dsxmud_, float* dsxice_, float* dsxswl_, float* gsxwnd_, float* genrxy_,
            float* rsxqua_, float* rsxtri_, float* rsxbra_, float* rsxsqc_, float* redsxy_,
            float* tsxgeo_, float* tsxspt_, float* tsxsps_, float* tranxy_, const float* leakc1_,
            float* radsxy_, const float* spcsig_);

#if defined(__CUDACC__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
// From the sweep, in the CUDA backend's diagnostic device image, which SWOMPU
// calls through BARRACUDA_HOST_OR_DIAGNOSTIC: every lane of the point's warp
// makes the sums, and lane 0 alone adds them to the point's budgets.
__device__ void adddis(model::Sweep& m, fortran::Io& io, float* dissxy_, float* leakxy_,
                       const float* ac2_, const bool* anybin_, const float* disc0_,
                       const float* disc1_, const float* genc0_, const float* genc1_,
                       const float* redc0_, const float* redc1_, const float* trac0_,
                       const float* trac1_, float* imatla_, float* imatua_, float* imat5l_,
                       float* imat6u_, float* dsxbot_, float* dsxsrf_, float* dsxwcp_,
                       float* dsxveg_, float* dsxtur_, float* dsxmud_, float* dsxice_,
                       float* dsxswl_, float* gsxwnd_, float* genrxy_, float* rsxqua_,
                       float* rsxtri_, float* rsxbra_, float* rsxsqc_, float* redsxy_,
                       float* tsxgeo_, float* tsxspt_, float* tsxsps_, float* tranxy_,
                       const float* leakc1_, float* radsxy_, const float* spcsig_);
#endif

}  // namespace barracuda::swan
