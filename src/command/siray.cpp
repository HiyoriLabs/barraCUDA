// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/siray.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

int siray(model::Modules& m, fortran::Io& io, float dp, float xp1, float yp1, float xp2, float yp2,
          float& xx, float& yy, bool botdep, const float* botlev_, const float* watlev_) {
    static int ient = 0;
    strace(m, io, ient, "SIRAY");
    const auto& c2 = m.swcomm2;
    const auto& c4 = m.ocpcomm4;

    int result = 0;
    float difdep = 1e+10F;
    // swanpre2.f:2186: minss, DYG(1) the source.
    const float dstep = fortran::minss(c2.dxg(1), c2.dyg(1));
    const float raylen = math::sqrt((xp2 - xp1) * (xp2 - xp1) + (yp2 - yp1) * (yp2 - yp1));
    // INT truncates.
    const float steps = 1.5F * raylen / dstep + 0.5F;
    const int nstep = 1 + static_cast<int>(steps);
    // JDMINMAX stays undefined in SWAN when no scan point comes nearer to DP
    // than 1e10, as with DP's default -1e10; the port takes 0.
    int jdminmax = 0;
    float x2 = 0.F;
    float y2 = 0.F;
    float d2 = 0.F;
    bool crossed = false;
    for (int jj = 0; jj <= nstep; ++jj) {
        const float x3 = xp1 + static_cast<float>(jj) * (xp2 - xp1) / static_cast<float>(nstep);
        const float y3 = yp1 + static_cast<float>(jj) * (yp2 - yp1) / static_cast<float>(nstep);
        float d3 = 0.F;
        if (botdep) {
            d3 = svalqi(m, io, x3, y3, 1, botlev_, 1, 0, 0);
        } else {
            d3 = svalqi(m, io, x3, y3, 1, botlev_, 1, 0, 0) + m.swcomm3.wlev;
            if (c2.leds(7) >= 2) {
                d3 = d3 + svalqi(m, io, x3, y3, 7, watlev_, 1, 0, 0);
            }
        }
        if (c4.itest >= 160) {
            io.write(c4.prtest, "(' SIRAY, scan point', 2(1X,F8.0), 1X, F8.2)")
                << x3 + c2.xoffs << y3 + c2.yoffs << d3;
        }
        if (std::abs(d3 - dp) < difdep) {
            difdep = std::abs(d3 - dp);
            jdminmax = jj;
        }
        if (jj > 0 && (dp - d2) * (dp - d3) <= 0.F) {
            if (eqreal(m, io, d2, d3)) {
                xx = x2;
                yy = y2;
            } else {
                xx = x2 + (x3 - x2) * (d2 - dp) / (d2 - d3);
                yy = y2 + (y3 - y2) * (d2 - dp) / (d2 - d3);
            }
            result = 1;
            crossed = true;
            break;
        }
        x2 = x3;
        y2 = y3;
        d2 = d3;
    }
    if (!crossed) {
        // No crossing: the scan point nearest to DP, which the caller ignores.
        xx = xp1 + static_cast<float>(jdminmax) * (xp2 - xp1) / static_cast<float>(nstep);
        yy = yp1 + static_cast<float>(jdminmax) * (yp2 - yp1) / static_cast<float>(nstep);
    }
    if (c4.itest >= 140) {
        io.write(c4.prtest, "(' SIRAY, result ', 2(1X,F8.0))") << xx + c2.xoffs << yy + c2.yoffs;
    }
    return result;
}

}  // namespace barracuda::swan
