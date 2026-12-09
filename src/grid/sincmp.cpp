// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/sincmp.hpp"

#include "command/ocpmix.hpp"
#include "grid/cvmesh.hpp"
#include "grid/swanfindpoint.hpp"

namespace barracuda::swan {

bool sincmp(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "SINCMP");
    const model::Swcomm3& c3 = m.swcomm3;
    const int optg = m.swcomm2.optg;

    // SWAN leaves SINCMP undefined for other values of OPTG, which it never
    // has.
    bool sincmp = false;
    float xc = 0.F;
    float yc = 0.F;
    if (optg == 1) {
        xc = ((xp - c3.xpc) * c3.cospc) + ((yp - c3.ypc) * c3.sinpc);
        yc = -((xp - c3.xpc) * c3.sinpc) + ((yp - c3.ypc) * c3.cospc);
        sincmp = true;
        const float ctol = 0.01F * (c3.xclen + c3.yclen);
        if (xc < -ctol) {
            sincmp = false;
        }
        if (xc > c3.xclen + ctol) {
            sincmp = false;
        }
        if (yc < -ctol) {
            sincmp = false;
        }
        if (yc > c3.yclen + ctol) {
            sincmp = false;
        }
    } else if (optg == 3) {
        cvmesh(m, io, xp, yp, xc, yc, kgrpnt_, xcgrid_, ycgrid_, kgrbnd_);
        sincmp = true;
        if (xc < -0.01F) {
            sincmp = false;
        }
        if (xc > static_cast<float>(c3.mxc - 1) + 0.01F) {
            sincmp = false;
        }
        if (yc < -0.01F) {
            sincmp = false;
        }
        if (yc > static_cast<float>(c3.myc - 1) + 0.01F) {
            sincmp = false;
        }
    } else if (optg == 5) {
        sincmp = true;
        int k = 0;
        swanfindpoint(m, io, xp, yp, k);
        if (k < 0) {
            sincmp = false;
        }
    }
    if (m.m_parall.parll && !sincmp) {
        if (xp >= c3.xcgmin && xp <= c3.xcgmax && yp >= c3.ycgmin && yp <= c3.ycgmax) {
            sincmp = true;
        }
    }
    return sincmp;
}

}  // namespace barracuda::swan
