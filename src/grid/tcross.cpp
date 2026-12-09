// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/tcross.hpp"

#include <cmath>
#include <limits>

#include "command/ocpmix.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

#ifndef __CUDA_ARCH__
int& detail::tcross_entries() {
    static int ient = 0;
    return ient;
}
#endif

namespace {

// TCROSS for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in SWTRCF on a device. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD bool tcross_body(M& m, fortran::Io& io, float x1, float x2, float x3, float x4,
                              float y1, float y2, float y3, float y4, bool& x1onobst) {
#ifdef __CUDA_ARCH__
    static int ient = 0;
#else
    int& ient = detail::tcross_entries();
#endif
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "TCROSS");
    }
    constexpr float epsilon = std::numeric_limits<float>::epsilon();
    constexpr float tiny = std::numeric_limits<float>::min();

    float eps = epsilon * math::sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    if (eps == 0.F) {
        eps = tiny;
    }
    float a = x2 - x1;
    float b = 0.F;
    float c = 0.F;
    float d = 0.F;
    float e = 0.F;
    float f = 0.F;
    if (std::abs(a) > tiny) {
        b = x4 - x3;
        c = x3 - x1;
        d = y2 - y1;
        e = y4 - y3;
        f = y3 - y1;
    } else {
        a = x4 - x3;
        b = x2 - x1;
        c = x1 - x3;
        d = y4 - y3;
        e = y2 - y1;
        f = y1 - y3;
    }
    const float div1 = ((a * e) - (d * b));
    float miu = 0.F;
    float lmbd = 0.F;
    if ((std::abs(div1) <= tiny) || (std::abs(a) <= tiny)) {
        miu = -1.F;
        lmbd = -1.F;
    } else {
        miu = ((d * c) - (a * f)) / div1;
        lmbd = (c + (b * miu)) / a;
    }
    if (miu >= 0.F && miu <= 1.F && lmbd >= 0.F && lmbd <= 1.F) {
        x1onobst =
            (lmbd <= eps && std::abs(x2 - x1) > eps) || (miu <= eps && std::abs(x2 - x1) <= eps);
        if (m.ocpcomm4.itest >= 120) {
            io.write(m.ocpcomm4.printf,
                     "(' Obstacle crossing  :',/,"
                     "' Coordinates of comp grid points and corners of obstacle:',/,"
                     "' P1(',E10.4,',',E10.4,')',' P2(',E10.4,',',E10.4,')',/,"
                     "' P3(',E10.4,',',E10.4,')',' P4(',E10.4,',',E10.4,')')")
                << x1 << y1 << x2 << y2 << x3 << y3 << x4 << y4;
        }
        return true;
    }
    return false;
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD bool tcross(model::Sweep& m, fortran::Io& io, float x1, float x2, float x3, float x4,
                         float y1, float y2, float y3, float y4, bool& x1onobst) {
    return tcross_body(m, io, x1, x2, x3, x4, y1, y2, y3, y4, x1onobst);
}
#endif

bool tcross(model::Modules& m, fortran::Io& io, float x1, float x2, float x3, float x4, float y1,
            float y2, float y3, float y4, bool& x1onobst) {
    return tcross_body(m, io, x1, x2, x3, x4, y1, y2, y3, y4, x1onobst);
}

}  // namespace barracuda::swan
