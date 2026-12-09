// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/sinupt.hpp"

#include "command/ocpmix.hpp"
#include "grid/sinbtg.hpp"
#include "grid/sincmp.hpp"

namespace barracuda::swan {

void sinupt(model::Modules& m, fortran::Io& io, std::string_view psname, float xp, float yp,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "SINUPT");
    const model::Swcomm2& c2 = m.swcomm2;
    const int printf = m.ocpcomm4.printf;
    constexpr std::string_view format =
        "('       Set of output locations: ',A8,'  coordinates:', 2F12.2)";
    if (!sinbtg(m, io, xp, yp)) {
        msgerr(m, io, 1, "(corner)point outside bottom grid");
        io.write(printf, format) << psname << (xp + c2.xoffs) << (yp + c2.yoffs);
    }
    if (!sincmp(m, io, xp, yp, xcgrid_, ycgrid_, kgrpnt_, kgrbnd_)) {
        msgerr(m, io, 1, "(corner)point outside comp. grid");
        io.write(printf, format) << psname << (xp + c2.xoffs) << (yp + c2.yoffs);
    }
}

}  // namespace barracuda::swan
