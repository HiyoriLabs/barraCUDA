// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "output/evalf.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void evalf(model::Modules& m, fortran::Io& io, float xc, float yc, float& xvc, float& yvc,
           const float* xcgrid_, const float* ycgrid_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "EVALF");
    }
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});

    int i = static_cast<int>(xc);
    int j = static_cast<int>(yc);
    if (i == mxc) {
        i = i - 1;
    }
    if (j == myc) {
        j = j - 1;
    }
    const float t = xc - static_cast<float>(i);
    const float u = yc - static_cast<float>(j);
    float p1 = xcgrid(i, j);
    float p2 = xcgrid(i + 1, j);
    float p3 = xcgrid(i + 1, j + 1);
    float p4 = xcgrid(i, j + 1);
    xvc = ((((1.F - t) * (1.F - u)) * p1 + (t * (1.F - u)) * p2) + (t * u) * p3) +
          ((1.F - t) * u) * p4;
    p1 = ycgrid(i, j);
    p2 = ycgrid(i + 1, j);
    p3 = ycgrid(i + 1, j + 1);
    p4 = ycgrid(i, j + 1);
    yvc = ((((1.F - t) * (1.F - u)) * p1 + (t * (1.F - u)) * p2) + (t * u) * p3) +
          ((1.F - t) * u) * p4;
}

}  // namespace barracuda::swan
