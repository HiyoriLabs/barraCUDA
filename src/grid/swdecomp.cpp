// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "grid/swdecomp.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/unported.hpp"

namespace barracuda::swan {

void swdecomp(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWDECOMP");
    }
    model::MParall& p = m.m_parall;
    model::Swcomm3& c3 = m.swcomm3;

    // --- allocate and initialize array for block administration
    if (!p.iblkad.allocated()) {
        p.iblkad.allocate({41 + (20 * std::max(c3.mxc, c3.myc))});
    }
    p.iblkad.fill(0);

    // --- store the original values of MXC, MYC and MCGRD of
    //     global computational grid
    p.mxcgl = c3.mxc;
    p.mycgl = c3.myc;
    p.mcgrdgl = c3.mcgrd;
    p.mxf = 1;
    p.mxl = c3.mxc;
    p.myf = 1;
    p.myl = c3.myc;
    p.lmxf = p.mxf == 1;
    p.lmxl = p.mxl == p.mxcgl;
    p.lmyf = p.myf == 1;
    p.lmyl = p.myl == p.mycgl;

    // --- if not parallel, return
    if (!p.parll) {
        return;
    }

    // --- carry out the partitioning of the SWAN computational grid
    fortran::Array<int, 2> ipown({c3.mxc, c3.myc}, 0);
    fortran::unported("SWPARTIT");
    if (stpnow(m, io)) {
        return;
    }

    // --- carry out the block administration
    fortran::unported("SWBLADM");
    if (stpnow(m, io)) {
        return;
    }

    // --- compute MXC, MYC and MCGRD for each subdomain
    c3.mxc = p.mxl - p.mxf + 1;
    c3.myc = p.myl - p.myf + 1;

    c3.mcgrd = 1;
    for (int ix = p.mxf; ix <= p.mxl; ++ix) {
        for (int iy = p.myf; iy <= p.myl; ++iy) {
            if (p.kgrpgl(ix, iy) != 1) {
                c3.mcgrd = c3.mcgrd + 1;
            }
        }
    }

    ipown.deallocate();
}

}  // namespace barracuda::swan
