// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanCreateEdges.ftn90.

#include "grid/swancreateedges.hpp"

#include <new>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swancreateedges(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanCreateEdges");
    }
    auto& g = m.swangriddata;
    const int nverts = g.nverts;

    const int maxnf = 3 * g.ncells;

    int istat = 0;
    if (!g.kvertf.allocated()) {
        try {
            g.kvertf.allocate({2, maxnf});
        } catch (const std::bad_alloc&) {
            istat = 1;
        }
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanCreateEdges: array kvertf ");
        return;
    }
    g.kvertf.fill(0);

    fortran::Array<int, 1> cntv1;
    fortran::Array<int, 1> cntv2;
    fortran::Array<int, 2> iflist1;
    fortran::Array<int, 2> iflist2;
    cntv1.allocate({nverts}, 0);
    cntv2.allocate({nverts}, 0);
    iflist1.allocate({nverts, 10}, -1);
    iflist2.allocate({nverts, 10}, -2);

    g.nfaces = 0;

    for (int j = 1; j <= g.ncells; ++j) {
        int v1 = g.kvertc(1, j);
        int v2 = g.kvertc(2, j);
        const int v3 = g.kvertc(3, j);

        // the faces of the cell, counterclockwise
        fortran::Fixed<int, 2, 3> vf;
        vf(1, 1) = v2;
        vf(2, 1) = v3;
        vf(1, 2) = v3;
        vf(2, 2) = v1;
        vf(1, 3) = v1;
        vf(2, 3) = v2;

        for (int k = 1; k <= 3; ++k) {
            v1 = vf(1, k);
            v2 = vf(2, k);

            // whether another cell has this face already, either way
            bool facefound = false;
            for (int mm = 1; mm <= 10 && !facefound; ++mm) {
                const int iface = iflist1(v1, mm);
                for (int n = 1; n <= 10; ++n) {
                    if (iflist2(v2, n) == iface) {
                        facefound = true;
                        break;
                    }
                }
            }
            if (!facefound) {
                for (int n = 1; n <= 10 && !facefound; ++n) {
                    const int iface = iflist2(v1, n);
                    for (int mm = 1; mm <= 10; ++mm) {
                        if (iflist1(v2, mm) == iface) {
                            facefound = true;
                            break;
                        }
                    }
                }
            }
            if (facefound) {
                continue;
            }

            g.nfaces = g.nfaces + 1;
            if (g.nfaces > maxnf) {
                msgerr(m, io, 4,
                       "inconsistency found in SwanCreateEdges: more than maximum allowable "
                       "faces found ");
                return;
            }

            int mm = cntv1(v1) + 1;
            if (mm > 10) {
                msgerr(m, io, 4, "SwanCreateEdges: more than 10 faces around vertex ");
                return;
            }
            cntv1(v1) = mm;
            iflist1(v1, mm) = g.nfaces;

            mm = cntv2(v2) + 1;
            if (mm > 10) {
                msgerr(m, io, 4, "SwanCreateEdges: more than 10 faces around vertex ");
                return;
            }
            cntv2(v2) = mm;
            iflist2(v2, mm) = g.nfaces;

            g.kvertf(1, g.nfaces) = v1;
            g.kvertf(2, g.nfaces) = v2;
        }
    }
}

}  // namespace barracuda::swan
