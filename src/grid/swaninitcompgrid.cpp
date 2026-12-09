// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanInitCompGrid.ftn90 and SwanCheckGrid.ftn90.

#include "grid/swaninitcompgrid.hpp"

#include <array>
#include <cmath>
#include <new>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swaninitcompgrid(model::Modules& m, fortran::Io& io, bool* logcom_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanInitCompGrid");
    }
    const fortran::ArrayView<bool, 1> logcom(logcom_, {7});
    auto& g = m.swangriddata;
    auto& c3 = m.swcomm3;
    auto& ga = m.m_genarr;
    auto& par = m.m_parall;

    // check the grid
    swancheckgrid(m, io);

    // the action density at the vertices
    int istat = 0;
    if (!ga.ac2.allocated()) {
        try {
            ga.ac2.allocate({c3.mdc, c3.msc, g.nverts});
        } catch (const std::bad_alloc&) {
            istat = 1;
        }
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanInitCompGrid: array ac2 ");
        return;
    }
    ga.ac2.fill(0.F);
    logcom(6) = true;

    // the global grid, unless SWAN reads it partitioned
    if (!logcom(7)) {
        g.nvertsg = g.nverts;
        g.ncellsg = g.ncells;
    }

    // no arrays of a regular grid
    if (!ga.kgrpnt.allocated()) {
        ga.kgrpnt.allocate({0, 0});
    }
    if (!ga.kgrbnd.allocated()) {
        ga.kgrbnd.allocate({0});
    }

    c3.mcgrd = g.nverts;
    par.mcgrdgl = g.nvertsg;
    par.mxcgl = g.nvertsg;
    par.mycgl = 1;
}

void swancheckgrid(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanCheckGrid");
    }
    const auto& g = m.swangriddata;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const int itest = m.ocpcomm4.itest;
    const int printf = m.ocpcomm4.printf;
    const float degrad = m.swcomm3.degrad;

    // at least 4 cells around each interior vertex, and no more than 10
    // around any vertex
    bool badvertex = false;
    for (int i = 1; i <= g.nverts; ++i) {
        const int noc = vert(i).noc;
        if (noc > 0 && noc < 4 && g.vmark(i) == 0) {
            if (itest >= 30 && !badvertex) {
                io.write(printf, "(a)");
            }
            badvertex = true;
            if (itest >= 30) {
                io.write(printf, "(' ',i2,' cells around vertex ',i6)") << noc << i;
            }
        }
        if (noc > 10) {
            if (itest >= 30 && !badvertex) {
                io.write(printf, "(a)");
            }
            badvertex = true;
            if (itest >= 30) {
                io.write(printf, "(' ',i2,' cells around vertex ',i6)") << noc << i;
            }
        }
    }
    if (badvertex) {
        msgerr(m, io, 1, "number of cells around vertex is smaller than 4 or larger than 10");
    }

    // whether the triangles are acute, and that their angles are smaller
    // than 143 degrees
    bool acute = true;
    int j = 0;
    fortran::Character<80> msgstr;
    for (int i = 1; i <= g.ncells; ++i) {
        const int v1 = g.kvertc(1, i);
        const int v2 = g.kvertc(2, i);
        const int v3 = g.kvertc(3, i);
        const float xdif12 = g.xcugrd(v2) - g.xcugrd(v1);
        const float ydif12 = g.ycugrd(v2) - g.ycugrd(v1);
        const float xdif13 = g.xcugrd(v3) - g.xcugrd(v1);
        const float ydif13 = g.ycugrd(v3) - g.ycugrd(v1);
        const float xdif23 = g.xcugrd(v3) - g.xcugrd(v2);
        const float ydif23 = g.ycugrd(v3) - g.ycugrd(v2);
        const float len12 = (xdif12 * xdif12) + (ydif12 * ydif12);
        const float len13 = (xdif13 * xdif13) + (ydif13 * ydif13);
        const float len23 = (xdif23 * xdif23) + (ydif23 * ydif23);
        if (acute) {
            acute =
                ((len12 + len23) > len13) && ((len23 + len13) > len12) && ((len13 + len12) > len23);
        }
        const std::array<float, 3> cosphi{
            ((xdif12 * xdif13) + (ydif12 * ydif13)) / math::sqrt(len12 * len13),
            (-(xdif12 * xdif23) - (ydif12 * ydif23)) / math::sqrt(len12 * len23),
            ((xdif13 * xdif23) + (ydif13 * ydif23)) / math::sqrt(len13 * len23)};
        for (const float c : cosphi) {
            if (!(c > -0.8F) && itest >= 100) {
                if (j == 0) {
                    io.write(printf, "(a)");
                }
                fortran::write_internal(msgstr.span(), "(a,i6,a,f12.5,a)")
                    << "angle of cell no. " << i << " is " << (math::acos(c) / degrad)
                    << " degrees";
                msgerr(m, io, 1, msgstr.trimmed());
                j = 1;
            }
        }
    }
    if (acute) {
        msgerr(m, io, 0, "The grid contains solely acute triangles ");
    }
}

}  // namespace barracuda::swan
