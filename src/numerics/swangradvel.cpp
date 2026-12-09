// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanGradVel.ftn90.

#include "numerics/swangradvel.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

namespace {

// The error at a centroid dual of no positive area around vertex ivert,
// which only the host gives: the CUDA backend refuses such a mesh.
#ifndef __CUDA_ARCH__
void dual_area_error(model::Modules& m, fortran::Io& io, int ivert) {
    fortran::Character<80> msgstr;
    fortran::write_internal(msgstr.span(), "(a,i5)")
        << " Area of centroid dual is negative or zero in vertex " << ivert;
    msgerr(m, io, 2, msgstr.trimmed());
}
#endif

}  // namespace

BARRACUDA_HD void swangradvel(model::Sweep& m, fortran::Io& io, const float* dep2_,
                              const float* ux2_, const float* uy2_, float& duxdx, float& duxdy,
                              float& duydx, float& duydy, int ivert) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGradVel");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const float depmin = c3.depmin;
    const int nverts = g.nverts();
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {nverts});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {nverts});

    duxdx = 0.F;
    duxdy = 0.F;
    duydx = 0.F;
    duydy = 0.F;

    // no frequency shift and no refraction
    if (c3.itfre == 0 && c3.irefr == 0) {
        return;
    }

    // the QC model
    if (c3.iqcm != 0) {
        return;
    }

    // a boundary vertex
    if (g.vmarker(ivert) == 1) {
        return;
    }

    double area = 0.;
    float dpmax = -99999.F;
    float dpmin = 99999.F;

    fortran::Fixed<int, 3> v;
    fortran::Fixed<float, 3> dloc;

    // Each cell around the vertex and the next cell counterclockwise: the
    // side between their centroids. A dry vertex in either ends the loop
    // with no gradients (SWAN's GOTO 10).
    const int noc = g.noc(ivert);
    for (int jc = 1; jc <= noc; ++jc) {
        const int icell = g.cellid(ivert, jc);
        v(1) = g.cellv(icell, 1);
        v(2) = g.cellv(icell, 2);
        v(3) = g.cellv(icell, 3);

        dloc(1) = dep2(v(1));
        dloc(2) = dep2(v(2));
        dloc(3) = dep2(v(3));

        if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
            duxdx = 0.F;
            duxdy = 0.F;
            duydx = 0.F;
            duydy = 0.F;
            return;
        }

        // SwanGradVel.f90:153 and 156 have no minss or maxss: nothing reads
        // DPMIN or DPMAX, whose test against DRAT SWAN leaves as a comment, so
        // GCC drops both lines, and the order of the operands is immaterial.
        const float dminc = fortran::minss(fortran::minss(dloc(1), dloc(2)), dloc(3));
        if (dminc < dpmin) {
            dpmin = dminc;
        }

        const float dmaxc = fortran::maxss(fortran::maxss(dloc(1), dloc(2)), dloc(3));
        if (dmaxc > dpmax) {
            dpmax = dmaxc;
        }

        // the centroid of the cell, and the current there
        const auto x0 = static_cast<double>(g.cellcx(icell));
        const auto y0 = static_cast<double>(g.cellcy(icell));

        const float ux0 = ((ux2(v(1)) + ux2(v(2))) + ux2(v(3))) / 3.F;

        const float uy0 = ((uy2(v(1)) + uy2(v(2))) + uy2(v(3))) / 3.F;

        // the next cell
        const int jcell = g.nextcell(ivert, jc);

        v(1) = g.cellv(jcell, 1);
        v(2) = g.cellv(jcell, 2);
        v(3) = g.cellv(jcell, 3);

        dloc(1) = dep2(v(1));
        dloc(2) = dep2(v(2));
        dloc(3) = dep2(v(3));

        if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
            duxdx = 0.F;
            duxdy = 0.F;
            duydx = 0.F;
            duydy = 0.F;
            return;
        }

        const auto x1 = static_cast<double>(g.cellcx(jcell));
        const auto y1 = static_cast<double>(g.cellcy(jcell));

        const float ux1 = ((ux2(v(1)) + ux2(v(2))) + ux2(v(3))) / 3.F;

        const float uy1 = ((uy2(v(1)) + uy2(v(2))) + uy2(v(3))) / 3.F;

        // twice the area of the dual, and the side's part of the gradients
        area = (area + (x0 * y1)) - (x1 * y0);

        duxdx = duxdx + ((ux0 + ux1) * static_cast<float>(y1 - y0));
        duydx = duydx + ((uy0 + uy1) * static_cast<float>(y1 - y0));

        duxdy = duxdy + ((ux0 + ux1) * static_cast<float>(x1 - x0));
        duydy = duydy + ((uy0 + uy1) * static_cast<float>(x1 - x0));
    }

    if (!(area > 0.)) {
        BARRACUDA_HOST_ONLY(m, dual_area_error(full, io, ivert));
        return;
    }

    duxdx = duxdx / static_cast<float>(area);
    duxdy = -(duxdy / static_cast<float>(area));
    duydx = duydx / static_cast<float>(area);
    duydy = -(duydy / static_cast<float>(area));

    // spherical coordinates: per metre
    if (c4.kspher > 0) {
        const float cslat = math::cos(c3.degrad * (g.y(ivert) + c2.yoffs));

        duxdx = duxdx / (cslat * c4.lendeg);
        duxdy = duxdy / c4.lendeg;
        duydx = duydx / (cslat * c4.lendeg);
        duydy = duydy / c4.lendeg;
    }
}

}  // namespace barracuda::swan
