// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanInterpolatePoint.ftn90.

#include "grid/swaninterpolatepoint.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/swanfindpoint.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

void swaninterpolatepoint(model::Modules& m, fortran::Io& io, float& foutp, float x, float y,
                          const float* finp_, float excval) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanInterpolatePoint");
    }
    const auto& c2 = m.swcomm2;
    const float pi = m.swcomm3.pi;
    const auto& g = m.swangriddata;
    const fortran::ArrayView<const float, 1> finp(finp_, {g.nverts});
    // point to vertex and cell objects
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    // assign exception value to output scalar (possibly overwritten by
    // interpolated value)
    foutp = excval;

    // find closest vertex for given point. SwanFindPoint leaves IVERT zero
    // only on a grid without boundary faces or with NaN vertex coordinates,
    // where SWAN would go on to read FINP(0).
    int ivert = 0;
    swanfindpoint(m, io, x, y, ivert);

    // if point not found, give warning and return
    if (ivert < 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,f12.4,a,f12.4,a)")
            << " Point (" << x + c2.xoffs << "," << y + c2.yoffs
            << ") not given in computational grid";
        msgerr(m, io, 1, msgstr.trimmed());
        return;
    }

    // if exception value found in closest vertex, return
    if (eqreal(m, io, finp(ivert), excval)) {
        return;
    }

    // determine direction of given point to closest vertex
    const float dxp = g.xcugrd(ivert) - x;
    const float dyp = g.ycugrd(ivert) - y;

    // if given point equals closest vertex, determine output quantity and
    // return
    if (eqreal(m, io, dxp, 0.F) && eqreal(m, io, dyp, 0.F)) {
        foutp = finp(ivert);
        return;
    }

    float th = math::atan2(dyp, dxp);

    bool cellfound = false;
    int icell = 0;
    fortran::Fixed<int, 3> v;
    float th1 = 0.F;
    float th2 = 0.F;

    // loop over cells around closest vertex
    const int noc = vert(ivert).noc;
    for (int jc = 1; jc <= noc; ++jc) {
        // get cell and its vertices
        icell = vert(ivert).cell(jc).atti(SwanGridobjects::cellid);

        v(1) = cell(icell).atti(SwanGridobjects::cellv1);
        v(2) = cell(icell).atti(SwanGridobjects::cellv2);
        v(3) = cell(icell).atti(SwanGridobjects::cellv3);

        // get directions of faces to closest vertex
        for (int k = 1; k <= 3; ++k) {
            if (v(k) == ivert) {
                th1 = cell(icell).geom(k).th1;
                th2 = cell(icell).geom(k).th2;
                break;
            }
        }

        // TH or TH2 NaN would loop forever, as in SWAN
        float thdiff = th - th2;
        while (!(std::abs(thdiff) <= pi)) {
            th = th - (fortran::sign(2.F, thdiff) * pi);
            thdiff = th - th2;
        }

        // is given point inside considered cell?
        float eps = 0.F;
        if (vert(ivert).atti(SwanGridobjects::vmarker) == 1) {
            // boundary vertex
            eps = pi / 360.F;
        } else {
            eps = 0.F;
        }

        if (th > th1 - eps && th <= th2 + eps) {
            cellfound = true;
            break;
        }
    }

    // if cell containing given point not found, give warning and return
    if (!cellfound) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,f12.4,a,f12.4,a)")
            << " No triangle containing point (" << x + c2.xoffs << "," << y + c2.yoffs
            << ") is found";
        msgerr(m, io, 1, msgstr.trimmed());
        return;
    }

    // determine output scalar in vertices
    const float phi1 = finp(v(1));
    const float phi2 = finp(v(2));
    const float phi3 = finp(v(3));

    // 2D linear interpolation on considered triangle is carried out only if
    // there are no exception values
    if (!eqreal(m, io, phi1, excval) && !eqreal(m, io, phi2, excval) &&
        !eqreal(m, io, phi3, excval)) {
        // determine centroid and area of found cell
        const float xc = cell(icell).attr(SwanGridobjects::cellcx);
        const float yc = cell(icell).attr(SwanGridobjects::cellcy);
        const float carea = cell(icell).attr(SwanGridobjects::cellarea);

        // determine output scalar in centroid
        const float phic = ((phi1 + phi2) + phi3) / 3.F;

        // determine translation vectors of found cell
        fortran::Fixed<float, 2> vec12;
        fortran::Fixed<float, 2> vec23;
        fortran::Fixed<float, 2> vec31;
        vec12(1) = g.xcugrd(v(2)) - g.xcugrd(v(1));
        vec12(2) = g.ycugrd(v(2)) - g.ycugrd(v(1));
        vec23(1) = g.xcugrd(v(3)) - g.xcugrd(v(2));
        vec23(2) = g.ycugrd(v(3)) - g.ycugrd(v(2));
        vec31(1) = g.xcugrd(v(1)) - g.xcugrd(v(3));
        vec31(2) = g.ycugrd(v(1)) - g.ycugrd(v(3));

        // determine gradient scalar vector inside found cell based on outward
        // normals, the translation vectors turned 90 degrees clockwise.
        // Fortran's unary minus takes the whole product: -A*B is -(A*B).
        float xgrs = ((vec23(2) * phi1) + (vec31(2) * phi2)) + (vec12(2) * phi3);
        float ygrs = (-(vec23(1) * phi1) - (vec31(1) * phi2)) - (vec12(1) * phi3);

        xgrs = -((0.5F * xgrs) / carea);
        ygrs = -((0.5F * ygrs) / carea);

        // determine output scalar inside considered triangle by means of 2D
        // interpolation using constant gradient scalar vector
        foutp = (phic + (xgrs * (x - xc))) + (ygrs * (y - yc));
    }
}

}  // namespace barracuda::swan
