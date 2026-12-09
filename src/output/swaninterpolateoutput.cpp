// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanInterpolateOutput.ftn90.

#include "output/swaninterpolateoutput.hpp"

#include <cmath>
#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/tcross.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// FORMAT 10 and 20.
constexpr const char* kObstacleFormat = "(' Obstacle number : ', i4,'  has ', i4, ' corners')";
constexpr const char* kCornerFormat = "(' Corner number:', i4,'    Xp: ', e10.4, ' Yp: ', e11.4)";

}  // namespace

void swaninterpolateoutput(model::Modules& m, fortran::Io& io, float* foutp_, const float* x_,
                           const float* y_, const float* finp_, int mip, const int* kvert_,
                           float excval) {
    using model::SwanGridobjects;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanInterpolateOutput");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.ocpcomm4;
    const auto& g = m.swangriddata;
    const float pi = c3.pi;
    const fortran::ArrayView<const int, 1> kvert(kvert_, {mip});
    const fortran::ArrayView<const float, 1> finp(finp_, {g.nverts});
    const fortran::ArrayView<float, 1> foutp(foutp_, {mip});
    const fortran::ArrayView<const float, 1> x(x_, {mip});
    const fortran::ArrayView<const float, 1> y(y_, {mip});

    if (m.outp_data.lcompgrd && mip == g.nvertsg) {
        // FOUTP = FINP. gfortran's scalarizer takes the extent from FINP, the
        // first array it walks; in a serial run NVERTS = NVERTSG = MIP.
        for (int i = 1; i <= g.nverts; ++i) {
            foutp(i) = finp(i);
        }
        return;
    }

    // point to vertex and cell objects
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    // assign exception value to output quantity (possibly overwritten by
    // interpolated values)
    for (int ip = 1; ip <= mip; ++ip) {
        foutp(ip) = excval;
    }

    // SWAN's locals, which keep their values from one point to the next.
    int icell = 0;
    fortran::Fixed<int, 3> ivc;
    fortran::Fixed<int, 3> v;
    float th1 = 0.F;
    float th2 = 0.F;
    fortran::Fixed<float, 3> dxv;
    fortran::Fixed<float, 3> dyv;
    fortran::Fixed<float, 3> xv;
    fortran::Fixed<float, 3> yv;
    fortran::Fixed<float, 3> ww;
    fortran::Fixed<bool, 3> cross;
    float sumww = 0.F;
    // not used
    bool xonobst = false;

    // loop over all given points
    for (int ip = 1; ip <= mip; ++ip) {
        // assign vertex index of given point. SWOEXD's KVERT is undefined
        // where SwanFindPoint leaves it unset, on a grid without boundary
        // faces or with NaN vertex coordinates; SWAN reads VERT(KVERT) all
        // the same.
        const int ivert = kvert(ip);

        // if point not found, go to next point
        if (ivert < 0) {
            continue;
        }

        // if closest vertex is not active, go to next point
        if (!vert(ivert).active) {
            continue;
        }

        // determine direction of given point to closest vertex
        const float dxp = g.xcugrd(ivert) - x(ip);
        const float dyp = g.ycugrd(ivert) - y(ip);

        // if given point equals closest vertex, determine output quantity and
        // go to next point
        if (eqreal(m, io, dxp, 0.F) && eqreal(m, io, dyp, 0.F)) {
            foutp(ip) = finp(ivert);
            continue;
        }

        float th = math::atan2(dyp, dxp);

        bool cellfound = false;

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

        // if cell containing given point not found, give warning and go to
        // next point
        if (!cellfound) {
            fortran::Character<80> msgstr;
            fortran::write_internal(msgstr.span(), "(a,f12.4,a,f12.4,a)")
                << " No triangle containing point (" << x(ip) + c2.xoffs << "," << y(ip) + c2.yoffs
                << ") is found";
            msgerr(m, io, 1, msgstr.trimmed());
            continue;
        }

        // 2D linear interpolation on considered triangle is carried out only
        // if all vertices are active
        if (vert(v(1)).active && vert(v(2)).active && vert(v(3)).active) {
            // get coordinates of the vertices
            for (int k = 1; k <= 3; ++k) {
                xv(k) = g.xcugrd(v(k));
                yv(k) = g.ycugrd(v(k));
                cross(k) = false;
            }

            // determine difference in x and y of opposite side
            for (int k = 1; k <= 3; ++k) {
                ivc(2) = fortran::mod(k, 3) + 1;
                ivc(3) = fortran::mod(k + 1, 3) + 1;
                dxv(k) = xv(ivc(3)) - xv(ivc(2));
                dyv(k) = yv(ivc(3)) - yv(ivc(2));
            }

            // determine whether there is an obstacle between given point and
            // vertices, along the obstacles from FOBSTAC until NUMOBS or the
            // list's end
            if (c3.numobs > 0) {
                const auto& obstacles = m.m_obsta.fobstac;
                for (int jc = 1; jc <= c3.numobs; ++jc) {
                    const model::Obstdat& cobst = obstacles[static_cast<std::size_t>(jc - 1)];

                    const int numcor = cobst.ncrpts;
                    if (c4.itest >= 120) {
                        io.write(c4.printf, kObstacleFormat) << jc << numcor;
                    }

                    float xb = cobst.xcrp(1);
                    float yb = cobst.ycrp(1);
                    if (c4.itest >= 120) {
                        io.write(c4.printf, kCornerFormat) << 1 << xb + c2.xoffs << yb + c2.yoffs;
                    }

                    for (int l = 2; l <= numcor; ++l) {
                        const float xe = cobst.xcrp(l);
                        const float ye = cobst.ycrp(l);
                        if (c4.itest >= 120) {
                            io.write(c4.printf, kCornerFormat)
                                << l << xe + c2.xoffs << ye + c2.yoffs;
                        }

                        // loop over vertices
                        for (int k = 1; k <= 3; ++k) {
                            if (tcross(m, io, x(ip), xv(k), xb, xe, y(ip), yv(k), yb, ye,
                                       xonobst)) {
                                cross(k) = true;
                            }
                        }

                        xb = xe;
                        yb = ye;
                    }

                    // the next obstacle, if there is one
                    if (static_cast<std::size_t>(jc) >= obstacles.size()) {
                        break;
                    }
                }
            }

            // determine weighting coefficients
            bool obstcell = false;
            for (int k = 1; k <= 3; ++k) {
                if (cross(k)) {
                    ww(k) = 0.F;
                    obstcell = true;
                } else {
                    ivc(1) = k;
                    ivc(2) = fortran::mod(k, 3) + 1;
                    ivc(3) = fortran::mod(k + 1, 3) + 1;
                    ww(k) = (((x(ip) - xv(ivc(3))) * dyv(ivc(1))) -
                             ((y(ip) - yv(ivc(3))) * dxv(ivc(1)))) /
                            ((dxv(ivc(2)) * dyv(ivc(1))) - (dyv(ivc(2)) * dxv(ivc(1))));
                }
            }
            // SUM(ww) adds from zero in index order.
            if (obstcell) {
                sumww = ((0.F + ww(1)) + ww(2)) + ww(3);
            }

            // use weighting coefficients to determine interpolated output
            // quantity
            for (int k = 1; k <= 3; ++k) {
                if (obstcell) {
                    ww(k) = ww(k) / sumww;
                }
            }
            // SUM(ww(:)*finp(v(:))) adds from zero in index order.
            float total = 0.F;
            for (int k = 1; k <= 3; ++k) {
                total = total + (ww(k) * finp(v(k)));
            }
            foutp(ip) = total;
        }
    }
}

}  // namespace barracuda::swan
