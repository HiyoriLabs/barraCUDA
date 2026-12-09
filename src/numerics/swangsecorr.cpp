// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanGSECorr.ftn90.

#include "numerics/swangsecorr.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swangsecorr(model::Sweep& m, fortran::Io& io, float* rhs_, const float* ac2_,
                              const float* cgo_, const float* spcdir_, const int* idcmin_,
                              const int* idcmax_, int isslow, int isstop, float* trac0_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGSECorr");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, g.nverts()});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, c3.icmax});
    const fortran::ArrayView<float, 2> rhs(rhs_, {mdc, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});

    const int ivert = g.vs(1);

    // no GSE correction in boundary vertex
    if (g.vmarker(ivert) == 1) {
        return;
    }

    const float cslat = math::cos(c3.degrad * (g.y(ivert) + m.swcomm2.yoffs));

    // vertices in present cell
    fortran::Fixed<int, 3> v;

    // Each frequency on one lane, as in STRSXY. V is the lane's own.
    fortran::do_concurrent(isslow, isstop, [&](int is) {
        // calculate waveage-dependent diffusion coefficients in polar
        // coordinates
        float dcg = 0.F;
        if (is == 1) {
            dcg = std::abs(cgo(is + 1, 1) - cgo(is, 1));
        } else if (is == isstop) {
            dcg = std::abs(cgo(is, 1) - cgo(is - 1, 1));
        } else {
            dcg = 0.5F * std::abs(cgo(is + 1, 1) - cgo(is - 1, 1));
        }

        const float dss = ((dcg * dcg) * c4.wavage) / 12.F;
        const float dnn = (((cgo(is, 1) * c3.ddir) * (cgo(is, 1) * c3.ddir)) * c4.wavage) / 12.F;

        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            // calculate diffusion coefficients in Cartesian coordinates
            const float dxx = (dss * spcdir(id, 4)) + (dnn * spcdir(id, 6));
            const float dyy = (dss * spcdir(id, 6)) + (dnn * spcdir(id, 4));
            const float dxy = (dss - dnn) * spcdir(id, 5);

            // compute contribution to the diffusion terms in present vertex
            double carea = 0.;
            float dgxdx = 0.F;
            float dgydy = 0.F;

            // loop over cells around considered vertex
            const int noc = g.noc(ivert);
            for (int jc = 1; jc <= noc; ++jc) {
                // get present cell and its vertices
                const int icell = g.cellid(ivert, jc);

                v(1) = g.cellv(icell, 1);
                v(2) = g.cellv(icell, 2);
                v(3) = g.cellv(icell, 3);

                // determine centroid and area of present cell
                const auto x0 = static_cast<double>(g.cellcx(icell));
                const auto y0 = static_cast<double>(g.cellcy(icell));
                const float area0 = g.cellarea(icell);

                // determine derivatives of action density inside present cell
                float dac2dx = (0.5F * (((ac2(id, is, v(1)) * (g.ycugrd(v(2)) - g.ycugrd(v(3)))) +
                                         (ac2(id, is, v(2)) * (g.ycugrd(v(3)) - g.ycugrd(v(1))))) +
                                        (ac2(id, is, v(3)) * (g.ycugrd(v(1)) - g.ycugrd(v(2)))))) /
                               area0;

                float dac2dy = (0.5F * (((ac2(id, is, v(1)) * (g.xcugrd(v(3)) - g.xcugrd(v(2)))) +
                                         (ac2(id, is, v(2)) * (g.xcugrd(v(1)) - g.xcugrd(v(3))))) +
                                        (ac2(id, is, v(3)) * (g.xcugrd(v(2)) - g.xcugrd(v(1)))))) /
                               area0;

                // in case of spherical coordinates, transform back to
                // Cartesian coordinates
                if (c4.kspher > 0) {
                    dac2dx = dac2dx / (cslat * c4.lendeg);
                    dac2dy = dac2dy / c4.lendeg;
                }

                // determine diffusion gradients in centroid of present cell
                const float dgx0 = (dxx * dac2dx) + (dxy * dac2dy);
                const float dgy0 = (dxy * dac2dx) + (dyy * dac2dy);

                // get next cell in counterclockwise direction
                const int jcell = g.nextcell(ivert, jc);

                v(1) = g.cellv(jcell, 1);
                v(2) = g.cellv(jcell, 2);
                v(3) = g.cellv(jcell, 3);

                // determine centroid and area of next cell
                const auto x1 = static_cast<double>(g.cellcx(jcell));
                const auto y1 = static_cast<double>(g.cellcy(jcell));
                const float area1 = g.cellarea(jcell);

                // determine derivatives of action density inside next cell
                dac2dx = (0.5F * (((ac2(id, is, v(1)) * (g.ycugrd(v(2)) - g.ycugrd(v(3)))) +
                                   (ac2(id, is, v(2)) * (g.ycugrd(v(3)) - g.ycugrd(v(1))))) +
                                  (ac2(id, is, v(3)) * (g.ycugrd(v(1)) - g.ycugrd(v(2)))))) /
                         area1;

                dac2dy = (0.5F * (((ac2(id, is, v(1)) * (g.xcugrd(v(3)) - g.xcugrd(v(2)))) +
                                   (ac2(id, is, v(2)) * (g.xcugrd(v(1)) - g.xcugrd(v(3))))) +
                                  (ac2(id, is, v(3)) * (g.xcugrd(v(2)) - g.xcugrd(v(1)))))) /
                         area1;

                // in case of spherical coordinates, transform back to
                // Cartesian coordinates
                if (c4.kspher > 0) {
                    dac2dx = dac2dx / (cslat * c4.lendeg);
                    dac2dy = dac2dy / c4.lendeg;
                }

                // determine diffusion gradients in centroid of next cell
                const float dgx1 = (dxx * dac2dx) + (dxy * dac2dy);
                const float dgy1 = (dxy * dac2dx) + (dyy * dac2dy);

                // compute contribution to area of centroid dual
                carea = (carea + (x0 * y1)) - (x1 * y0);

                // compute contribution to x-gradient of x-diffusion gradient
                // in centroid dual
                dgxdx = dgxdx + ((dgx0 + dgx1) * static_cast<float>(y1 - y0));

                // compute contribution to y-gradient of y-diffusion gradient
                // in centroid dual
                dgydy = dgydy + ((dgy0 + dgy1) * static_cast<float>(x0 - x1));
            }

            // add diffusion terms to the right-hand side of the action
            // balance equation
            if (carea > 0.) {
                dgxdx = dgxdx / static_cast<float>(carea);
                dgydy = dgydy / static_cast<float>(carea);

                // in case of spherical coordinates, transform back to
                // Cartesian coordinates
                if (c4.kspher > 0) {
                    dgxdx = dgxdx / (cslat * c4.lendeg);
                    dgydy = dgydy / c4.lendeg;
                }

                rhs(id, is) = (rhs(id, is) + dgxdx) + dgydy;
                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 1) = (trac0(id, is, 1) - dgxdx) - dgydy;
                }
            }
        }
    });
}

}  // namespace barracuda::swan
