// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanGradDepthorK.ftn90.

#include "numerics/swangraddepthork.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/character.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "kinematics/kscip2.hpp"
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

BARRACUDA_HD void swangraddepthork(model::Sweep& m, fortran::Io& io, const float* dep2_,
                                   const float* mudl2_, const float* spcsig_, float& dhdx,
                                   float& dhdy, float* dkdx_, float* dkdy_, int ivert) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGradDepthorK");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int msc = c3.msc;
    const float depmin = c3.depmin;
    const int nverts = g.nverts();
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<const float, 1> mudl2(mudl2_, {nverts});
    const fortran::ArrayView<float, 1> dkdx(dkdx_, {msc});
    const fortran::ArrayView<float, 1> dkdy(dkdy_, {msc});

    dhdx = 0.F;
    dhdy = 0.F;

    fortran::do_concurrent(1, msc, [&](int is) { dkdx(is) = 0.F; });
    fortran::do_concurrent(1, msc, [&](int is) { dkdy(is) = 0.F; });

    // no frequency shift and no refraction
    if ((c3.itfre == 0 || c3.icur == 0) && c3.irefr == 0) {
        return;
    }

    // a boundary vertex
    if (g.vmarker(ivert) == 1) {
        return;
    }
    const int noc = g.noc(ivert);

    fortran::Fixed<int, 3> v;
    fortran::Fixed<float, 3> dloc;
    // The mud layer at the vertices of a cell, which the next cell keeps
    // without VARMUD.
    fortran::Fixed<float, 3> dm;

    // the depth gradient
    if ((c3.irefr != 0 && static_cast<int>(c3.pnums(32)) == 0) || (c3.itfre != 0 && c3.icur != 0)) {
        double area = 0.;
        float dpmax = -99999.F;
        float dpmin = 99999.F;

        // Each cell around the vertex and the next cell counterclockwise:
        // the side between their centroids. A dry vertex in either ends the
        // loop with no gradient (SWAN's GOTO 10).
        bool dry = false;
        for (int jc = 1; jc <= noc; ++jc) {
            const int icell = g.cellid(ivert, jc);
            v(1) = g.cellv(icell, 1);
            v(2) = g.cellv(icell, 2);
            v(3) = g.cellv(icell, 3);

            dloc(1) = dep2(v(1));
            dloc(2) = dep2(v(2));
            dloc(3) = dep2(v(3));

            if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
                dry = true;
                break;
            }

            // SwanGradDepthorK.f90:154 and 157 have no minss or maxss: nothing
            // reads DPMIN or DPMAX, whose test against DRAT SWAN leaves as a
            // comment, so GCC drops both lines, and the order of the operands
            // is immaterial.
            const float dminc = fortran::minss(fortran::minss(dloc(1), dloc(2)), dloc(3));
            if (dminc < dpmin) {
                dpmin = dminc;
            }

            const float dmaxc = fortran::maxss(fortran::maxss(dloc(1), dloc(2)), dloc(3));
            if (dmaxc > dpmax) {
                dpmax = dmaxc;
            }

            // the centroid of the cell, and its depth
            const auto x0 = static_cast<double>(g.cellcx(icell));
            const auto y0 = static_cast<double>(g.cellcy(icell));

            const float h0 = ((dloc(1) + dloc(2)) + dloc(3)) / 3.F;

            // the next cell
            const int jcell = g.nextcell(ivert, jc);

            v(1) = g.cellv(jcell, 1);
            v(2) = g.cellv(jcell, 2);
            v(3) = g.cellv(jcell, 3);

            dloc(1) = dep2(v(1));
            dloc(2) = dep2(v(2));
            dloc(3) = dep2(v(3));

            if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
                dry = true;
                break;
            }

            const auto x1 = static_cast<double>(g.cellcx(jcell));
            const auto y1 = static_cast<double>(g.cellcy(jcell));

            const float h1 = ((dloc(1) + dloc(2)) + dloc(3)) / 3.F;

            // twice the area of the dual, and the side's part of the gradient
            area = (area + (x0 * y1)) - (x1 * y0);

            dhdx = dhdx + ((h0 + h1) * static_cast<float>(y1 - y0));

            dhdy = dhdy + ((h0 + h1) * static_cast<float>(x1 - x0));
        }

        if (dry) {
            dhdx = 0.F;
            dhdy = 0.F;
        } else {
            if (!(area > 0.)) {
                BARRACUDA_HOST_ONLY(m, dual_area_error(full, io, ivert));
                return;
            }

            dhdx = dhdx / static_cast<float>(area);
            dhdy = -(dhdy / static_cast<float>(area));

            // spherical coordinates: per metre
            if (c4.kspher > 0) {
                const float cslat = math::cos(c3.degrad * (g.y(ivert) + c2.yoffs));

                dhdx = dhdx / (cslat * c4.lendeg);
                dhdy = dhdy / c4.lendeg;
            }
        }
    }

    // the wave number gradient
    if (c3.irefr != 0 && static_cast<int>(c3.pnums(32)) == 1) {
        double area = 0.;
        float dpmax = -99999.F;
        float dpmin = 99999.F;
        // KSCIP1's and KSCIP2's other results, which nothing reads.
        fortran::Automatic<float, 1> arr({msc});
        fortran::Automatic<float, 1> k0({msc});
        fortran::Automatic<float, 1> k1({msc});
        fortran::Automatic<float, 2> kloc({msc, 3});

        // as above, SWAN's GOTO 30 for a dry vertex
        bool dry = false;
        for (int jc = 1; jc <= noc; ++jc) {
            const int icell = g.cellid(ivert, jc);
            v(1) = g.cellv(icell, 1);
            v(2) = g.cellv(icell, 2);
            v(3) = g.cellv(icell, 3);

            dloc(1) = dep2(v(1));
            dloc(2) = dep2(v(2));
            dloc(3) = dep2(v(3));

            if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
                dry = true;
                break;
            }

            // SwanGradDepthorK.f90:262 and 265 have no minss or maxss, as
            // lines 154 and 157 above.
            const float dminc = fortran::minss(fortran::minss(dloc(1), dloc(2)), dloc(3));
            if (dminc < dpmin) {
                dpmin = dminc;
            }

            const float dmaxc = fortran::maxss(fortran::maxss(dloc(1), dloc(2)), dloc(3));
            if (dmaxc > dpmax) {
                dpmax = dmaxc;
            }

            const auto x0 = static_cast<double>(g.cellcx(icell));
            const auto y0 = static_cast<double>(g.cellcy(icell));

            // the wave numbers at the vertices of the cell
            kscip1(m, io, msc, spcsig_, dloc(1), &kloc(1, 1), arr.data(), arr.data(), arr.data());
            kscip1(m, io, msc, spcsig_, dloc(2), &kloc(1, 2), arr.data(), arr.data(), arr.data());
            kscip1(m, io, msc, spcsig_, dloc(3), &kloc(1, 3), arr.data(), arr.data(), arr.data());

            if (c3.imud == 1) {
                if (c2.varmud) {
                    dm(1) = mudl2(v(1));
                    dm(2) = mudl2(v(2));
                    dm(3) = mudl2(v(3));
                } else {
                    dm(1) = c3.pmud(1);
                    dm(2) = c3.pmud(1);
                    dm(3) = c3.pmud(1);
                }

                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(1), &kloc(1, 1), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(1)));
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(2), &kloc(1, 2), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(2)));
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(3), &kloc(1, 3), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(3)));
            }

            // the wave numbers in the centroid of the cell
            fortran::do_concurrent(1, msc, [&](int is) {
                k0(is) = ((kloc(is, 1) + kloc(is, 2)) + kloc(is, 3)) / 3.F;
            });

            // the next cell
            const int jcell = g.nextcell(ivert, jc);

            v(1) = g.cellv(jcell, 1);
            v(2) = g.cellv(jcell, 2);
            v(3) = g.cellv(jcell, 3);

            dloc(1) = dep2(v(1));
            dloc(2) = dep2(v(2));
            dloc(3) = dep2(v(3));

            if (dloc(1) <= depmin || dloc(2) <= depmin || dloc(3) <= depmin) {
                dry = true;
                break;
            }

            const auto x1 = static_cast<double>(g.cellcx(jcell));
            const auto y1 = static_cast<double>(g.cellcy(jcell));

            kscip1(m, io, msc, spcsig_, dloc(1), &kloc(1, 1), arr.data(), arr.data(), arr.data());
            kscip1(m, io, msc, spcsig_, dloc(2), &kloc(1, 2), arr.data(), arr.data(), arr.data());
            kscip1(m, io, msc, spcsig_, dloc(3), &kloc(1, 3), arr.data(), arr.data(), arr.data());

            if (c3.imud == 1) {
                if (c2.varmud) {
                    dm(1) = mudl2(v(1));
                    dm(2) = mudl2(v(2));
                    dm(3) = mudl2(v(3));
                }

                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(1), &kloc(1, 1), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(1)));
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(2), &kloc(1, 2), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(2)));
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, dloc(3), &kloc(1, 3), arr.data(), arr.data(),
                              arr.data(), arr.data(), dm(3)));
            }

            fortran::do_concurrent(1, msc, [&](int is) {
                k1(is) = ((kloc(is, 1) + kloc(is, 2)) + kloc(is, 3)) / 3.F;
            });

            area = (area + (x0 * y1)) - (x1 * y0);

            fortran::do_concurrent(1, msc, [&](int is) {
                dkdx(is) = dkdx(is) + ((k0(is) + k1(is)) * static_cast<float>(y1 - y0));
            });

            fortran::do_concurrent(1, msc, [&](int is) {
                dkdy(is) = dkdy(is) + ((k0(is) + k1(is)) * static_cast<float>(x1 - x0));
            });
        }

        if (dry) {
            fortran::do_concurrent(1, msc, [&](int is) { dkdx(is) = 0.F; });
            fortran::do_concurrent(1, msc, [&](int is) { dkdy(is) = 0.F; });
            return;
        }

        if (!(area > 0.)) {
            BARRACUDA_HOST_ONLY(m, dual_area_error(full, io, ivert));
            return;
        }

        fortran::do_concurrent(1, msc,
                               [&](int is) { dkdx(is) = dkdx(is) / static_cast<float>(area); });
        fortran::do_concurrent(1, msc,
                               [&](int is) { dkdy(is) = -(dkdy(is) / static_cast<float>(area)); });

        // spherical coordinates: per metre
        if (c4.kspher > 0) {
            const float cslat = math::cos(c3.degrad * (g.y(ivert) + c2.yoffs));

            fortran::do_concurrent(1, msc,
                                   [&](int is) { dkdx(is) = dkdx(is) / (cslat * c4.lendeg); });
            fortran::do_concurrent(1, msc, [&](int is) { dkdy(is) = dkdy(is) / c4.lendeg; });
        }
    }
}

}  // namespace barracuda::swan
