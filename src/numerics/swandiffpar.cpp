// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanDiffPar.ftn90.

#include "numerics/swandiffpar.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/swanintgratspc.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

void swandiffpar(model::Modules& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                 const float* spcsig_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanDiffPar");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& g = m.swangriddata;
    auto& difparam = m.m_diffr.difparam;
    auto& difpardx = m.m_diffr.difpardx;
    auto& difpardy = m.m_diffr.difpardy;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int nverts = g.nverts;
    const float depmin = c3.depmin;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, nverts});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    // The eikonal equation: 1 for Berkhoff's (1972), 0 for Battjes' (1968),
    // which takes the wave number for the group velocity.
    constexpr int jeiko = 1;

    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    fortran::Array<float, 1> cgloc({msc});
    fortran::Array<float, 1> kloc({msc});
    fortran::Array<float, 1> n({msc});
    fortran::Array<float, 1> nd({msc});
    fortran::Array<float, 1> ecs({mdc});

    fortran::Array<float, 1> hs;
    fortran::Array<float, 1> k;
    fortran::Array<float, 1> cg;
    hs.allocate({nverts});
    k.allocate({nverts});
    cg.allocate({nverts});

    hs.fill(0.F);
    k.fill(10.F);
    cg.fill(0.F);

    // the wave height, mean wave number and mean group velocity at each wet
    // vertex
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        const float deploc = dep2(ivert);

        if (deploc <= depmin) {
            continue;
        }

        // the wave numbers and group velocities
        kscip1(m, io, msc, spcsig_, deploc, kloc.data(), cgloc.data(), n.data(), nd.data());

        // the zeroth moments of the energy, and of the energy times the wave
        // number and times the group velocity
        const float fmin = 0.F;
        const float fmax = 1000.F;
        ecs.fill(1.F);

        const float etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, ecs.data(), kloc.data(),
                                          ecs.data(), 0.F, 0.F, &ac2(1, 1, ivert), 1);

        const float ktot = swanintgratspc(m, io, 1.F, fmin, fmax, spcsig_, ecs.data(), kloc.data(),
                                          ecs.data(), 0.F, 0.F, &ac2(1, 1, ivert), 3);

        const float ctot = swanintgratspc(m, io, 1.F, fmin, fmax, spcsig_, ecs.data(), cgloc.data(),
                                          ecs.data(), 0.F, 0.F, &ac2(1, 1, ivert), 4);

        if (etot > 0.F) {
            hs(ivert) = 4.F * math::sqrt(etot);
            k(ivert) = ktot / etot;
            cg(ivert) = ctot / etot;
        }
    }

    if (jeiko == 0) {
        for (int ivert = 1; ivert <= nverts; ++ivert) {
            cg(ivert) = k(ivert);
        }
    }

    // the diffraction parameter at each interior vertex
    difparam.fill(1.F);

    fortran::Fixed<int, 3> v;
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        // a boundary vertex
        if (vert(ivert).atti(SwanGridobjects::vmarker) == 1) {
            continue;
        }

        const float cslat =
            math::cos(c3.degrad * (vert(ivert).attr(SwanGridobjects::verty) + c2.yoffs));

        // Each cell around the vertex and the next cell counterclockwise: the
        // side between their centroids. A cell with a dry vertex leaves the
        // vertex as it is (SWAN's CYCLE VERTEXLOOP).
        double carea = 0.;
        float dgxdx = 0.F;
        float dgydy = 0.F;
        bool dry = false;

        const int noc = vert(ivert).noc;
        for (int jc = 1; jc <= noc; ++jc) {
            const int icell = vert(ivert).cell(jc).atti(SwanGridobjects::cellid);

            v(1) = cell(icell).atti(SwanGridobjects::cellv1);
            v(2) = cell(icell).atti(SwanGridobjects::cellv2);
            v(3) = cell(icell).atti(SwanGridobjects::cellv3);

            if (dep2(v(1)) <= depmin || dep2(v(2)) <= depmin || dep2(v(3)) <= depmin) {
                dry = true;
                break;
            }

            // the centroid of the cell and its area
            const auto x0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcx));
            const auto y0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcy));
            const float area0 = cell(icell).attr(SwanGridobjects::cellarea);

            // the mean group velocity and wave number in the centroid
            const float cg0 = ((cg(v(1)) + cg(v(2))) + cg(v(3))) / 3.F;
            const float k0 = ((k(v(1)) + k(v(2))) + k(v(3))) / 3.F;

            // the wave height's gradient in the cell
            float dhsdx = (0.5F * (((hs(v(1)) * (g.ycugrd(v(2)) - g.ycugrd(v(3)))) +
                                    (hs(v(2)) * (g.ycugrd(v(3)) - g.ycugrd(v(1))))) +
                                   (hs(v(3)) * (g.ycugrd(v(1)) - g.ycugrd(v(2)))))) /
                          area0;

            float dhsdy = (0.5F * (((hs(v(1)) * (g.xcugrd(v(3)) - g.xcugrd(v(2)))) +
                                    (hs(v(2)) * (g.xcugrd(v(1)) - g.xcugrd(v(3))))) +
                                   (hs(v(3)) * (g.xcugrd(v(2)) - g.xcugrd(v(1)))))) /
                          area0;

            // spherical coordinates: per metre
            if (c4.kspher > 0) {
                dhsdx = dhsdx / (cslat * c4.lendeg);
                dhsdy = dhsdy / c4.lendeg;
            }

            // the diffusion's gradient in the cell
            const float dgx0 = (cg0 * dhsdx) / k0;
            const float dgy0 = (cg0 * dhsdy) / k0;

            // the next cell, whose vertices SWAN does not check for depth
            const int jcell = vert(ivert).cell(jc).atti(SwanGridobjects::nextcell);

            v(1) = cell(jcell).atti(SwanGridobjects::cellv1);
            v(2) = cell(jcell).atti(SwanGridobjects::cellv2);
            v(3) = cell(jcell).atti(SwanGridobjects::cellv3);

            const auto x1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcx));
            const auto y1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcy));
            const float area1 = cell(jcell).attr(SwanGridobjects::cellarea);

            const float cg1 = ((cg(v(1)) + cg(v(2))) + cg(v(3))) / 3.F;
            const float k1 = ((k(v(1)) + k(v(2))) + k(v(3))) / 3.F;

            dhsdx = (0.5F * (((hs(v(1)) * (g.ycugrd(v(2)) - g.ycugrd(v(3)))) +
                              (hs(v(2)) * (g.ycugrd(v(3)) - g.ycugrd(v(1))))) +
                             (hs(v(3)) * (g.ycugrd(v(1)) - g.ycugrd(v(2)))))) /
                    area1;

            dhsdy = (0.5F * (((hs(v(1)) * (g.xcugrd(v(3)) - g.xcugrd(v(2)))) +
                              (hs(v(2)) * (g.xcugrd(v(1)) - g.xcugrd(v(3))))) +
                             (hs(v(3)) * (g.xcugrd(v(2)) - g.xcugrd(v(1)))))) /
                    area1;

            if (c4.kspher > 0) {
                dhsdx = dhsdx / (cslat * c4.lendeg);
                dhsdy = dhsdy / c4.lendeg;
            }

            const float dgx1 = (cg1 * dhsdx) / k1;
            const float dgy1 = (cg1 * dhsdy) / k1;

            // twice the area of the dual, and the side's part of the
            // divergence
            carea = (carea + (x0 * y1)) - (x1 * y0);

            dgxdx = dgxdx + ((dgx0 + dgx1) * static_cast<float>(y1 - y0));

            dgydy = dgydy + ((dgy0 + dgy1) * static_cast<float>(x0 - x1));
        }

        if (dry) {
            continue;
        }

        if (carea > 0.) {
            dgxdx = dgxdx / static_cast<float>(carea);
            dgydy = dgydy / static_cast<float>(carea);

            if (c4.kspher > 0) {
                dgxdx = dgxdx / (cslat * c4.lendeg);
                dgydy = dgydy / c4.lendeg;
            }

            const float denom = (k(ivert) * cg(ivert)) * hs(ivert);

            float delta = 0.F;
            if (denom > 0.F) {
                delta = (dgxdx + dgydy) / denom;
            } else {
                delta = 0.F;
            }

            if (delta > -1.F) {
                difparam(ivert) = math::sqrt(1.F + delta);
            }
        }
    }

    cg.deallocate();
    hs.deallocate();
    k.deallocate();

    // the gradients of the diffraction parameter at each interior vertex
    difpardx.fill(0.F);
    difpardy.fill(0.F);

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        // a boundary vertex
        if (vert(ivert).atti(SwanGridobjects::vmarker) == 1) {
            continue;
        }

        const float cslat =
            math::cos(c3.degrad * (vert(ivert).attr(SwanGridobjects::verty) + c2.yoffs));

        // as above, SWAN's CYCLE VERTEXLOOP2 at a cell with a dry vertex
        double carea = 0.;
        float dgxdx = 0.F;
        float dgydy = 0.F;
        bool dry = false;

        const int noc = vert(ivert).noc;
        for (int jc = 1; jc <= noc; ++jc) {
            const int icell = vert(ivert).cell(jc).atti(SwanGridobjects::cellid);

            v(1) = cell(icell).atti(SwanGridobjects::cellv1);
            v(2) = cell(icell).atti(SwanGridobjects::cellv2);
            v(3) = cell(icell).atti(SwanGridobjects::cellv3);

            if (dep2(v(1)) <= depmin || dep2(v(2)) <= depmin || dep2(v(3)) <= depmin) {
                dry = true;
                break;
            }

            const auto x0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcx));
            const auto y0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcy));

            // the diffraction parameter in the centroid
            const float difp0 = ((difparam(v(1)) + difparam(v(2))) + difparam(v(3))) / 3.F;

            // the next cell
            const int jcell = vert(ivert).cell(jc).atti(SwanGridobjects::nextcell);

            v(1) = cell(jcell).atti(SwanGridobjects::cellv1);
            v(2) = cell(jcell).atti(SwanGridobjects::cellv2);
            v(3) = cell(jcell).atti(SwanGridobjects::cellv3);

            const auto x1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcx));
            const auto y1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcy));

            const float difp1 = ((difparam(v(1)) + difparam(v(2))) + difparam(v(3))) / 3.F;

            carea = (carea + (x0 * y1)) - (x1 * y0);

            dgxdx = dgxdx + ((difp0 + difp1) * static_cast<float>(y1 - y0));

            dgydy = dgydy + ((difp0 + difp1) * static_cast<float>(x0 - x1));
        }

        if (dry) {
            continue;
        }

        if (carea > 0.) {
            dgxdx = dgxdx / static_cast<float>(carea);
            dgydy = dgydy / static_cast<float>(carea);

            if (c4.kspher > 0) {
                dgxdx = dgxdx / (cslat * c4.lendeg);
                dgydy = dgydy / c4.lendeg;
            }

            difpardx(ivert) = dgxdx;
            difpardy(ivert) = dgydy;
        }
    }
}

}  // namespace barracuda::swan
