// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanComputeForce.ftn90.

#include "output/swancomputeforce.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swancomputeforce(model::Modules& m, fortran::Io& io, float* fx_, float* fy_, const float* ac2_,
                      const float* dep2_, const float* hs_, const float* spcsig_,
                      const float* spcdir_) {
    using model::SwanGridobjects;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanComputeForce");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int nverts = m.swangriddata.nverts;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, nverts});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<float, 1> fx(fx_, {nverts});
    const fortran::ArrayView<float, 1> fy(fy_, {nverts});
    const fortran::ArrayView<const float, 1> hs(hs_, {nverts});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {c3.mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    const auto n = static_cast<std::size_t>(std::max(nverts, 0));
    std::vector<float> sxx_(n, 0.F);
    std::vector<float> sxy_(n, 0.F);
    std::vector<float> syy_(n, 0.F);
    const fortran::ArrayView<float, 1> sxx(sxx_.data(), {nverts});
    const fortran::ArrayView<float, 1> sxy(sxy_.data(), {nverts});
    const fortran::ArrayView<float, 1> syy(syy_.data(), {nverts});

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        const float deploc = dep2(ivert);
        // zero wave height due to non-transmissive obstacle
        if (deploc <= c3.depmin || !(hs(ivert) != 0.F)) {
            continue;
        }
        float sxxsums = 0.F;
        float sxysums = 0.F;
        float syysums = 0.F;
        for (int is = 1; is <= c3.msc; ++is) {
            const float sig = spcsig(is);
            float k = 0.F;
            float cg = 0.F;
            float nn = 0.F;
            float nd = 0.F;
            kscip1(m, io, 1, &sig, deploc, &k, &cg, &nn, &nd);
            float sxxsumd = 0.F;
            float sxysumd = 0.F;
            float syysumd = 0.F;
            for (int id = 1; id <= c3.mdc; ++id) {
                sxxsumd = sxxsumd + ((nn * (spcdir(id, 4) + 1.F)) - 0.5F) * ac2(id, is, ivert);
                sxysumd = sxysumd + nn * spcdir(id, 5) * ac2(id, is, ivert);
                syysumd = syysumd + ((nn * (spcdir(id, 6) + 1.F)) - 0.5F) * ac2(id, is, ivert);
            }
            sxxsums = sxxsums + sxxsumd * (spcsig(is) * spcsig(is));
            sxysums = sxysums + sxysumd * (spcsig(is) * spcsig(is));
            syysums = syysums + syysumd * (spcsig(is) * spcsig(is));
        }
        sxx(ivert) = sxxsums * c3.ddir * c3.frintf;
        sxy(ivert) = sxysums * c3.ddir * c3.frintf;
        syy(ivert) = syysums * c3.ddir * c3.frintf;
    }

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        fx(ivert) = 0.F;
        fy(ivert) = 0.F;
    }
    const auto mean = [](const fortran::ArrayView<float, 1>& s, const model::Celltype& c) {
        return (s(c.atti(SwanGridobjects::cellv1)) + s(c.atti(SwanGridobjects::cellv2)) +
                s(c.atti(SwanGridobjects::cellv3))) /
               3.F;
    };
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        const model::Verttype& v = vert(ivert);
        // boundary vertex
        if (v.atti(SwanGridobjects::vmarker) == 1) {
            continue;
        }
        double area = 0.;
        float dsxxdx = 0.F;
        float dsxydx = 0.F;
        float dsxydy = 0.F;
        float dsyydy = 0.F;
        bool dry = false;
        for (int jc = 1; jc <= v.noc; ++jc) {
            const model::Celltype& c0 = cell(v.cell(jc).atti(SwanGridobjects::cellid));
            if (dep2(c0.atti(SwanGridobjects::cellv1)) <= c3.depmin ||
                dep2(c0.atti(SwanGridobjects::cellv2)) <= c3.depmin ||
                dep2(c0.atti(SwanGridobjects::cellv3)) <= c3.depmin) {
                dry = true;
                break;
            }
            const double x0 = static_cast<double>(c0.attr(SwanGridobjects::cellcx));
            const double y0 = static_cast<double>(c0.attr(SwanGridobjects::cellcy));
            const float sxx0 = mean(sxx, c0);
            const float sxy0 = mean(sxy, c0);
            const float syy0 = mean(syy, c0);
            const model::Celltype& c1 = cell(v.cell(jc).atti(SwanGridobjects::nextcell));
            const double x1 = static_cast<double>(c1.attr(SwanGridobjects::cellcx));
            const double y1 = static_cast<double>(c1.attr(SwanGridobjects::cellcy));
            const float sxx1 = mean(sxx, c1);
            const float sxy1 = mean(sxy, c1);
            const float syy1 = mean(syy, c1);
            area = area + x0 * y1 - x1 * y0;
            dsxxdx = dsxxdx + (sxx0 + sxx1) * static_cast<float>(y1 - y0);
            dsxydx = dsxydx + (sxy0 + sxy1) * static_cast<float>(y1 - y0);
            dsxydy = dsxydy + (sxy0 + sxy1) * static_cast<float>(x1 - x0);
            dsyydy = dsyydy + (syy0 + syy1) * static_cast<float>(x1 - x0);
        }
        if (dry) {
            continue;
        }
        if (area <= 0.) {
            fortran::Character<80> msgstr;
            fortran::write_internal(msgstr.span(), "(a,i5)")
                << " Area of centroid dual is negative or zero in vertex " << ivert;
            msgerr(m, io, 2, msgstr.trimmed());
            continue;
        }
        dsxxdx = dsxxdx / static_cast<float>(area);
        dsxydx = dsxydx / static_cast<float>(area);
        dsxydy = -(dsxydy / static_cast<float>(area));
        dsyydy = -(dsyydy / static_cast<float>(area));
        if (c4.kspher > 0) {
            const float cslat = math::cos(c3.degrad * (v.attr(SwanGridobjects::verty) + c2.yoffs));
            dsxxdx = dsxxdx / (cslat * c4.lendeg);
            dsxydx = dsxydx / (cslat * c4.lendeg);
            dsxydy = dsxydy / c4.lendeg;
            dsyydy = dsyydy / c4.lendeg;
        }
        fx(ivert) = -(c3.rho * c3.grav * (dsxxdx + dsxydy));
        fy(ivert) = -(c3.rho * c3.grav * (dsxydx + dsyydy));
    }
}

}  // namespace barracuda::swan
