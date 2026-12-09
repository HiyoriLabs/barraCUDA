// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanPropvelX.ftn90.

#include "numerics/swanpropvelx.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swanpropvelx(model::Sweep& m, fortran::Io& io, float* cax_, float* cay_,
                               const float* ux2_, const float* uy2_, const float* cgo_,
                               const float* ecos_, const float* esin_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanPropvelX");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const int nverts = g.nverts();
    const auto& difparam = m.m_diffr.difparam;
    const fortran::ArrayView<float, 3> cax(cax_, {mdc, msc, icmax});
    const fortran::ArrayView<float, 3> cay(cay_, {mdc, msc, icmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {nverts});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {nverts});

    for (int ic = 1; ic <= icmax; ++ic) {
        // the points of the computational stencil
        const int ivert = g.vs(ic);

        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
            cax(id, is, ic) = cgo(is, ic) * ecos(id);
            cay(id, is, ic) = cgo(is, ic) * esin(id);
        });

        // diffraction
        if (c3.idiffr != 0 && c3.pdiffr(3) != 0.F) {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                cax(id, is, ic) = cax(id, is, ic) * difparam(ivert);
                cay(id, is, ic) = cay(id, is, ic) * difparam(ivert);
            });
        }

        // the current
        if (c3.icur != 0) {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                cax(id, is, ic) = cax(id, is, ic) + ux2(ivert);
                cay(id, is, ic) = cay(id, is, ic) + uy2(ivert);
            });
        }
    }
}

}  // namespace barracuda::swan
