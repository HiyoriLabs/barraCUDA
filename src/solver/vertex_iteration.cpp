// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCompUnstruc's start of an iteration (SwanCompUnstruc.ftn90), at one
// vertex.

#include "solver/vertex_iteration.hpp"

#include "fortran/array.hpp"

namespace barracuda::swan {

BARRACUDA_HD void start_vertex_iteration(const model::Swcomm3& c3, const Computation& c, int nverts,
                                         int ivert) {
    const int mdc = c3.mdc;
    const int msc = c3.msc;

    // The source terms that a vertex's first cell keeps for its others.
    const auto clear = [&](float* memory_) {
        const fortran::ArrayView<float, 3> memory(memory_, {mdc, msc, nverts});
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                memory(id, is, ivert) = 0.F;
            }
        }
    };
    if (c3.iquad > 2) {
        clear(c.memnl4);
    }
    if (c3.ibrag == 3) {
        clear(c.membrg);
    }
    if (c3.iqcm > 0) {
        clear(c.memqcm);
    }
    if (c3.iwind == 8) {
        clear(c.memsina);
    }
    if (c3.iwind == 8) {
        clear(c.memsinb);
    }
    if (c3.isurf > 0 && c3.igen == 4) {
        clear(c.memqcb);
    }

    // The output quantities that the sweeps accumulate.
    const fortran::ArrayView<float, 2> compda(c.compda, {nverts, c3.mcmvar});
    if (c3.itriad > 0 || c3.isurf == 7) {
        compda(ivert, c3.jursel) = 0.F;
        compda(ivert, c3.jbiph) = 0.F;
    }
    compda(ivert, c3.jdiss) = 0.F;
    compda(ivert, c3.jleak) = 0.F;
    compda(ivert, c3.jdsxb) = 0.F;
    compda(ivert, c3.jdsxs) = 0.F;
    compda(ivert, c3.jdsxw) = 0.F;
    compda(ivert, c3.jdsxm) = 0.F;
    compda(ivert, c3.jdsxi) = 0.F;
    compda(ivert, c3.jdsxv) = 0.F;
    compda(ivert, c3.jdsxt) = 0.F;
    compda(ivert, c3.jdsxl) = 0.F;
    compda(ivert, c3.jgenr) = 0.F;
    compda(ivert, c3.jgsxw) = 0.F;
    compda(ivert, c3.jreds) = 0.F;
    compda(ivert, c3.jrsxq) = 0.F;
    compda(ivert, c3.jrsxt) = 0.F;
    compda(ivert, c3.jrsxb) = 0.F;
    compda(ivert, c3.jrsxc) = 0.F;
    compda(ivert, c3.jtran) = 0.F;
    compda(ivert, c3.jtsxg) = 0.F;
    compda(ivert, c3.jtsxt) = 0.F;
    compda(ivert, c3.jtsxs) = 0.F;
    compda(ivert, c3.jrads) = 0.F;
    compda(ivert, c3.jqb) = 0.F;

    // The counters of the limiter and the rescaling.
    c.islmin[ivert - 1] = 9999;
    c.nflim[ivert - 1] = 0;
    c.nrscal[ivert - 1] = 0;
}

}  // namespace barracuda::swan
