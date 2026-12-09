// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOMP's start of an iteration (swancom1.ftn), at one point.

#include "solver/iteration.hpp"

#include "fortran/array.hpp"

namespace barracuda::swan {

BARRACUDA_HD void start_iteration(const model::Swcomm3& c3, int itest, const Computation& c,
                                  int ip) {
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    if (ip >= c.i1grd && ip <= c.i2grd) {
        const fortran::ArrayView<float, 2> compda(c.compda, {mcgrd, c3.mcmvar});
        // The output quantities this iteration accumulates.
        compda(ip, c3.jdiss) = 0.F;
        compda(ip, c3.jleak) = 0.F;
        compda(ip, c3.jdsxb) = 0.F;
        compda(ip, c3.jdsxs) = 0.F;
        compda(ip, c3.jdsxw) = 0.F;
        compda(ip, c3.jdsxm) = 0.F;
        compda(ip, c3.jdsxv) = 0.F;
        compda(ip, c3.jdsxi) = 0.F;
        compda(ip, c3.jdsxt) = 0.F;
        compda(ip, c3.jdsxl) = 0.F;
        compda(ip, c3.jgenr) = 0.F;
        compda(ip, c3.jgsxw) = 0.F;
        compda(ip, c3.jreds) = 0.F;
        compda(ip, c3.jrsxq) = 0.F;
        compda(ip, c3.jrsxt) = 0.F;
        compda(ip, c3.jrsxb) = 0.F;
        compda(ip, c3.jrsxc) = 0.F;
        compda(ip, c3.jtran) = 0.F;
        compda(ip, c3.jtsxg) = 0.F;
        compda(ip, c3.jtsxt) = 0.F;
        compda(ip, c3.jtsxs) = 0.F;
        compda(ip, c3.jrads) = 0.F;
        compda(ip, c3.jqb) = 0.F;
        if (c3.itriad > 0 || c3.isurf == 7) {
            compda(ip, c3.jursel) = 0.F;
            compda(ip, c3.jbiph) = 0.F;
        }

        // The source terms the first sweep of an iteration keeps for the
        // other three.
        const auto clear = [&](float* memory_) {
            const fortran::ArrayView<float, 3> memory(memory_, {mdc, msc, mcgrd});
            for (int isc = 1; isc <= msc; ++isc) {
                for (int idc = 1; idc <= mdc; ++idc) {
                    memory(idc, isc, ip) = 0.F;
                }
            }
        };
        if (c3.iquad >= 3) {
            clear(c.memnl4);
        }
        if (c3.ibrag == 3) {
            clear(c.membrg);
        }
        if (c3.iqcm > 0) {
            clear(c.memqcm);
        }
        if (c3.isurf > 0 && c3.igen == 4) {
            clear(c.memqcb);
        }
        if (c3.iwind == 8) {
            clear(c.memsina);
            clear(c.memsinb);
        }
    }

    if (itest >= 30) {
        c.islmin[ip - 1] = 9999;
        c.nflim[ip - 1] = 0;
        c.nrscal[ip - 1] = 0;
    }
}

}  // namespace barracuda::swan
