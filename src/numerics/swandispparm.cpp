// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanDispParm.ftn90.

#include "numerics/swandispparm.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "kinematics/kscip1.hpp"
#include "kinematics/kscip2.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swandispparm(model::Sweep& m, fortran::Io& io, float* kwave_, float* cgo_,
                               float* dmw_, const float* dep2_, const float* mudl2_,
                               const float* spcsig_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanDispParm");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c3 = m.swcomm3;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const int nverts = g.nverts();
    const fortran::ArrayView<float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<float, 2> dmw(dmw_, {msc, icmax});
    const fortran::ArrayView<float, 2> kwave(kwave_, {msc, icmax});
    const fortran::ArrayView<const float, 1> mudl2(mudl2_, {nverts});
    // KSCIP1's and KSCIP2's other results, which nothing reads.
    fortran::Automatic<float, 1> n({msc});
    fortran::Automatic<float, 1> nd({msc});

    for (int ic = 1; ic <= icmax; ++ic) {
        // the points of the computational stencil
        const int ivert = g.vs(ic);
        const float deploc = dep2(ivert);

        // the mud layer, which only KSCIP2 reads
        float dm = 0.F;
        if (m.swcomm2.varmud) {
            dm = mudl2(ivert);
        } else {
            dm = c3.pmud(1);
        }

        if (deploc > c3.depmin) {
            kscip1(m, io, msc, spcsig_, deploc, &kwave(1, ic), &cgo(1, ic), n.data(), nd.data());
            if (c3.imud == 1) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, deploc, &kwave(1, ic), &cgo(1, ic), n.data(),
                              nd.data(), &dmw(1, ic), dm));
            }
        } else {
            fortran::do_concurrent(1, msc, [&](int is) {
                kwave(is, ic) = -1.F;
                cgo(is, ic) = 0.F;
                dmw(is, ic) = 0.F;
            });
        }
    }
}

}  // namespace barracuda::swan
