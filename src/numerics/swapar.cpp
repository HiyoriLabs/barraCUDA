// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/swapar.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "kinematics/kscip1.hpp"
#include "kinematics/kscip2.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swapar(model::Sweep& m, fortran::Io& io, const float* dep_, const float* mudl_,
                         float* kwave_, float* cgo_, float* dmw_, const float* spcsig_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWAPAR");
    }
    const auto& c3 = m.swcomm3;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const fortran::ArrayView<const float, 1> dep(dep_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> mudl(mudl_, {c3.mcgrd});
    const fortran::ArrayView<float, 2> kwave(kwave_, {msc, icmax});
    const fortran::ArrayView<float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<float, 2> dmw(dmw_, {msc, icmax});
    fortran::Automatic<float, 1> n({msc});
    fortran::Automatic<float, 1> nd({msc});

    for (int ic = 1; ic <= icmax; ++ic) {
        const int indx = c3.kcgrd(ic);
        const float deploc = dep(indx);
        float dm = 0.F;
        if (m.swcomm2.varmud) {
            dm = mudl(indx);
        } else {
            dm = c3.pmud(1);
        }
        if (deploc <= c3.depmin) {
            fortran::do_concurrent(1, msc, [&](int is) {
                kwave(is, ic) = -1.F;
                cgo(is, ic) = 0.F;
                dmw(is, ic) = 0.F;
            });
        } else {
            kscip1(m, io, msc, spcsig_, deploc, &kwave(1, ic), &cgo(1, ic), n.data(), nd.data());
            if (c3.imud == 1) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, kscip2(full, io, msc, spcsig_, deploc, &kwave(1, ic), &cgo(1, ic), n.data(),
                              nd.data(), &dmw(1, ic), dm));
            }
        }
        if (m.swcomm4.testfl && ic == 1 && m.ocpcomm4.itest >= 100) {
            io.write(m.ocpcomm4.printf,
                     "(' SWAPAR :                   DEP :',E12.4, /,"
                     "           '   IS          K           CGO                 :')")
                << dep(c3.kcgrd(ic));
            for (int is = 1; is <= msc; ++is) {
                io.write(m.ocpcomm4.printf, "(I4, 2E12.4)") << is << kwave(is, ic) << cgo(is, ic);
            }
        }
    }
}

BARRACUDA_HD void wave_numbers(model::Sweep& m, fortran::Io& io, float deploc, float dm,
                               const float* spcsig_, float* kwave_, float* cgo_, float* n_,
                               float* nd_, float* dmw_) {
    const auto& c3 = m.swcomm3;
    const int msc = c3.msc;
    if (deploc <= c3.depmin) {
        const fortran::ArrayView<float, 1> kwave(kwave_, {msc});
        const fortran::ArrayView<float, 1> cgo(cgo_, {msc});
        const fortran::ArrayView<float, 1> dmw(dmw_, {msc});
        fortran::do_concurrent(1, msc, [&](int is) {
            kwave(is) = -1.F;
            cgo(is) = 0.F;
            if (c3.imud == 1) {
                dmw(is) = 0.F;
            }
        });
    } else {
        kscip1(m, io, msc, spcsig_, deploc, kwave_, cgo_, n_, nd_);
        if (c3.imud == 1) {
            kscip2(m, io, msc, spcsig_, deploc, kwave_, cgo_, n_, nd_, dmw_, dm);
        }
    }
}

BARRACUDA_HD void swapar_gathered(const model::Swcomm3& c3, const float* dep_, const float* kwaveg_,
                                  const float* cgog_, float* kwave_, float* cgo_, float* dmw_) {
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const fortran::ArrayView<const float, 1> dep(dep_, {c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwaveg(kwaveg_, {msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> cgog(cgog_, {msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> kwave(kwave_, {msc, icmax});
    const fortran::ArrayView<float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<float, 2> dmw(dmw_, {msc, icmax});
    for (int ic = 1; ic <= icmax; ++ic) {
        const int indx = c3.kcgrd(ic);
        const bool dry = dep(indx) <= c3.depmin;
        fortran::do_concurrent(1, msc, [&](int is) {
            kwave(is, ic) = kwaveg(is, indx);
            cgo(is, ic) = cgog(is, indx);
            if (dry) {
                dmw(is, ic) = 0.F;
            }
        });
    }
}

BARRACUDA_HD void old_group_velocities(const model::Swcomm3& c3, const float* cgog1_,
                                       float* cgo1_) {
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 2> cgog1(cgog1_, {msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> cgo1(cgo1_, {msc, model::Swcomm3::micmax});
    for (int ic = 2; ic <= 5; ++ic) {
        const int indx = c3.kcgrd(ic);
        fortran::do_concurrent(1, msc, [&](int is) { cgo1(is, ic) = cgog1(is, indx); });
    }
}

BARRACUDA_HD void dmw_gathered(const model::Swcomm3& c3, const float* dmwg_, float* dmw_) {
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const fortran::ArrayView<const float, 2> dmwg(dmwg_, {msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> dmw(dmw_, {msc, icmax});
    for (int ic = 1; ic <= icmax; ++ic) {
        const int indx = c3.kcgrd(ic);
        fortran::do_concurrent(1, msc, [&](int is) { dmw(is, ic) = dmwg(is, indx); });
    }
}

}  // namespace barracuda::swan
