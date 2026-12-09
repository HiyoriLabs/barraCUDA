// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/perexc.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"

namespace barracuda::swan {

namespace {

// PEREXC for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void perexc_body(M& m, fortran::Io& io, float& dell, const float* dep2_,
                              const float* ac2_, const float* spcsig_, const float* rdx_,
                              const float* rdy_, const float* botlv_) {
    const model::Swcomm3& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> botlv(botlv_, {mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "PEREXC");
    }

    const float dep = dep2(c.kcgrd(1));

    // Peak frequency.
    float emax = 0.F;
    int ispk = -1;
    for (int is = 1; is <= msc; ++is) {
        float etd = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            etd = etd + (spcsig(is) * ac2(id, is, c.kcgrd(1))) * c.ddir;
        }
        if (etd > emax) {
            emax = etd;
            ispk = is;
        }
    }

    // Wave numbers of the first and second harmonics.
    float k1 = 0.F;
    float k2 = 0.F;
    if (ispk > 0) {
        float cg = 0.F;
        float n = 0.F;
        float nd = 0.F;
        const float sig1 = spcsig(ispk);
        kscip1(m, io, 1, &sig1, dep, &k1, &cg, &n, &nd);
        const float sig2 = 2.F * spcsig(ispk);
        kscip1(m, io, 1, &sig2, dep, &k2, &cg, &n, &nd);
        // KSCIP1 shares its frequencies among a warp's lanes, so with one
        // frequency only the first lane holds its wave number.
        k1 = fortran::broadcast(k1);
        k2 = fortran::broadcast(k2);
    } else {
        k1 = 1.F;
        k2 = 2.F * k1 + 1.E-8F;
    }

    // Detuning length from the mismatch between the harmonics.
    // swancom4.f:5428: maxss, 1.E-8 the source.
    const float lb = fortran::maxss(c.pi2 / (k2 - 2.F * k1), 1.E-8F);

    // Absolute bottom slope.
    const float dddx = rdx(1) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(2))) +
                       rdx(2) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(3)));
    const float dddy = rdy(1) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(2))) +
                       rdy(2) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(3)));
    float ddds = -(1.F * (dddx + dddy));
    // swancom4.f:5438: maxss, 1.E-8 the source.
    ddds = fortran::maxss(std::abs(ddds), 1.E-8F);

    dell = (dep / ddds) / lb;
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, so that on a device the wave numbers KSCIP1 gives it through
// memory take no stack or local memory in the sweep.
__attribute__((noinline)) BARRACUDA_HD void perexc(model::Sweep& m, fortran::Io& io, float& dell,
                                                   const float* dep2_, const float* ac2_,
                                                   const float* spcsig_, const float* rdx_,
                                                   const float* rdy_, const float* botlv_) {
    perexc_body(m, io, dell, dep2_, ac2_, spcsig_, rdx_, rdy_, botlv_);
}
#endif

void perexc(model::Modules& m, fortran::Io& io, float& dell, const float* dep2_, const float* ac2_,
            const float* spcsig_, const float* rdx_, const float* rdy_, const float* botlv_) {
    perexc_body(m, io, dell, dep2_, ac2_, spcsig_, rdx_, rdy_, botlv_);
}

}  // namespace barracuda::swan
