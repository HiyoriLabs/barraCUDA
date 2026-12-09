// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/swbidw.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// MINLOC(A, MASK=A.GT.0.) for a rank-1 array: the first position of the
// smallest positive element, or 0 if there is none.
template <std::size_t N>
BARRACUDA_HD int minloc_positive(const std::array<float, N>& a) {
    int pos = 0;
    float limit = 0.F;
    for (std::size_t i = 0; i < N; ++i) {
        if (a[i] > 0.F && (pos == 0 || a[i] < limit)) {
            limit = a[i];
            pos = static_cast<int>(i) + 1;
        }
    }
    return pos;
}

// SWBIDW for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check. Every lane of a device's warp runs it all, in SWAN's order.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swbidw_body(M& m, fortran::Io& io, float& bip, const float* ac2_,
                              const float* spcsig_, const float* rdx_, const float* rdy_,
                              const float* botlv_, const float* ecos_, const float* esin_) {
    constexpr int idim = 8;
    constexpr int jdim = 5;
    // Peak periods (s) and bottom slopes of the table nodes.
    static constexpr std::array<float, jdim> ndper = {1.F, 6.F, 8.F, 10.F, 12.F};
    static constexpr std::array<float, idim> ndslp = {0.F,   0.001F, 0.005F, 0.01F,
                                                      0.02F, 0.05F,  0.111F, 0.5F};
    // PLBIP(IDIM,JDIM), column-major: one line per peak period.
    static constexpr std::array<float, static_cast<std::size_t>(idim) * jdim> plbip_data = {
        0.F, 0.1F, 0.5F, 0.9F, 2.F,  4.F,  4.F,  4.F,  // 1 s
        0.F, 0.1F, 0.4F, 0.8F, 1.5F, 4.F,  4.F,  4.F,  // 6 s
        0.F, 0.1F, 0.3F, 0.6F, 1.2F, 3.3F, 3.3F, 3.3F,  // 8 s
        0.F, 0.1F, 0.3F, 0.6F, 1.2F, 3.3F, 3.3F, 3.3F,  // 10 s
        0.F, 0.1F, 0.3F, 0.6F, 1.2F, 3.3F, 3.3F, 3.3F,  // 12 s
    };

    const model::Swcomm3& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> botlv(botlv_, {mcgrd});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> plbip(plbip_data.data(), {idim, jdim});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBIDW");
    }

    bip = 0.F;

    // Mean wave direction.
    float eex = 0.F;
    float eey = 0.F;
    float etot = 0.F;
    for (int id = 1; id <= mdc; ++id) {
        float et = 0.F;
        for (int is = 1; is <= msc; ++is) {
            et = et + (spcsig(is) * spcsig(is)) * ac2(id, is, c.kcgrd(1));
        }
        etot = etot + et;
        eex = eex + et * ecos(id);
        eey = eey + et * esin(id);
    }

    float cosdir = 0.F;
    float sindir = 0.F;
    if (etot > 0.F) {
        cosdir = eex / etot;
        sindir = eey / etot;
    } else {
        return;
    }

    // Bottom slope in the mean wave direction.
    const float dddx = rdx(1) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(2))) +
                       rdx(2) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(3)));
    const float dddy = rdy(1) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(2))) +
                       rdy(2) * (botlv(c.kcgrd(1)) - botlv(c.kcgrd(3)));
    float ddds = -(1.F * (dddx * cosdir + dddy * sindir));

    const float rsgn = fortran::sign(1.F, -ddds);
    ddds = std::abs(ddds);

    // Peak period.
    float emax = 0.F;
    int ispk = -1;
    for (int is = 1; is <= msc; ++is) {
        float et = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            et = et + spcsig(is) * ac2(id, is, c.kcgrd(1));
        }
        if (et > emax) {
            emax = et;
            ispk = is;
        }
    }
    float tp = 0.F;
    if (ispk > 0) {
        tp = c.pi2 / spcsig(ispk);
    } else {
        return;
    }
#ifdef __CUDA_ARCH__
    // In every device image, a stop before the first subscript outside the
    // tables, where SWAN is undefined (swbidw_outside_tables); the host keeps
    // SWAN's statements. The normal image's message stops the device; the
    // diagnostic image's ring takes the message, in the serial mode and at the
    // split sweep's writers, so the stop follows it there.
    if (swbidw_outside_tables(ddds, tp)) {
        msgerr(m, io, 4,
               "SWBIDW reads outside its tables at a bottom slope of 0.5 or a peak "
               "period of 12 s");
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
        __trap();
#endif
    }
#endif

    // Closest nodes of bottom slope and peak period above the local values.
    std::array<float, idim> soff{};
    for (std::size_t i = 0; i < soff.size(); ++i) {
        soff[i] = ndslp[i] - ddds;
    }
    int ik = minloc_positive(soff);

    std::array<float, jdim> poff{};
    for (std::size_t j = 0; j < poff.size(); ++j) {
        poff[j] = ndper[j] - tp;
    }
    int jk = minloc_positive(poff);

    // Interpolation weights. SWAN indexes NDSLP and NDPER from 1.
    const auto node = [](const auto& nodes, int i) {
        return nodes[static_cast<std::size_t>(i - 1)];
    };
    float wi2 = 0.F;
    if (ddds < node(ndslp, 1)) {
        ik = 2;
        wi2 = 0.F;
    } else if (ddds > node(ndslp, idim)) {
        ik = idim;
        wi2 = 1.F;
    } else {
        wi2 = (ddds - node(ndslp, ik - 1)) / (node(ndslp, ik) - node(ndslp, ik - 1));
    }
    const float wi1 = 1.F - wi2;

    float wj2 = 0.F;
    if (tp < node(ndper, 1)) {
        jk = 2;
        wj2 = 0.F;
    } else if (tp > node(ndper, jdim)) {
        jk = jdim;
        wj2 = 1.F;
    } else {
        wj2 = (tp - node(ndper, jk - 1)) / (node(ndper, jk) - node(ndper, jk - 1));
    }
    const float wj1 = 1.F - wj2;

    // Unscaled biphase by bilinear interpolation, negative on a rising bottom.
    bip = (((wi1 * wj1) * plbip(ik - 1, jk - 1) + (wi1 * wj2) * plbip(ik - 1, jk)) +
           (wi2 * wj1) * plbip(ik, jk - 1)) +
          (wi2 * wj2) * plbip(ik, jk);

    bip = ((rsgn * bip) * c.pi) / 6.F;
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, as PEREXC, the other biphase's, so that on a device its arrays
// of the distances to the tables' nodes take no stack or local memory in the
// sweep.
__attribute__((noinline)) BARRACUDA_HD void swbidw(model::Sweep& m, fortran::Io& io, float& bip,
                                                   const float* ac2_, const float* spcsig_,
                                                   const float* rdx_, const float* rdy_,
                                                   const float* botlv_, const float* ecos_,
                                                   const float* esin_) {
    swbidw_body(m, io, bip, ac2_, spcsig_, rdx_, rdy_, botlv_, ecos_, esin_);
}
#endif

void swbidw(model::Modules& m, fortran::Io& io, float& bip, const float* ac2_, const float* spcsig_,
            const float* rdx_, const float* rdy_, const float* botlv_, const float* ecos_,
            const float* esin_) {
    swbidw_body(m, io, bip, ac2_, spcsig_, rdx_, rdy_, botlv_, ecos_, esin_);
}

}  // namespace barracuda::swan
