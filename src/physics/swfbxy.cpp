// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/swfbxy.hpp"

#include <cmath>
#include <limits>
#include <new>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "kinematics/kscip2.hpp"

namespace barracuda::swan {

namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

}  // namespace

void swfbxy(model::Modules& m, fortran::Io& io, const float* dep2_, const float* mudl2_,
            const float* spcsig_, const float* spcdir_) {
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    auto& bragg = m.swanbraggscat;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> mudl2(mudl2_, {mcgrd});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});

    fortran::Array<float, 1> arr({msc});
    fortran::Array<float, 1> kwave({msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWFBXY");
    }

    // allocate and initialize bed elevation spectrum at wave number difference

    int istat = 0;
    if (!bragg.fbdxy.allocated()) {
        try {
            bragg.fbdxy.allocate({mdc, mdc, msc, mcgrd});
        } catch (const std::bad_alloc&) {
            istat = kAllocationFailure;
        }
    }
    if (istat != 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,i6)")
            << "allocation problem: bottom spectrum and return code is " << istat;
        msgerr(m, io, 4, msgstr.trimmed());
        return;
    }

    auto& fbdxy = bragg.fbdxy;
    const auto& fb = bragg.fb;
    const int mkbx = bragg.mkbx;
    const int mkby = bragg.mkby;
    const float dkbx = bragg.dkbx;
    const float dkby = bragg.dkby;

    fbdxy.fill(0.F);

    const float kcuti = 1.F / c3.pbrag(2);

    // origin wave number space based on Nyquist
    float kxo = -((0.5F * static_cast<float>(mkbx)) * dkbx);
    if (fortran::mod(mkbx, 2) != 0) {
        kxo = kxo + (0.5F * dkbx);
    }

    float kyo = -((0.5F * static_cast<float>(mkby)) * dkby);
    if (fortran::mod(mkby, 2) != 0) {
        kyo = kyo + (0.5F * dkby);
    }

    for (int ic = 1; ic <= mcgrd; ++ic) {
        // MAXVAL skips NaNs: past the first element that is not, gfortran's loop
        // is SwanBraggScat.f90:690's maxss, with the element the destination
        // and the maximum the source. When all are NaN, MAXVAL gives NaN and
        // this loop -HUGE, and both fail the test below.
        float fmax = -std::numeric_limits<float>::max();
        for (fortran::Index j = fb.lbound(1); j <= fb.ubound(1); ++j) {
            for (fortran::Index i = fb.lbound(0); i <= fb.ubound(0); ++i) {
                fmax = fortran::maxss(std::abs(fb(i, j, ic)), fmax);
            }
        }
        if (!(fmax > 1.E-6F)) {
            continue;
        }

        const float d = dep2(ic);

        if (!(d > c3.depmin)) {
            continue;
        }

        float dm = 0.F;
        if (c2.varmud) {
            dm = mudl2(ic);
        } else {
            dm = c3.pmud(1);
        }

        // compute wave number for all frequencies

        // SWAN passes ARR for all the other results, which SWFBXY never reads.
        kscip1(m, io, msc, spcsig_, d, kwave.data(), arr.data(), arr.data(), arr.data());
        if (c3.imud == 1) {
            kscip2(m, io, msc, spcsig_, d, kwave.data(), arr.data(), arr.data(), arr.data(),
                   arr.data(), dm);
        }

        for (int is = 1; is <= msc; ++is) {
            const float k = kwave(is);
            const float kd = k * d;

            if (kd < 5.F) {
                const float kcoff2 = (kcuti * k) * (kcuti * k);

                for (int id = 1; id <= mdc; ++id) {
                    for (int ida = 1; ida <= mdc; ++ida) {
                        const float lx = k * (spcdir(id, 2) - spcdir(ida, 2));
                        const float ly = k * (spcdir(id, 3) - spcdir(ida, 3));

                        if ((lx * lx) + (ly * ly) > kcoff2) {
                            const float ikb = (lx - kxo) / dkbx;
                            const float jkb = (ly - kyo) / dkby;

                            int ik = 0;
                            float sxk2 = 0.F;
                            if (!(ikb > 0.F)) {
                                ik = 1;
                                sxk2 = 0.F;
                            } else if (!(ikb < static_cast<float>(mkbx - 1))) {
                                ik = mkbx - 1;
                                sxk2 = 1.F;
                            } else {
                                ik = static_cast<int>(ikb);
                                sxk2 = ikb - static_cast<float>(ik);
                                ik = ik + 1;
                            }

                            int jk = 0;
                            float syk2 = 0.F;
                            if (!(jkb > 0.F)) {
                                jk = 1;
                                syk2 = 0.F;
                            } else if (!(jkb < static_cast<float>(mkby - 1))) {
                                jk = mkby - 1;
                                syk2 = 1.F;
                            } else {
                                jk = static_cast<int>(jkb);
                                syk2 = jkb - static_cast<float>(jk);
                                jk = jk + 1;
                            }

                            const float sxk1 = 1.F - sxk2;
                            const float syk1 = 1.F - syk2;

                            fbdxy(ida, id, is, ic) = ((((sxk1 * syk1) * fb(ik, jk, ic)) +
                                                       ((sxk1 * syk2) * fb(ik, jk + 1, ic))) +
                                                      ((sxk2 * syk1) * fb(ik + 1, jk, ic))) +
                                                     ((sxk2 * syk2) * fb(ik + 1, jk + 1, ic));
                        }
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
