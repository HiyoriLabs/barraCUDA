// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/ssfill.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void ssfill(model::Modules& m, fortran::Io& io, float* spcsig_, float* spcdir_) {
    static int ient = 0;
    strace(m, io, ient, "SSFILL");
    model::Swcomm3& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<float, 1> spcsig(spcsig_, {msc});
    fortran::Array<float, 2>& sigpow = m.m_wcap.sigpow;

    if (!sigpow.allocated()) {
        sigpow.allocate({msc, 6});
    }

    c3.frintf = math::log(c3.shig / c3.slow) / static_cast<float>(msc - 1);
    const float sfac = math::exp(c3.frintf);
    c3.frinth = math::sqrt(sfac);
    spcsig(1) = c3.slow;
    for (int is = 2; is <= msc; ++is) {
        spcsig(is) = spcsig(is - 1) * sfac;
    }

    for (int is = 1; is <= msc; ++is) {
        sigpow(is, 1) = spcsig(is);
    }
    for (int is = 1; is <= msc; ++is) {
        sigpow(is, 2) = spcsig(is) * spcsig(is);
    }
    for (int k = 3; k <= 6; ++k) {
        for (int is = 1; is <= msc; ++is) {
            sigpow(is, k) = spcsig(is) * sigpow(is, k - 1);
        }
    }

    for (int id = 1; id <= mdc; ++id) {
        spcdir(id, 1) = c3.spdir1 + (static_cast<float>(id - 1) * c3.ddir);
        if (m.swcomm2.optg == 1) {
            if (std::abs(
                    fortran::modulo((spcdir(id, 1) - c3.alpc) + (0.25F * c3.pi), 0.5F * c3.pi) -
                    (0.25F * c3.pi)) < 1.E-6F) {
                const float olddir = spcdir(id, 1);
                spcdir(id, 1) = olddir + 2.E-6F;
                if (m.ocpcomm4.itest >= 50) {
                    io.write(m.ocpcomm4.printf, "(' Modified spectral direction', I4, 2(2X,F10.5))")
                        << id << ((olddir * 180.F) / c3.pi) << ((spcdir(id, 1) * 180.F) / c3.pi);
                }
            }
        }
        spcdir(id, 2) = math::cos(spcdir(id, 1));
        spcdir(id, 3) = math::sin(spcdir(id, 1));
        spcdir(id, 4) = spcdir(id, 2) * spcdir(id, 2);
        spcdir(id, 5) = spcdir(id, 2) * spcdir(id, 3);
        spcdir(id, 6) = spcdir(id, 3) * spcdir(id, 3);
    }
}

}  // namespace barracuda::swan
