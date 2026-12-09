// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanIEM.ftn90.

#include "physics/swaniemmeanwav.hpp"

#include <cstddef>
#include <span>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/chgbas.hpp"

namespace barracuda::swan {

void swaniemmeanwav(model::Modules& m, fortran::Io& io, const float* ac2_, const float* hsibc_,
                    const float* spcsig_, const int* kgrpnt_, float* hs_) {
    using fortran::Bounds;
    const auto& c3 = m.swcomm3;
    auto& iem = m.swaniem;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 1> hs(hs_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> hsibc(hsibc_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    // E keeps the variance density of the last boundary point. Without one
    // SWAN leaves it undefined; the port has zeros.
    fortran::Array<float, 2> e({Bounds(mdc), Bounds(msc)});
    fortran::Array<float, 1> sum0({Bounds(msc)});
    fortran::Array<float, 1> spec1({Bounds(msc)});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanIEMmeanwav");
    }

    const float rho = c3.pwind(17);

    for (int iy = 1; iy <= c3.myc; ++iy) {
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            const int indx = kgrpnt(ix, iy);

            // SUM0 = SUM(AC2(:,:,INDX),DIM=1) * SPCSIG**2 * FRINTF * DDIR
            for (int is = 1; is <= msc; ++is) {
                float sum = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    sum = sum + ac2(id, is, indx);
                }
                sum0(is) = ((sum * (spcsig(is) * spcsig(is))) * c3.frintf) * c3.ddir;
            }

            float m0 = 0.F;
            for (int is = 1; is <= msc; ++is) {
                m0 = m0 + sum0(is);
            }

            // compute significant wave height (tail not included)
            if (m0 > 1.E-8F) {
                hs(indx) = 4.F * math::sqrt(m0);
            } else {
                hs(indx) = 0.F;
            }

            if (hsibc(indx) > 1.E-25F) {
                for (int id = 1; id <= mdc; ++id) {
                    for (int is = 1; is <= msc; ++is) {
                        e(id, is) = ac2(id, is, indx) * spcsig(is);
                    }
                }
            }
        }
    }

    // determine frequency range and number of frequencies (uniformly distributed)
    const float df = c3.pi2 * iem.dfiem;
    const float fmin = spcsig(1);
    const float fmax = spcsig(msc);
    iem.nf = fortran::nint((fmax - fmin) / df) + 1;

    if (!iem.freq.allocated()) {
        iem.freq.allocate({Bounds(iem.nf)});
    }

    iem.freq(1) = fmin;
    for (int is = 2; is <= iem.nf; ++is) {
        iem.freq(is) = iem.freq(is - 1) + df;
    }

    fortran::Array<float, 1> spec2({Bounds(iem.nf)});

    if (!iem.e0.allocated()) {
        iem.e0.allocate({Bounds(mdc), Bounds(iem.nf)});
    }

    // for each direction, interpolate over uniformly distributed frequencies
    // while keeping energy constant
    for (int id = 1; id <= mdc; ++id) {
        for (int is = 1; is <= msc; ++is) {
            spec1(is) = e(id, is);
        }
        chgbas(m, io, spcsig_, iem.freq.data(), 0.F, spec1.data(), spec2.data(), msc, iem.nf,
               m.ocpcomm4.itest, m.ocpcomm4.prtest);
        for (int is = 1; is <= iem.nf; ++is) {
            iem.e0(id, is) = spec2(is);
        }
    }

    // E0 = RHO * GRAV * E0 * DF * DDIR, over the whole of E0
    for (float& e0 : std::span<float>(iem.e0.data(), static_cast<std::size_t>(iem.e0.size()))) {
        e0 = (((rho * c3.grav) * e0) * df) * c3.ddir;
    }
}

}  // namespace barracuda::swan
