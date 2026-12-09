// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/hjlim.hpp"

#include <algorithm>
#include <cmath>

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// HJLIM for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void hjlim_body(M& m, float* ac2_, const float* ac2old_, const float* /*cgo_*/,
                             const float* kwave_, const float* spcsig_, const bool* anybin_,
                             int* islmin_, int* nflim_, float qb_loc, const float* ustar_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> ac2old(ac2old_, {mdc, msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<int, 1> islmin(islmin_, {c3.mcgrd});
    const fortran::ArrayView<int, 1> nflim(nflim_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> ustar(ustar_, {c3.mcgrd});
    const int kcgrd = c3.kcgrd(1);

    // DT is REAL*8, so the last two products are in double precision.
    const float c_hj = static_cast<float>(
        (static_cast<double>(((c3.pi2 * c3.pi2) * 3.0F) * 1.0E-7F) * m.timecomm.dt) *
        static_cast<double>(spcsig(msc)));
    const float spm_nond = (c3.pi2 * 5.6F) * 1.0E-3F;
    // Every limited bin adds to NFLIM and lowers ISLMIN at the point, so one
    // lane of a warp limits them all, in SWAN's order.
    fortran::on_one_lane([&] {
        if (msc > 3) {
            for (int is = 1; is <= msc; ++is) {
                // swancom1.f:8121: maxss, USTAR the source.
                const float ufric_vel =
                    fortran::maxss((c3.grav * spm_nond) / spcsig(is), ustar(kcgrd));
                const float dac2mx =
                    std::abs((c_hj * ufric_vel) / (fortran::powi<3>(spcsig(is)) * kwave(is, 1)));
                for (int id = 1; id <= mdc; ++id) {
                    if (anybin(id, is) && ac2(id, is, kcgrd) > ac2old(id, is) + dac2mx) {
                        ac2(id, is, kcgrd) = ac2old(id, is) + dac2mx;
                        nflim(kcgrd) = nflim(kcgrd) + 1;
                        islmin(kcgrd) = std::min(is, islmin(kcgrd));
                    }
                }
                if (qb_loc < c3.pnums(28)) {
                    for (int id = 1; id <= mdc; ++id) {
                        if (anybin(id, is) && ac2(id, is, kcgrd) < ac2old(id, is) - dac2mx) {
                            ac2(id, is, kcgrd) = ac2old(id, is) - dac2mx;
                            nflim(kcgrd) = nflim(kcgrd) + 1;
                            islmin(kcgrd) = std::min(is, islmin(kcgrd));
                        }
                    }
                }
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, so that on a device its registers don't weigh on the sweep
// with the other limiters.
__attribute__((noinline)) BARRACUDA_HD void hjlim(model::Sweep& m, float* ac2_,
                                                  const float* ac2old_, const float* cgo_,
                                                  const float* kwave_, const float* spcsig_,
                                                  const bool* anybin_, int* islmin_, int* nflim_,
                                                  float qb_loc, const float* ustar_) {
    hjlim_body(m, ac2_, ac2old_, cgo_, kwave_, spcsig_, anybin_, islmin_, nflim_, qb_loc, ustar_);
}
#endif

void hjlim(model::Modules& m, float* ac2_, const float* ac2old_, const float* cgo_,
           const float* kwave_, const float* spcsig_, const bool* anybin_, int* islmin_,
           int* nflim_, float qb_loc, const float* ustar_) {
    hjlim_body(m, ac2_, ac2old_, cgo_, kwave_, spcsig_, anybin_, islmin_, nflim_, qb_loc, ustar_);
}

}  // namespace barracuda::swan
