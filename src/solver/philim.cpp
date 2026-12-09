// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/philim.hpp"

#include <algorithm>
#include <cmath>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void philim(model::Sweep& m, float* ac2_, const float* ac2old_, const float* cgo_,
                         const float* kwave_, const float* spcsig_, const bool* anybin_,
                         int* islmin_, int* nflim_, float qb_loc) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> ac2old(ac2old_, {mdc, msc});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<int, 1> islmin(islmin_, {c3.mcgrd});
    const fortran::ArrayView<int, 1> nflim(nflim_, {c3.mcgrd});
    const int kcgrd = c3.kcgrd(1);

    if (msc > 3) {
        for (int is = 1; is <= msc; ++is) {
            const float dac2mx =
                std::abs((c3.pnums(20) * 0.0081F) /
                         (((2.F * spcsig(is)) * fortran::powi<3>(kwave(is, 1))) * cgo(is, 1)));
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
}

}  // namespace barracuda::swan
