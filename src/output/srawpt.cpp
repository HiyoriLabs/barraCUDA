// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/srawpt.hpp"

#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"
#include "service/degcnv.hpp"

namespace barracuda::swan {

void srawpt(model::Modules& m, fortran::Io& io, int nref, const int* voqr_, const float* voq_,
            int mxk, int myk) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SRAWPT");
    }
    const auto& c1 = m.swcomm1;
    const auto& c3 = m.swcomm3;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<const float, 2> voq(voq_,
                                                 {static_cast<fortran::Index>(mxk) * myk, assumed});
    // VOQ(IP,COLUMN). A quantity without a column has VOQR 0, as NPART has
    // when a BLOCK command names it but not PARTITION, and SWAN then reads
    // VOQ(IP,0), outside VOQ; 0 here.
    const auto value = [&voq](int ip, int column) { return column >= 1 ? voq(ip, column) : 0.F; };
    fortran::Fixed<float, 10> hspt{};
    fortran::Fixed<float, 10> tppt{};
    fortran::Fixed<float, 10> wlpt{};
    fortran::Fixed<float, 10> dirpt{};
    fortran::Fixed<float, 10> dspt{};
    fortran::Fixed<float, 10> wfpt{};
    constexpr std::string_view row = "(I3,F8.2,F8.2,F8.2,F9.2,F9.2,F7.2)";

    for (int iyk = myk; iyk >= 1; --iyk) {
        for (int ixk = 1; ixk <= mxk; ++ixk) {
            const int ip = ((iyk - 1) * mxk) + ixk;
            const float hs = value(ip, voqr(10));
            const float tp = value(ip, voqr(12));
            const float dir = value(ip, voqr(13));
            if (hs != c1.ovexcv(10) && tp != c1.ovexcv(12) && dir != c1.ovexcv(13)) {
                const float xp = value(ip, voqr(1));
                const float yp = value(ip, voqr(2));
                const float dep = value(ip, voqr(4));
                const float dspr = value(ip, voqr(16));
                const float wl = value(ip, voqr(17));
                const int npt = static_cast<int>(value(ip, voqr(171)));
                const float ux = value(ip, voqr(26));
                const float uy = value(ip, voqr(26) + 1);
                const float uabs = math::sqrt((ux * ux) + (uy * uy));
                float udir = (math::atan2(uy, ux) * 180.F) / c3.pi;
                if (!c3.bnaut) {
                    udir = udir + ((c1.alcq * 180.F) / c3.pi);
                }
                if (udir < 0.F) {
                    udir = udir + 360.F;
                }
                udir = degcnv(m, io, udir);
                const float cx = value(ip, voqr(5));
                const float cy = value(ip, voqr(5) + 1);
                const float cabs = math::sqrt((cx * cx) + (cy * cy));
                float cdir = (math::atan2(cy, cx) * 180.F) / c3.pi;
                if (cdir > 360.F) {
                    cdir = cdir - 360.F;
                }
                if (cdir < 0.F) {
                    cdir = cdir + 360.F;
                }
                for (int ii = 0; ii <= 9; ++ii) {
                    hspt(ii + 1) = value(ip, voqr(100 + ii));
                    tppt(ii + 1) = value(ip, voqr(110 + ii));
                    wlpt(ii + 1) = value(ip, voqr(120 + ii));
                    dirpt(ii + 1) = value(ip, voqr(130 + ii));
                    dspt(ii + 1) = value(ip, voqr(140 + ii));
                    wfpt(ii + 1) = value(ip, voqr(150 + ii));
                }
                if (c3.nstatm == 1) {
                    if (m.swcomm4.kspher == 0) {
                        io.write(nref, "(A9,X,A6,2F14.4,A14,I3,F7.1,F5.1,F6.1,F5.1,F6.1)")
                            << c1.chtime.substr(1, 8) << c1.chtime.substr(10, 16) << yp << xp
                            << "'grid_point'" << npt << dep << uabs << udir << cabs << cdir;
                    } else {
                        io.write(nref, "(A9,X,A6,2F12.6,A14,I3,F7.1,F5.1,F6.1,F5.1,F6.1)")
                            << c1.chtime.substr(1, 8) << c1.chtime.substr(10, 16) << yp << xp
                            << "'grid_point'" << npt << dep << uabs << udir << cabs << cdir;
                    }
                } else {
                    if (m.swcomm4.kspher == 0) {
                        io.write(nref, "(16X,2F14.4,A14,I3,F7.1,F5.1,F6.1,F5.1,F6.1)")
                            << yp << xp << "'grid_point'" << npt << dep << uabs << udir << cabs
                            << cdir;
                    } else {
                        io.write(nref, "(16X,2F12.6,A14,I3,F7.1,F5.1,F6.1,F5.1,F6.1)")
                            << yp << xp << "'grid_point'" << npt << dep << uabs << udir << cabs
                            << cdir;
                    }
                }
                io.write(nref, row) << 0 << hs << tp << wl << dir << dspr << 999.99F;
                for (int ii = 1; ii <= npt; ++ii) {
                    io.write(nref, row) << ii << hspt(ii) << tppt(ii) << wlpt(ii) << dirpt(ii)
                                        << dspt(ii) << wfpt(ii);
                }
            }
        }
    }
}

}  // namespace barracuda::swan
