// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/hsobnd.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void hsobnd(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* hsibc_, const int* kgrpnt_) {
    static int ient = 0;
    static bool hsrr = true;
    strace(m, io, ient, "HSOBND");
    const auto& c3 = m.swcomm3;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> hsibc(hsibc_, {c3.mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});

    hsrr = true;
    for (int iy = c3.myc; iy >= 1; --iy) {
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            const int indx = kgrpnt(ix, iy);
            if (hsibc(indx) > 1.E-25F) {
                float etot = 0.F;
                for (int id = 1; id <= c3.mdc; ++id) {
                    for (int is = 1; is <= c3.msc; ++is) {
                        etot = etot + ((spcsig(is) * spcsig(is)) * ac2(id, is, indx));
                    }
                }
                float hsc = 0.F;
                if (etot > 1.E-8F) {
                    hsc = 4.F * math::sqrt((etot * c3.frintf) * c3.ddir);
                } else {
                    hsc = 0.F;
                }
                const float hsrel = std::abs(hsibc(indx) - hsc) / hsibc(indx);
                if (hsrel > c3.hsrerr) {
                    if (hsrr) {
                        io.write(printf, "*")
                            << " ** WARNING : " << "Differences in wave height at the boundary";
                        io.write(printf,
                                 "(' Relative difference between input and ',"
                                 "'computation >= ', F6.2)")
                            << c3.hsrerr;
                        io.write(printf, "*")
                            << "                        Hs[m]" << "      Hs[m]      Hs[-]";
                        io.write(printf, "*")
                            << "    ix    iy  index   (input)" << " (computed) (relative)";
                        io.write(printf, "*")
                            << " ----------------------------" << "----------------------";
                        hsrr = false;
                    }
                    io.write(printf, "(2(1x,I5),I7,3(1x,F10.2))")
                        << (ix + m.m_parall.mxf) - 1 << (iy + m.m_parall.myf) - 1 << indx
                        << hsibc(indx) << hsc << hsrel;
                }
            }
        }
    }

    io.write(printf, "*");
    if (m.ocpcomm4.itest >= 150) {
        io.write(printf, "*") << "Values of wave height at boundary (HSOBND)";
        io.write(printf, "*") << "------------------------------------------";
        for (int iy = c3.myc; iy >= 1; --iy) {
            auto w = io.write(printf, "(13F8.3)");
            for (int ix = 1; ix <= c3.mxc; ++ix) {
                w << hsibc(kgrpnt(ix, iy));
            }
        }
    }
}

}  // namespace barracuda::swan
