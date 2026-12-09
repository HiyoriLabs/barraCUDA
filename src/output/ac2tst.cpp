// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "output/ac2tst.hpp"

#include <algorithm>

#include "fortran/array.hpp"

namespace barracuda::swan {

void ac2tst(model::Modules& m, fortran::Io& io, const int* xytst_, const float* ac2_,
            const int* kgrpnt_) {
    const auto& c3 = m.swcomm3;
    const fortran::ArrayView<const int, 1> xytst(xytst_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, c3.mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const int print = m.ocpcomm4.printf;

    if (m.ocpcomm4.itest >= 100 && m.swcomm4.testfl) {
        for (int ii = 1; ii <= m.swcomm4.nptst; ++ii) {
            int index = 0;
            if (m.swcomm2.optg != 5) {
                const int ix = xytst(2 * ii - 1);
                const int iy = xytst(2 * ii);
                index = kgrpnt(ix, iy);
                io.write(print, "(/,'Spectrum for test point(index):', 2I5,2X,'(',I5,')')")
                    << (ix + m.m_parall.mxf) - 2 << (iy + m.m_parall.myf) - 2 << kgrpnt(ix, iy);
            } else {
                index = xytst(ii);
                io.write(print, "(/,'Spectrum for test point: (',I5,')')") << index;
            }
            for (int id = 1; id <= c3.mdc; ++id) {
                auto line = io.write(print, "(10(1X,E12.4))");
                for (int is = 1; is <= std::min(10, c3.msc); ++is) {
                    line << ac2(id, is, index);
                }
            }
        }
    }
}

}  // namespace barracuda::swan
