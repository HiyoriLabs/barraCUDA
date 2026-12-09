// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "output/wrspec.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void wrspec(model::Modules& m, fortran::Io& io, int nref, const float* acloc_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "WRSPEC");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 2> acloc(acloc_, {mdc, msc});

    // first determine maximum energy density
    float efac = 0.F;
    for (int id = 1; id <= mdc; ++id) {
        for (int is = 1; is <= msc; ++is) {
            // swanser.f:5558 and 5560 share one maxss, with the new value the
            // source.
            if (acloc(id, is) >= 0.F) {
                efac = fortran::maxss(efac, acloc(id, is));
            } else {
                efac = fortran::maxss(efac, 10.F * std::abs(acloc(id, is)));
            }
        }
    }
    if (efac <= 1.E-10F) {
        io.write(nref, "(A4)") << "ZERO";
    } else {
        efac = (1.01F * efac) * fortran::powi(10.F, -m.outp_data.dec_spec);
        // factor PI/180 introduced to account for change from rad to degr
        // factor 2*PI to account for transition from rad/s to Hz
        io.write(nref, "('FACTOR', /, E18.8)") << ((efac * 2.F) * (c3.pi * c3.pi)) / 180.F;
        for (int is = 1; is <= msc; ++is) {
            // write spectral energy densities to file
            auto line = io.write(nref, m.outp_data.fix_spec.view());
            for (int id = 1; id <= mdc; ++id) {
                line << fortran::nint(acloc(id, is) / efac);
            }
        }
    }
}

}  // namespace barracuda::swan
