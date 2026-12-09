// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/windp2.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

BARRACUDA_HD void windp2(model::Sweep& m, fortran::Io& io, int idwmin, int idwmax, float /*sigpkd*/,
                         float fpm, float& etotw, const float* ac2_, const float* spcsig_,
                         float /*wind10*/) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const int k1 = c.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "WINDP2");
    }

    int isfpm = msc;
    float facint = 0.F;
    for (int is = 1; is <= msc; ++is) {
        const float sig = spcsig(is);
        if (c.frinth * sig > 0.7F * fpm) {
            isfpm = is;
            facint = (c.frinth - (0.7F * fpm) / sig) / (c.frinth - 1.F / c.frinth);
            break;
        }
    }

    // SIG and ATOTD keep the values of the last frequency for the tail.
    float sig = 0.F;
    float atotd = 0.F;
    etotw = 0.F;
    for (int is = isfpm; is <= msc; ++is) {
        sig = spcsig(is);
        atotd = 0.F;
        for (int iddum = idwmin; iddum <= idwmax; ++iddum) {
            const int id = ((iddum - 1 + mdc) % mdc) + 1;
            atotd = atotd + ac2(id, is, k1);
        }
        if (is == isfpm) {
            etotw = etotw + (((facint * c.frintf) * (sig * sig)) * c.ddir) * atotd;
        } else {
            etotw = etotw + ((c.frintf * (sig * sig)) * c.ddir) * atotd;
        }
    }
    etotw = etotw + ((c.pwtail(6) * (sig * sig)) * c.ddir) * atotd;

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 70) {
        io.write(m.ocpcomm4.printf, "*");
        io.write(m.ocpcomm4.printf, "(' WINDP2: IWND IDWMIN IDWMAX ISFPM ETOTW:',4I6,1X,E12.4)")
            << c.iwind << idwmin << idwmax << isfpm << etotw;
    }
}

}  // namespace barracuda::swan
