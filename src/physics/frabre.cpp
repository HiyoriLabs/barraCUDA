// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "physics/frabre.hpp"

#include "command/ocpmix.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void frabre(model::Sweep& m, fortran::Io& io, float hm, float etot, float& qbloc,
                         float kteta) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "FRABRE");
    }

    float b = 0.F;
    if (hm > 0.F && etot >= 0.F) {
        b = math::sqrt((8.F * etot) / (hm * hm));
        b = b / math::sqrt(kteta);
    } else {
        b = 0.0F;
    }

    // SWAN leaves QO unset when B > 1, where it is not used.
    float qo = 0.F;
    if (b <= 0.5F) {
        qo = 0.F;
    } else if (b <= 1.0F) {
        const float base = 2.F * b - 1.F;
        qo = base * base;
    }

    if (b <= 0.2F) {
        qbloc = 0.0F;
    } else if (b < 1.0F) {
        const float b2 = b * b;
        const float z = math::exp((qo - 1.F) / b2);
        qbloc = qo - (b2 * (qo - z)) / (b2 - z);
    } else {
        qbloc = 1.0F;
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 110) {
        io.write(m.ocpcomm4.printf, "(' FRABRE: ETOT  HM  B  QB     : ',4E12.4)")
            << etot << hm << b << qbloc;
    }
}

}  // namespace barracuda::swan
