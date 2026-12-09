// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/range4.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

BARRACUDA_HD void range4(model::Sweep& m, fortran::Io& io, int* wwint_, int iddlow, int iddtop) {
    const auto& c = m.swcomm3;
    const fortran::ArrayView<int, 1> wwint(wwint_, {24});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "RANGE4");
    }

    if (c.iquad < 3 && c.iquad > 0) {
        wwint(13) = iddlow - std::max(wwint(4), wwint(2));
        wwint(14) = iddtop + std::max(wwint(4), wwint(2));
    } else {
        wwint(13) = 1 - std::max(wwint(4), wwint(2));
        wwint(14) = c.mdc + std::max(wwint(4), wwint(2));
    }

    if (wwint(9) < wwint(15) || wwint(10) > wwint(16) || wwint(13) < wwint(17) ||
        wwint(14) > wwint(18)) {
        io.write(m.ocpcomm4.printf,
                 "( ' ** Error : array bounds and maxima in subr RANGE4, ',"
                 "           ' point ', 2I5,"
                 "         /,'            ISL,ISH : ',2I4, '   IDL,IDH : ',2I4,"
                 "         /,'            SMI,SMA : ',2I4, '   DMI,DMA : ',2I4)")
            << c.ixcgrd(1) << c.iycgrd(1) << wwint(9) << wwint(10) << wwint(13) << wwint(14)
            << wwint(15) << wwint(16) << wwint(17) << wwint(18);
        if (m.ocpcomm4.itest >= 50) {
            io.write(m.ocpcomm4.prtest, "(' MSC, MDC, IDDLOW, IDDTOP: ', 4I5)")
                << c.msc << c.mdc << iddlow << iddtop;
        }
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 60) {
        io.write(m.ocpcomm4.prtest, "(' RANGE4: IDM1 IDP1 ISM1 ISP1    :',4I5)")
            << wwint(4) << wwint(2) << wwint(8) << wwint(6);
        io.write(m.ocpcomm4.prtest, "(' RANGE4: ISCLW ISCHG IQUAD      :',3I5)")
            << wwint(11) << wwint(12) << c.iquad;
        io.write(m.ocpcomm4.prtest, "(' RANGE4: ISLOW ISHGH IDLOW IDHGH:',4I5)")
            << wwint(9) << wwint(10) << wwint(13) << wwint(14);
        io.write(m.ocpcomm4.prtest, "(' RANGE4: MS4MI MS4MA MD4MI MD4MA:',4I5)")
            << wwint(15) << wwint(16) << wwint(17) << wwint(18);
        io.write(m.ocpcomm4.printf, "*");
    }
}

}  // namespace barracuda::swan
