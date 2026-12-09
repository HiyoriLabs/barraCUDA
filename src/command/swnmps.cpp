// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/swnmps.hpp"

#include <cstddef>
#include <string_view>

#include "command/incstr.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void swnmps(model::Modules& m, fortran::Io& io, std::span<char> psname,
            fortran::Character<1>& pstype, int& mip, int& ierr) {
    static int ient = 0;
    strace(m, io, ient, "SWNMPS");

    ierr = 0;
    incstr(m, io, "SNAME", psname, "STA", "BOTTGRID");
    if (m.ocpcomm1.lencst > 8) {
        msgerr(m, io, 2, "SNAME is too long");
    }
    const std::string_view name(psname.data(), psname.size());
    const auto& fops = m.outp_data.fops;
    std::size_t cuops = 0;
    while (!fortran::equal(fops[cuops].psname.view(), name)) {
        if (cuops + 1 >= fops.size()) {
            msgerr(m, io, 2, "Set of output locations is not known");
            pstype = " ";
            mip = 0;
            ierr = 1;
            return;
        }
        ++cuops;
    }
    pstype = fops[cuops].pstype;
    if (pstype == "F" || pstype == "H") {
        mip = fops[cuops].opi(1) * fops[cuops].opi(2);
        m.swcomm1.alpq = fops[cuops].opr(5);
    } else {
        mip = fops[cuops].mip;
        m.swcomm1.alpq = 0.F;
    }
    if (m.ocpcomm4.itest >= 100) {
        io.write(m.ocpcomm4.prtest,
                 "(' exit SWNMPS, name:', A8, ' type:', A1,"
                 "'  num of p:', I5)")
            << name << pstype << mip;
    }
}

}  // namespace barracuda::swan
