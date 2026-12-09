// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "service/swexchg.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swexchg(model::Modules& m, fortran::Io& io, float* field_, const int* kgrpnt_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWEXCHG");
    }

    if (!m.m_parall.parll) {
        return;
    }

    const auto& c3 = m.swcomm3;
    const fortran::ArrayView<const int, 1> kgrpnt(kgrpnt_,
                                                  {static_cast<fortran::Index>(c3.mxc) * c3.myc});
    const fortran::ArrayView<float, 1> field(field_, {c3.mcgrd});
    const auto& iblkad = m.m_parall.iblkad;
    // Every element the receiving loop reads was set by the sending loop,
    // for the same neighbour if not a later one.
    fortran::Array<float, 1> work({std::max(c3.mxc, c3.myc)});

    const int nneigh = iblkad(1);
    for (int inb = 1; inb <= nneigh; ++inb) {
        const int idom = iblkad((3 * inb) - 1);
        const int istart = iblkad((3 * inb) + 1);
        const int novlu = iblkad(istart);
        for (int k = 1; k <= novlu; ++k) {
            work(k) = field(kgrpnt(iblkad(istart + k)));
        }
        const int itag = 2;
        swsendnb(m, io, work.data(), novlu, m.m_parall.swreal, idom, itag);
        if (stpnow(m, io)) {
            return;
        }
    }

    for (int inb = 1; inb <= nneigh; ++inb) {
        const int idom = iblkad((3 * inb) - 1);
        const int istart = iblkad((3 * inb) + 1);
        const int novlu = iblkad(istart);
        const int itag = 2;
        swrecvnb(m, io, work.data(), novlu, m.m_parall.swreal, idom, itag);
        if (stpnow(m, io)) {
            return;
        }
        for (int k = 1; k <= novlu; ++k) {
            field(kgrpnt(iblkad(istart + novlu + k))) = work(k);
        }
    }
}

void swsendnb(model::Modules& m, fortran::Io& io, void* /*iptr*/, int /*ilen*/, int /*itype*/,
              int /*idest*/, int /*itag*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSENDNB");
    }

    if (!m.m_parall.parll) {
        return;
    }
}

void swrecvnb(model::Modules& m, fortran::Io& io, void* /*iptr*/, int /*ilen*/, int /*itype*/,
              int /*isource*/, int /*itag*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWRECVNB");
    }

    if (!m.m_parall.parll) {
        return;
    }
}

}  // namespace barracuda::swan
