// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "service/swcollect.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/unported.hpp"

namespace barracuda::swan {

void swcollect(model::Modules& m, fortran::Io& io, float* fieldgl_, const float* field_,
               bool full) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCOLLECT");
    }
    const auto& c3 = m.swcomm3;
    const int size = full ? c3.mxc * c3.myc : c3.mcgrd;
    const fortran::ArrayView<const float, 1> field(field_, {size});
    const fortran::ArrayView<float, 1> fieldgl(fieldgl_, {size});

    if (!m.m_parall.parll) {
        for (int indx = 1; indx <= size; ++indx) {
            fieldgl(indx) = field(indx);
        }
    } else {
        fortran::unported("SWGATHER");
    }
}

}  // namespace barracuda::swan
