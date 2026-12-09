// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "service/swreduce.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swreduce(model::Modules& m, fortran::Io& io, void* iptr, int ilen, int itype, int ityprd) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWREDUCE");
    }

    if (!m.m_parall.parll) {
        return;
    }

    if (itype == m.m_parall.swint) {
        swreduci(m, io, static_cast<int*>(iptr), ilen, ityprd);
    } else if (itype == m.m_parall.swreal) {
        swreducr(m, io, static_cast<float*>(iptr), ilen, ityprd);
    }
}

// Without MPI_ALLREDUCE, ITEMP is allocated and copied into IARR without
// ever being defined, so the reference leaves indeterminate values in IARR.
// The port copies zeros. Only a parallel run reaches this, which the serial
// build cannot make.
void swreduci(model::Modules& m, fortran::Io& io, int* iarr_, int ilen, int /*ityprd*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWREDUCI");
    }
    const fortran::ArrayView<int, 1> iarr(iarr_, {ilen});

    fortran::Array<int, 1> itemp({ilen});
    for (int i = 1; i <= ilen; ++i) {
        iarr(i) = itemp(i);
    }
    itemp.deallocate();
}

// As SWREDUCI: the reference copies its never-defined TEMP into ARR.
void swreducr(model::Modules& m, fortran::Io& io, float* arr_, int ilen, int /*ityprd*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWREDUCR");
    }
    const fortran::ArrayView<float, 1> arr(arr_, {ilen});

    fortran::Array<float, 1> temp({ilen});
    for (int i = 1; i <= ilen; ++i) {
        arr(i) = temp(i);
    }
    temp.deallocate();
}

}  // namespace barracuda::swan
