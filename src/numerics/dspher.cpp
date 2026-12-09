// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/dspher.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// DSPHER for the module type M: model::Sweep in the sweep on both backends,
// and model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void dspher_body(M& m, fortran::Io& io, float* cad_, const float* cax_,
                              const float* cay_, const bool* /*anybin_*/, const float* ycgrid_,
                              const float* ecos_, const float* esin_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "DSPHER");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<float, 3> cad(cad_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});

    const int ix = c3.ixcgrd(1);
    const int iy = c3.iycgrd(1);
    const float tanlat = math::tan(c3.degrad * (ycgrid(ix, iy) + m.swcomm2.yoffs));

    // The directions at once, each changing its own bins.
    fortran::do_concurrent(1, mdc, [&](int id) {
        const float cttmp = (ecos(id) * tanlat) / m.swcomm4.rearth;
        for (int is = 1; is <= msc; ++is) {
            cad(id, is, 1) = cad(id, is, 1) -
                             ((cax(id, is, 1) * ecos(id)) + (cay(id, is, 1) * esin(id))) * cttmp;
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void dspher(model::Sweep& m, fortran::Io& io, float* cad_, const float* cax_,
                         const float* cay_, const bool* anybin_, const float* ycgrid_,
                         const float* ecos_, const float* esin_) {
    dspher_body(m, io, cad_, cax_, cay_, anybin_, ycgrid_, ecos_, esin_);
}
#endif

void dspher(model::Modules& m, fortran::Io& io, float* cad_, const float* cax_, const float* cay_,
            const bool* anybin_, const float* ycgrid_, const float* ecos_, const float* esin_) {
    dspher_body(m, io, cad_, cax_, cay_, anybin_, ycgrid_, ecos_, esin_);
}

}  // namespace barracuda::swan
