// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/insac.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void insac(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
           const float* dep2_, float* hsacc2_, float* sacc2_, const int* kgrpnt_, int i1myc,
           int i2myc) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "INSAC");
    }
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(hsacc2_, {c3.mcgrd});
    const fortran::ArrayView<float, 1> sacc2(sacc2_, {c3.mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});

    const int ix1 = par.lmxf ? 1 : 1 + model::MParall::ihalox;
    const int ix2 = par.lmxl ? mxc : mxc - model::MParall::ihalox;
    const int iy1 = par.lmyf ? i1myc : 1 + model::MParall::ihaloy;
    const int iy2 = par.lmyl ? i2myc : myc - model::MParall::ihaloy;

    for (int ix = ix1; ix <= ix2; ++ix) {
        for (int iy = iy1; iy <= iy2; ++iy) {
            const int ind = kgrpnt(ix, iy);
            if (dep2(ind) > c3.depmin) {
                float sme_t = 0.F;
                float sme_b = 0.F;
                for (int is = 1; is <= msc; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        const float acs2 = (spcsig(is) * spcsig(is)) * ac2(id, is, ind);
                        const float acs3 = spcsig(is) * acs2;
                        sme_b = sme_b + acs2;
                        sme_t = sme_t + acs3;
                    }
                }
                sme_b = (sme_b * c3.frintf) * c3.ddir;
                sme_t = (sme_t * c3.frintf) * c3.ddir;
                if (sme_b <= 0.F) {
                    sacc2(ind) = 1.E-20F;
                    hsacc2(ind) = 1.E-20F;
                } else {
                    // swancom1.f:5103 and 5104: maxss, 1.E-20 the source.
                    sacc2(ind) = fortran::maxss(sme_t / sme_b, 1.E-20F);
                    hsacc2(ind) = fortran::maxss(4.F * math::sqrt(sme_b), 1.E-20F);
                }
            } else {
                sacc2(ind) = 0.F;
                hsacc2(ind) = 0.F;
            }
        }
    }
}

}  // namespace barracuda::swan
