// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/filsin.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// FILSIN for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void filsin_body(M& m, fortran::Io& io, const float* memsin_, const int* idcmin_,
                              const int* idcmax_, float* imatra_, const bool* anywnd_,
                              float* plwnds_, int isstop, float* genc0_, float aiceloc) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, model::Swcomm3::mgenr});
    const fortran::ArrayView<const float, 3> memsin(memsin_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});
    const int kcgrd1 = c3.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "filsin");
    }

    float factor_on_sin = (1.F - aiceloc * (1.F - c3.icewind));

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (anywnd(id) || c3.zieger) {
                float memsins = memsin(id, is, kcgrd1);
                if (aiceloc > 0.F) {
                    memsins = memsins * factor_on_sin;
                }
                if (testfl) {
                    plwnds(id, is, m.swcomm4.iptst) = plwnds(id, is, m.swcomm4.iptst) + memsins;
                }
                imatra(id, is) = imatra(id, is) + memsins;
                if constexpr (model::kRecordAdddis) {
                    genc0(id, is, 1) = genc0(id, is, 1) + memsins;
                }
            }
        }
    });

    if (testfl && itest > 50) {
        io.write(printf_, "(' FILSIN: ID_MIN ID_MAX MSC ISTOP :',4i6)")
            << idcmin(1) << idcmax(1) << msc << isstop;
        if (itest > 100) {
            for (int is = 1; is <= isstop; ++is) {
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    float memsins = memsin(id, is, kcgrd1);
                    if (aiceloc > 0.F) {
                        factor_on_sin = (1.F - aiceloc * (1.F - c3.icewind));
                        memsins = memsins * factor_on_sin;
                    }
                    io.write(printf_, "(' FILSIN: IS ID MEMSIN()          :',2i6,e12.4)")
                        << is << id << memsins;
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void filsin(model::Sweep& m, fortran::Io& io, const float* memsin_, const int* idcmin_,
                         const int* idcmax_, float* imatra_, const bool* anywnd_, float* plwnds_,
                         int isstop, float* genc0_, float aiceloc) {
    filsin_body(m, io, memsin_, idcmin_, idcmax_, imatra_, anywnd_, plwnds_, isstop, genc0_,
                aiceloc);
}
#endif

void filsin(model::Modules& m, fortran::Io& io, const float* memsin_, const int* idcmin_,
            const int* idcmax_, float* imatra_, const bool* anywnd_, float* plwnds_, int isstop,
            float* genc0_, float aiceloc) {
    filsin_body(m, io, memsin_, idcmin_, idcmax_, imatra_, anywnd_, plwnds_, isstop, genc0_,
                aiceloc);
}

}  // namespace barracuda::swan
