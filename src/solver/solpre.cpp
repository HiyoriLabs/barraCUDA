// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/solpre.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

// IDTOT, ISTOT, IDDLOW and IDDTOP are not used.
BARRACUDA_HD void solpre(model::Sweep& m, fortran::Io& io, const float* ac2_, float* ac2old_,
                         float* imatra_, float* imatla_, float* imatda_, float* imatua_,
                         float* imat5l_, float* imat6u_, const int* idcmin_, const int* idcmax_,
                         const bool* anybin_, int /*idtot*/, int /*istot*/, int /*iddlow*/,
                         int /*iddtop*/, int isstop, const float* spcsig_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SOLPRE");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat5l(imat5l_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat6u(imat6u_, {mdc, msc});
    const fortran::ArrayView<float, 2> ac2old(ac2old_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const int kcgrd = c3.kcgrd(1);

    const float alfa = c3.pnums(30);
    if (alfa > 0.F && c3.nstatc == 0) {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                imatda(id, is) = imatda(id, is) + (alfa * spcsig(is));
                imatra(id, is) = imatra(id, is) + ((alfa * spcsig(is)) * ac2(id, is, kcgrd));
            }
        });
    }

    if (c3.icur == 1 || !c3.fulcir) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
            if (!anybin(id, is)) {
                imatla(id, is) = 0.F;
                imatda(id, is) = 1.F;
                imatua(id, is) = 0.F;
                imatra(id, is) = ac2(id, is, kcgrd);
                imat5l(id, is) = 0.F;
                imat6u(id, is) = 0.F;
            }
        });
    }

    fortran::do_concurrent(1, mdc, 1, msc,
                           [&](int id, int is) { ac2old(id, is) = ac2(id, is, kcgrd); });

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 70) {
        const int printf = m.ocpcomm4.printf;
        io.write(printf, "(' SOLPRE: Matrix values for point:', 2I5)")
            << (c3.ixcgrd(1) + m.m_parall.mxf) - 2 << (c3.iycgrd(1) + m.m_parall.myf) - 2;
        io.write(printf,
                 "('  bin     diagonal     r.h.s.        ID-1        ID+1',"
                 "'         IS-1         IS+1')");
        for (int is = 1; is <= isstop; ++is) {
            const int id_min = idcmin(is);
            const int id_max = idcmax(is);
            for (int iddum = id_min; iddum <= id_max; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                if (m.swcomm2.dyndep || c3.icur == 1) {
                    io.write(printf, "(2I3,6(1X,E12.4))")
                        << id << is << imatda(id, is) << imatra(id, is) << imatla(id, is)
                        << imatua(id, is) << imat5l(id, is) << imat6u(id, is);
                } else {
                    io.write(printf, "(2I3,6(1X,E12.4))")
                        << id << is << imatda(id, is) << imatra(id, is) << imatla(id, is)
                        << imatua(id, is);
                }
            }
        }
    }
}

}  // namespace barracuda::swan
