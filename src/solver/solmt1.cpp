// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/solmt1.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// SOLMT1 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void solmt1_body(M& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                              float* ac2_, float* imatra_, float* imatda_, float* imatua_,
                              float* imatla_, int isstop, const bool* anyblk_, int iddlow,
                              int iddtop) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SOLMT1");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const bool, 2> anyblk(anyblk_, {mdc, msc});
    const int kcgrd = c3.kcgrd(1);
#ifdef __CUDA_ARCH__
    // The frequencies are solved at once, each with its own column of ICOLU2.
    fortran::Automatic<float, 2> icolu2s({mdc, msc});
#else
    fortran::Array<float, 1> icolu2({mdc});
#endif

    // Blocked bins, whose CFL number is too large for the explicit scheme,
    // are not propagated in this sweep. Each frequency clears its own: a
    // range of directions longer than the circle passes some twice.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (anyblk(id, is)) {
                imatla(id, is) = 0.F;
                imatda(id, is) = 1.F;
                imatua(id, is) = 0.F;
                imatra(id, is) = 0.F;
            }
        }
    });

    // The frequencies at once: each system is in its own column of the
    // coefficients and of AC2.
    fortran::do_concurrent(1, msc, [&](int is) {
#ifdef __CUDA_ARCH__
        const fortran::ArrayView<float, 1> icolu2(&icolu2s(1, is), {mdc});
#endif
        for (int id = 1; id <= mdc; ++id) {
            icolu2(id) = 0.F;
        }
        int idlow = 0;
        int idtop = 0;
        if (idcmin(is) <= idcmax(is)) {
            idlow = idcmin(is);
            idtop = idcmax(is);
        } else {
            idlow = 1;
            idtop = mdc;
        }
        // Over the whole circle, the system has coefficients in its bottom
        // left and top right corners.
        float cormat = 0.F;
        if (idlow == 1 && idtop == mdc) {
            cormat = imatua(mdc, is);
            icolu2(1) = imatla(1, is);
        } else {
            cormat = 0.F;
            icolu2(1) = 0.F;
        }

        for (int iddum = idlow + 1; iddum <= idtop; ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const int iidm = fortran::mod(iddum - 2 + mdc, mdc) + 1;
            const float sp = imatda(iidm, is);
            float temp = 0.F;
            float temp1 = 0.F;
            if (std::abs(sp) <= 1.E-20F) {
                temp = imatla(id, is) / fortran::sign(1.E-20F, sp);
                temp1 = cormat / fortran::sign(1.E-20F, sp);
            } else {
                temp = imatla(id, is) / sp;
                temp1 = cormat / sp;
            }
            imatda(id, is) = imatda(id, is) - (temp * imatua(iidm, is));
            imatra(id, is) = imatra(id, is) - (temp * imatra(iidm, is));
            imatra(idtop, is) = imatra(idtop, is) - (temp1 * imatra(iidm, is));
            cormat = 0.F - (temp1 * imatua(iidm, is));
            if (iddum < idtop - 1) {
                icolu2(id) = -(temp * icolu2(iidm));
            } else {
                imatua(id, is) = imatua(id, is) - (temp * icolu2(iidm));
            }
            if (iddum < idtop) {
                imatda(idtop, is) = imatda(idtop, is) - (temp1 * icolu2(iidm));
            } else {
                imatda(idtop, is) = imatda(idtop, is) - (temp1 * imatua(iidm, is));
            }
        }

        float sp = imatda(idtop, is);
        float temp = 0.F;
        if (std::abs(sp) <= 1.E-20F) {
            temp = fortran::sign(1.E-20F, sp);
        } else {
            temp = sp;
        }
        ac2(idtop, is, kcgrd) = imatra(idtop, is) / temp;
        for (int j = 1; j <= idtop - idlow; ++j) {
            const int iddum = idtop - j;
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const int iidp = fortran::mod(iddum + mdc, mdc) + 1;
            sp = imatda(id, is);
            if (std::abs(sp) <= 1.E-20F) {
                temp = fortran::sign(1.E-20F, sp);
            } else {
                temp = sp;
            }
            ac2(id, is, kcgrd) = ((imatra(id, is) - (imatua(id, is) * ac2(iidp, is, kcgrd))) -
                                  (icolu2(id) * ac2(idtop, is, kcgrd))) /
                                 temp;
        }

        if (m.ocpcomm4.itest >= 13 && m.swcomm4.testfl) {
            io.write(printf, "*") << "SOLMT1";
            io.write(printf, "*") << " matrix coefficients after pivoting ";
            io.write(printf, "*");
            io.write(printf, "*") << "ID IDDUM IMATLA      IMATDA      IMATUA     ICOLU2    IMATRA";
            for (int iddum = idlow; iddum <= idtop; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(printf, "(2I3,5E12.4)") << id << iddum << imatla(id, is) << imatda(id, is)
                                                 << imatua(id, is) << icolu2(id) << imatra(id, is);
            }
            io.write(printf, "*");
            for (int iddum = idlow; iddum <= idtop; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(printf, "(' IS ID and resolved vector  :',2I5,2X,E12.4)")
                    << is << id << ac2(id, is, kcgrd);
            }
            io.write(printf, "*");
        }
    });

    // SOLMT1 also clears its local ICOLU2 here, which nothing reads again.
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        imatra(id, is) = 0.F;
        imatda(id, is) = 0.F;
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void solmt1(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* ac2_, float* imatra_, float* imatda_, float* imatua_,
                         float* imatla_, int isstop, const bool* anyblk_, int iddlow, int iddtop) {
    solmt1_body(m, io, idcmin_, idcmax_, ac2_, imatra_, imatda_, imatua_, imatla_, isstop, anyblk_,
                iddlow, iddtop);
}
#endif

void solmt1(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, float* ac2_,
            float* imatra_, float* imatda_, float* imatua_, float* imatla_, int isstop,
            const bool* anyblk_, int iddlow, int iddtop) {
    solmt1_body(m, io, idcmin_, idcmax_, ac2_, imatra_, imatda_, imatua_, imatla_, isstop, anyblk_,
                iddlow, iddtop);
}

}  // namespace barracuda::swan
