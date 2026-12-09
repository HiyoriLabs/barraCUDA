// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/sproxy.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sproxy(model::Sweep& m, fortran::Io& io, float* cax_, float* cay_,
                         const float* cgo_, const float* ecos_, const float* esin_,
                         const float* ux2_, const float* uy2_, int swpdir) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SPROXY");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const fortran::ArrayView<float, 3> cax(cax_, {mdc, msc, icmax});
    const fortran::ArrayView<float, 3> cay(cay_, {mdc, msc, icmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {c3.mcgrd});
    const auto& kcgrd = c3.kcgrd;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    if (testfl && itest >= 5) {
        io.write(m.ocpcomm4.prtest, "(' Start SPROXY ', 4I5)") << swpdir << kcgrd(1);
    }
    for (int ic = 1; ic <= icmax; ++ic) {
#ifdef BARRACUDA_DEVICE_FAST
        // A device makes only the centre's velocities here, and the others
        // where they're read (StencilVelocities).
        if (ic > 1) {
            break;
        }
#endif
        if (kcgrd(ic) <= 1) {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                cax(id, is, ic) = 0.F;
                cay(id, is, ic) = 0.F;
            });
        } else {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                cax(id, is, ic) = cgo(is, ic) * ecos(id);
                cay(id, is, ic) = cgo(is, ic) * esin(id);
            });
            if (c3.idiffr == 1 && c3.pdiffr(3) != 0.F) {
                auto& difparam = m.m_diffr.difparam;
                fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                    cax(id, is, ic) = cax(id, is, ic) * difparam(kcgrd(ic));
                    cay(id, is, ic) = cay(id, is, ic) * difparam(kcgrd(ic));
                });
            }
            if (c3.icur == 1) {
                fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
                    cax(id, is, ic) = cax(id, is, ic) + ux2(kcgrd(ic));
                    cay(id, is, ic) = cay(id, is, ic) + uy2(kcgrd(ic));
                });
            }
        }
        if (ic == 1 && testfl && itest >= 120) {
            for (int ip = 1; ip <= icmax; ++ip) {
                io.write(m.ocpcomm4.printf,
                         "(' SPROXY: IC INDEX UX2 UY2       :', 2I5,"
                         "           '  UX,UY:', 2(1X,E12.4))")
                    << ip << kcgrd(ip) << ux2(kcgrd(ip)) << uy2(kcgrd(ip));
            }
            if (itest >= 220) {
                for (int is = 1; is <= msc; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        auto write =
                            io.write(m.ocpcomm4.printf, "(' IS ID <CAX CAY>:',2I4,10(1X,2E11.4))");
                        write << is << id;
                        for (int ip = 1; ip <= icmax; ++ip) {
                            write << cax(id, is, ip) << cay(id, is, ip);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
