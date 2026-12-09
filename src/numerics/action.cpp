// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "numerics/action.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "numerics/sandl.hpp"
#include "numerics/sordup.hpp"
#include "numerics/strsd.hpp"
#include "numerics/strssb.hpp"
#include "numerics/strssi.hpp"
#include "numerics/strsxy.hpp"
#include "numerics/swflxd.hpp"

namespace barracuda::swan {

BARRACUDA_HD void action(
    model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, const float* spcsig_,
    const float* ac2_, const float* cax_, const float* cay_, const float* cas_, const float* cad_,
    float* imatla_, float* imatda_, float* imatua_, float* imatra_, float* imat5l_, float* imat6u_,
    const int* iscmin_, const int* iscmax_, int iddlow, int iddtop, int isstop, bool* anyblk_,
    const bool* anybin_, float* leakc1_, const float* ac1_, bool dyndep, const float* rdx_,
    const float* rdy_, [[maybe_unused]] int swpdir, [[maybe_unused]] int ix,
    [[maybe_unused]] int iy, [[maybe_unused]] int ksx, [[maybe_unused]] int ksy,
    [[maybe_unused]] const float* xcgrid_, [[maybe_unused]] const float* ycgrid_,
    [[maybe_unused]] int iter, [[maybe_unused]] const int* kgrpnt_, const float* obredf_,
    const float* cax1_, const float* cay1_, const float* spcdir_, const float* cgo_, float* trac0_,
    float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax_at,
                                      const StencilVelocities& cay_at, const float* cgo1,
                                      const float* ux1, const float* uy1)) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "ACTION");
    }
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cas(cas_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cad(cad_, {mdc, msc, micmax});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat5l(imat5l_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat6u(imat6u_, {mdc, msc});
    const fortran::ArrayView<const int, 1> iscmin(iscmin_, {mdc});
    const fortran::ArrayView<const int, 1> iscmax(iscmax_, {mdc});
    const fortran::ArrayView<float, 2> leakc1(leakc1_, {mdc, msc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        imatla(id, is) = 0.F;
        imatua(id, is) = 0.F;
        imat5l(id, is) = 0.F;
        imat6u(id, is) = 0.F;
    });
    if constexpr (model::kRecordAdddis) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int idc, int isc) { leakc1(idc, isc) = 0.F; });
        for (int ip = 1; ip <= mtrnp; ++ip) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { trac0(id, is, ip) = 0.F; });
        }
        for (int ip = 1; ip <= mtrnp; ++ip) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { trac1(id, is, ip) = 0.F; });
        }
    }

    // Propagation in geographical space.
    if (c4.propsl == 3) {
        sandl(m, io, isstop, idcmin_, idcmax_, cgo_, cax_, cay_, ac2_, ac1_, imatra_, imatda_, rdx_,
              rdy_, cax1_, cay1_, spcdir_, trac0_,
              trac1_ BARRACUDA_ON_DEVICE(, cax_at, cay_at, cgo1, ux1, uy1));
    } else if (c4.propsl == 2) {
        sordup(m, io, isstop, idcmin_, idcmax_, cax_, cay_, ac2_, imatra_, imatda_, rdx_, rdy_,
               trac0_, trac1_ BARRACUDA_ON_DEVICE(, cax_at, cay_at));
    } else {
        strsxy(m, io, isstop, idcmin_, idcmax_, cax_, cay_, ac2_, ac1_, imatra_, imatda_, rdx_,
               rdy_, obredf_, trac0_, trac1_ BARRACUDA_ON_DEVICE(, cax_at, cay_at));
    }

    const bool testfl = c4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int unit = m.ocpcomm4.printf;
    if (testfl && itest >= 120) {
        io.write(unit, "(' ACTION POINT  :',I5)") << c3.kcgrd(1);
        io.write(unit, "*");
        io.write(unit, "*") << " matrix coefficients in action after strs(x-y)";
        io.write(unit, "*");
        io.write(unit, "*") << "   IS   ID    IMAT5L       IMATDA       IMAT6U    IMATRA    CAS";
        for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (iscmin(id) > 0) {
                for (int is = iscmin(id); is <= iscmax(id); ++is) {
                    io.write(unit, "(1X,2I4,4X,4E12.4,E10.2)")
                        << is << id << imat5l(id, is) << imatda(id, is) << imat6u(id, is)
                        << imatra(id, is) << cas(id, is, 1);
                }
            }
        }
    }

    // Propagation in frequency space, where the depth or the current makes
    // the frequency shift.
    if ((dyndep || c3.icur == 1) && c3.itfre != 0) {
        if (static_cast<int>(c3.pnums(8)) == 1) {
            strssi(m, io, spcsig_, cas_, imat5l_, imatda_, imat6u_, anybin_, imatra_, ac2_, iscmin_,
                   iscmax_, iddlow, iddtop, trac0_, trac1_);
        } else if (static_cast<int>(c3.pnums(8)) == 2) {
            BARRACUDA_HOST_VIA_MODULES(
                m, strssb(full, io, iddlow, iddtop, idcmin_, idcmax_, isstop, cax_, cay_, cas_,
                          ac2_, spcsig_, imatra_, anyblk_, rdx_, rdy_, trac0_));
        }
    }

    // Propagation in direction space (refraction).
    if (c3.irefr != 0) {
        if (c4.propfl == 0) {
            strsd(m, io, c3.ddir, idcmin_, idcmax_, cad_, imatla_, imatda_, imatua_, imatra_, ac2_,
                  isstop, anybin_, leakc1_, trac0_, trac1_);
        } else if (c4.propfl == 1) {
            BARRACUDA_HOST_VIA_MODULES(
                m, swflxd(full, io, cad_, imatla_, imatda_, imatua_, imatra_, ac2_, c3.ddir,
                          anybin_, leakc1_, idcmin_, idcmax_, isstop));
        }
    }

    if (testfl && itest >= 70) {
        io.write(unit, "*") << " *** Values at end of subroutine action ***";
        io.write(unit, "(' ACTION: POINT MCGRD MSC MDC   : ',4I5)")
            << c3.kcgrd(1) << c3.mcgrd << msc << mdc;
        io.write(unit, "(' ACTION: IDLW IDTP ISTOP ICMAX   : ',4I4)")
            << iddlow << iddtop << isstop << c3.icmax;
        io.write(unit, "(' ACTION: KCGRD(1), KCGRD(2), KCGRD(3)     : ',3I4)")
            << c3.kcgrd(1) << c3.kcgrd(2) << c3.kcgrd(3);
        io.write(unit, "(' ACTION:RDX(1) RDX(2) RDY(1) RDY(2) : ',4E12.4)")
            << rdx(1) << rdx(2) << rdy(1) << rdy(2);
        if (itest >= 210) {
            for (int is = 1; is <= msc; ++is) {
                io.write(unit, "(' ACTION: SPCSIG IDCMIN IDCMAX     : ',F8.4,2I6)")
                    << spcsig(is) << idcmin(is) << idcmax(is);
            }
            for (int is = 1; is <= msc; ++is) {
                io.write(unit, "*") << "IS " << is;
                for (int id = 1; id <= mdc; ++id) {
                    io.write(unit, "(' ACTION: ID CAX CAY CAS CAD AC2:',I3,5E12.4)")
                        << id << cax(id, is, 1) << cay(id, is, 1) << cas(id, is, 1)
                        << cad(id, is, 1) << ac2(id, is, c3.kcgrd(1));
                }
            }
        }
        io.write(unit, "*") << " *** end of subr ACTION *** ";
    }
}

}  // namespace barracuda::swan
