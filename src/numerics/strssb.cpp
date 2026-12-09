// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/strssb.hpp"

#include <algorithm>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// STRSSB for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void strssb_body(M& m, fortran::Io& io, int iddlow, int iddtop, const int* idcmin_,
                              const int* idcmax_, int isstop, const float* cax_, const float* cay_,
                              const float* cas_, const float* ac2_, const float* spcsig_,
                              float* imatra_, bool* anyblk_, const float* rdx_, const float* rdy_,
                              float* trac0_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "STRSSB");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> cas(cas_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<bool, 2> anyblk(anyblk_, {mdc, msc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const int ind1 = c3.kcgrd(1);

    const float pn1 = 0.5F * (1.F + c3.pnums(7));
    const float pn2 = 0.5F * (1.F - c3.pnums(7));
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { anyblk(id, is) = false; });
    const float cflmax = c3.pnums(19);
    // The frequencies at once: each writes its own bins, from the point's
    // velocities and AC2, which none of them changes.
    fortran::do_concurrent(1, isstop, [&](int is) {
        float ds = 0.F;
        if (is == 1) {
            ds = spcsig(is + 1) - spcsig(is);
        } else if (is == msc) {
            ds = spcsig(is) - spcsig(is - 1);
        } else {
            ds = 0.5F * (spcsig(is + 1) - spcsig(is - 1));
        }
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const float caxcen = std::abs(cax(id, is, 1));
            const float caycen = std::abs(cay(id, is, 1));
            const float cascen = std::abs(cas(id, is, 1));
            const float tx = (rdx(1) * caxcen) + (rdx(2) * caxcen);
            const float ty = (rdy(1) * caycen) + (rdy(2) * caycen);
            const float ts = cascen / ds;
            // swancom5.f:3664: maxss, 1.E-20 the source.
            const float cflcen = ts / fortran::maxss(tx + ty, 1.E-20F);
            float frght = 0.F;
            float fleft = 0.F;
            if (cflcen > cflmax) {
                anyblk(id, is) = true;
            } else {
                // The flux through the faces of the bin, with the velocity
                // interpolated to the face.
                if (is == 1) {
                    const float casr = 0.5F * (cas(id, is, 1) + cas(id, is + 1, 1));
                    if (casr < 0.F) {
                        frght = casr * ac2(id, is + 1, ind1);
                    } else {
                        frght = casr * ac2(id, is, ind1);
                    }
                    fleft = 0.F;
                } else if (is == msc) {
                    const float casl = cas(id, is - 1, 1);
                    const float casr = cas(id, is, 1);
                    if (casl < 0.F) {
                        fleft = casl * ac2(id, is, ind1);
                    } else {
                        fleft = casl * ac2(id, is - 1, ind1);
                    }
                    if (casr < 0.F) {
                        frght = 0.F;
                    } else {
                        frght = casr * ac2(id, is, ind1);
                    }
                } else {
                    const float casl = 0.5F * (cas(id, is, 1) + cas(id, is - 1, 1));
                    const float casr = 0.5F * (cas(id, is, 1) + cas(id, is + 1, 1));
                    if (casl < 0.F) {
                        fleft = casl * ((pn1 * ac2(id, is, ind1)) + (pn2 * ac2(id, is - 1, ind1)));
                    } else {
                        fleft = casl * ((pn1 * ac2(id, is - 1, ind1)) + (pn2 * ac2(id, is, ind1)));
                    }
                    if (casr < 0.F) {
                        frght = casr * ((pn1 * ac2(id, is + 1, ind1)) + (pn2 * ac2(id, is, ind1)));
                    } else {
                        frght = casr * ((pn1 * ac2(id, is, ind1)) + (pn2 * ac2(id, is + 1, ind1)));
                    }
                }
                const float fsa = (frght - fleft) / ds;
                imatra(id, is) = imatra(id, is) - fsa;
                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 3) = trac0(id, is, 3) + fsa;
                }
            }
            if (m.ocpcomm4.itest >= 50 && m.swcomm4.testfl) {
                io.write(m.ocpcomm4.printf, "(' STRSSB: FR FL CFLC ANYBLK:',2I3,3E12.4,L3)")
                    << is << id << frght << fleft << cflcen << anyblk(id, is);
            }
        }
    });

    if (m.ocpcomm4.itest >= 50 && m.swcomm4.testfl) {
        const int unit = m.ocpcomm4.printf;
        io.write(unit, "(' BLOCKB : MDC MSC MCGRD    : ',3I5)") << mdc << msc << c3.mcgrd;
        io.write(unit, "(' BLOCKB : POINT ISSTOP CFLMAX: ',2I5,F8.4)") << ind1 << isstop << cflmax;
        io.write(unit, "(' Active bins within a sweep  -> ID: ',I3,' to ',I3)") << iddlow << iddtop;
        io.write(unit, "*");
        io.write(unit, "*") << " Propagation of bin if blocking can occur";
        io.write(unit, "*") << "   1) No blocking of bin -> ANYBLK = .F.";
        io.write(unit, "*") << "   2) Blocking of bin    -> ANYBLK = .T.";
        io.write(unit, "*");
        for (int iddum = iddtop + 1; iddum >= iddlow - 1; --iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            auto write = io.write(unit, "(I4,25L3)");
            write << id;
            for (int is = 1; is <= std::min(isstop, 25); ++is) {
                write << anyblk(id, is);
            }
        }
        {
            auto write = io.write(unit, "(6X,'1',9X,5(I3,12X))");
            for (int is = 1 + 4; is <= std::min(isstop, 25); is += 5) {
                write << is;
            }
        }
        io.write(unit, "*");
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void strssb(model::Sweep& m, fortran::Io& io, int iddlow, int iddtop,
                         const int* idcmin_, const int* idcmax_, int isstop, const float* cax_,
                         const float* cay_, const float* cas_, const float* ac2_,
                         const float* spcsig_, float* imatra_, bool* anyblk_, const float* rdx_,
                         const float* rdy_, float* trac0_) {
    strssb_body(m, io, iddlow, iddtop, idcmin_, idcmax_, isstop, cax_, cay_, cas_, ac2_, spcsig_,
                imatra_, anyblk_, rdx_, rdy_, trac0_);
}
#endif

void strssb(model::Modules& m, fortran::Io& io, int iddlow, int iddtop, const int* idcmin_,
            const int* idcmax_, int isstop, const float* cax_, const float* cay_, const float* cas_,
            const float* ac2_, const float* spcsig_, float* imatra_, bool* anyblk_,
            const float* rdx_, const float* rdy_, float* trac0_) {
    strssb_body(m, io, iddlow, iddtop, idcmin_, idcmax_, isstop, cax_, cay_, cas_, ac2_, spcsig_,
                imatra_, anyblk_, rdx_, rdy_, trac0_);
}

}  // namespace barracuda::swan
