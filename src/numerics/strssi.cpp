// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/strssi.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void strssi(model::Sweep& m, fortran::Io& io, const float* spcsig_, const float* cas_,
                         float* imat5l_, float* imatda_, float* imat6u_, const bool* anybin_,
                         float* imatra_, const float* ac2_, const int* iscmin_, const int* iscmax_,
                         int iddlow, int iddtop, float* trac0_, float* trac1_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "STRSSI");
    }
    // Not c3: C1, C2 and C3 are the velocities at the three points.
    const auto& swcomm3 = m.swcomm3;
    const int mdc = swcomm3.mdc;
    const int msc = swcomm3.msc;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 3> cas(cas_, {mdc, msc, swcomm3.icmax});
    const fortran::ArrayView<float, 2> imat5l(imat5l_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat6u(imat6u_, {mdc, msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, swcomm3.mcgrd});
    const fortran::ArrayView<const int, 1> iscmin(iscmin_, {mdc});
    const fortran::ArrayView<const int, 1> iscmax(iscmax_, {mdc});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const int ind1 = swcomm3.kcgrd(1);

    // Points 1, 2 and 3 are consecutive frequencies; 2 is the bin.
    for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
        if (iscmin(id) == 0) {
            continue;
        }
        fortran::do_concurrent(iscmin(id), iscmax(id), [&](int is) {
            // The velocity, the action density unless the bin is updated in
            // this sweep too (BIN), and the frequency of the neighbours. There
            // is nothing below the lowest frequency, and the velocity above
            // the highest is that of the bin.
            float a1 = 0.F;
            float a3 = 0.F;
            const float c2 = cas(id, is, 1);
            float c1 = 0.F;
            float c3 = 0.F;
            bool bin1 = false;
            bool bin3 = false;
            float ds = 0.F;
            float s1 = 0.F;
            float s3 = 0.F;
            if (is == 1) {
                c3 = cas(id, is + 1, 1);
                bin3 = anybin(id, is + 1);
                if (!bin3) {
                    a3 = ac2(id, is + 1, ind1);
                }
                ds = spcsig(is + 1) - spcsig(is);
                s3 = spcsig(is + 1);
            } else if (is == msc) {
                c1 = cas(id, is - 1, 1);
                bin1 = anybin(id, is - 1);
                if (!bin1) {
                    a1 = ac2(id, is - 1, ind1);
                }
                c3 = c2;
                ds = spcsig(is) - spcsig(is - 1);
                s1 = spcsig(is - 1);
            } else {
                c1 = cas(id, is - 1, 1);
                c3 = cas(id, is + 1, 1);
                bin1 = anybin(id, is - 1);
                bin3 = anybin(id, is + 1);
                if (!bin1) {
                    a1 = ac2(id, is - 1, ind1);
                }
                if (!bin3) {
                    a3 = ac2(id, is + 1, ind1);
                }
                ds = 0.5F * (spcsig(is + 1) - spcsig(is - 1));
                s1 = spcsig(is - 1);
                s3 = spcsig(is + 1);
            }
            const float pnh = 1.F / (2.F * ds);
            const float pn1 = (1.F - swcomm3.pnums(7)) * pnh;
            const float pn2 = (1.F + swcomm3.pnums(7)) * pnh;

            // The face between 1 and 2: upwind if both velocities point the
            // same way, central otherwise.
            float pcd1 = 0.F;
            float pcd2 = 0.F;
            if (c1 > 1.E-8F && c2 > 1.E-8F) {
                pcd1 = pn2 * c1;
                pcd2 = pn1 * c2;
            } else if (c1 < -1.E-8F && c2 < -1.E-8F) {
                pcd1 = pn1 * c1;
                pcd2 = pn2 * c2;
            } else {
                pcd1 = pnh * c1;
                pcd2 = pnh * c2;
            }
            float rhs12 = 0.F;
            float tc12 = 0.F;
            float diag12 = 0.F;
            if (is == 1 && c2 < 0.F) {
                // Waves leave through the lowest frequency.
                diag12 = -pcd1 - pcd2;
            } else {
                diag12 = -pcd2;
                if (bin1) {
                    imat5l(id, is) = imat5l(id, is) - pcd1;
                } else {
                    rhs12 = pcd1 * a1;
                    tc12 = rhs12 * s1;
                }
            }

            // The face between 2 and 3.
            float pcd3 = 0.F;
            if (c2 > 1.E-8F && c3 > 1.E-8F) {
                pcd2 = pn2 * c2;
                pcd3 = pn1 * c3;
            } else if (c2 < -1.E-8F && c3 < -1.E-8F) {
                pcd2 = pn1 * c2;
                pcd3 = pn2 * c3;
            } else {
                pcd2 = pnh * c2;
                pcd3 = pnh * c3;
            }
            float rhs23 = 0.F;
            float tc23 = 0.F;
            float diag23 = 0.F;
            if (is == msc && c2 > 0.F) {
                // Waves leave through the highest frequency.
                diag23 = pcd2 + pcd3;
            } else {
                diag23 = pcd2;
                if (bin3) {
                    imat6u(id, is) = imat6u(id, is) + pcd3;
                } else {
                    rhs23 = -(pcd3 * a3);
                    tc23 = rhs23 * s3;
                }
            }

            imatda(id, is) = (imatda(id, is) + diag12) + diag23;
            imatra(id, is) = (imatra(id, is) + rhs12) + rhs23;
            // TRAC0 and TRAC1 hold the frequency shift of the action density.
            if constexpr (model::kRecordAdddis) {
                trac0(id, is, 3) = (trac0(id, is, 3) - tc12) - tc23;
                trac1(id, is, 3) = (trac1(id, is, 3) + diag12) + diag23;
            }
        });
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 35) {
        const int unit = m.ocpcomm4.printf;
        io.write(unit, "(' STRSSI: POINT IDDLOW IDDTOP  :',3I5)") << ind1 << iddlow << iddtop;
        io.write(unit, "(' STRSSI: CSS                  :',2E12.4)") << swcomm3.pnums(7);
        io.write(unit, "*");
        io.write(unit, "*") << " matrix coefficients in STRSSI";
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
}

}  // namespace barracuda::swan
