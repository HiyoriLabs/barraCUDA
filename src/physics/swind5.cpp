// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/swind5.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swind5(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                         int isstop, float ufric, const float* kwave_, float* imatra_,
                         const int* idcmin_, const int* idcmax_, const float* ac2_,
                         const bool* anywnd_, float* plwnds_, const float* spcdir_, float* genc0_,
                         float aiceloc) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mgenr = model::Swcomm3::mgenr;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, mgenr});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND5");
    }

    float cof1 = 0.04F;
    float cof2 = 0.00544F;
    float cof3 = 0.000055F;
    float cof4 = 0.00031F;
    if (c.iwcap == 7) {
        cof1 = 0.04F;
        cof2 = 0.00552F;
        cof3 = 0.000052F;
        cof4 = 0.000302F;
    }
    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    const float factor_on_sin = 1.F - aiceloc * (1.F - c.icewind);

    fortran::do_concurrent(1, isstop, [&](int is) {
        const float sigma = spcsig(is);
        const float ustac1 = (ufric * kwave(is, 1)) / sigma;
        const float ustac2 = ustac1 * ustac1;
        const float temp3 = (cof1 * ustac2 + cof2 * ustac1) + cof3;
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = ((iddum - 1 + mdc) % mdc) + 1;
            if (anywnd(id)) {
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                float swineb = temp3 * cosdif - cof4;
                // swancom3.f:2902: maxss, 0. the source.
                swineb = fortran::maxss(swineb * sigma, 0.F);
                if (aiceloc > 0.F) {
                    swineb = swineb * factor_on_sin;
                }
                imatra(id, is) = imatra(id, is) + swineb * ac2(id, is, k1);
                if (testfl) {
                    plwnds(id, is, m.swcomm4.iptst) =
                        plwnds(id, is, m.swcomm4.iptst) + swineb * ac2(id, is, k1);
                }
                if constexpr (model::kRecordAdddis) {
                    genc0(id, is, 1) = genc0(id, is, 1) + swineb * ac2(id, is, k1);
                }
            }
        }
    });

    if (m.ocpcomm4.itest >= 60 && testfl) {
        io.write(m.ocpcomm4.printf, "(' SWIND5: POINT THETAW UFRIC  :',I5,2E12.4)")
            << c.kcgrd(1) << (thetaw * 180.F) / c.pi << ufric;
        io.write(m.ocpcomm4.printf, "(' SWIND5: COF1 COF2 COF3 COF4 :',4E12.4)")
            << cof1 << cof2 << cof3 << cof4;
        io.write(m.ocpcomm4.printf, "*");
    }
}

}  // namespace barracuda::swan
