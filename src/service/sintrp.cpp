// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/sintrp.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// One of SINTRP's four shifted contributions (loops 611 to 641): adds
// rddx*rdsa*flx(idx, is+idsa) and rddx*rdsb*flx(idx, is+idsb) to fl(id, is),
// where idx = id+iddx wraps round a full circle and drops out of a sector.
void add_shifted(const model::Swcomm3& c3, const fortran::ArrayView<float, 2>& fl,
                 const fortran::ArrayView<const float, 2>& flx, int iddx, float rddx, int idsa,
                 float rdsa, int idsb, float rdsb) {
    for (int id = 1; id <= c3.mdc; ++id) {
        bool doadd = true;
        int idx = id + iddx;
        if (c3.fulcir) {
            if (idx < 1) {
                idx = idx + c3.mdc;
            }
            if (idx > c3.mdc) {
                idx = idx - c3.mdc;
            }
        } else {
            if (idx < 1) {
                doadd = false;
            }
            if (idx > c3.mdc) {
                doadd = false;
            }
        }
        if (doadd) {
            const int isa_last = std::min(c3.msc, c3.msc - idsa);
            for (int is = std::max(1, 1 - idsa); is <= isa_last; ++is) {
                fl(id, is) = fl(id, is) + ((rddx * rdsa) * flx(idx, is + idsa));
            }
            const int isb_last = std::min(c3.msc, c3.msc - idsb);
            for (int is = std::max(1, 1 - idsb); is <= isb_last; ++is) {
                fl(id, is) = fl(id, is) + ((rddx * rdsb) * flx(idx, is + idsb));
            }
        }
    }
}

}  // namespace

void sintrp(model::Modules& m, fortran::Io& io, float w1, float w2, const float* fl1_,
            const float* fl2_, float* fl_, const float* spcdir_, const float* spcsig_) {
    static int ient = 0;
    strace(m, io, ient, "SINTRP");
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    const fortran::ArrayView<const float, 2> fl1(fl1_, {mdc, msc});
    const fortran::ArrayView<const float, 2> fl2(fl2_, {mdc, msc});
    const fortran::ArrayView<float, 2> fl(fl_, {mdc, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    if (w1 > 0.99F) {
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= msc; ++is) {
                fl(id, is) = fl1(id, is);
            }
        }
    } else if (w1 < 0.01F) {
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= msc; ++is) {
                fl(id, is) = fl2(id, is);
            }
        }
    } else {
        float atot1 = 0.F;
        float atot2 = 0.F;
        float axtot1 = 0.F;
        float axtot2 = 0.F;
        float aytot1 = 0.F;
        float aytot2 = 0.F;
        float astot1 = 0.F;
        float astot2 = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= msc; ++is) {
                atot1 = atot1 + fl1(id, is);
                axtot1 = axtot1 + (fl1(id, is) * spcdir(id, 2));
                aytot1 = aytot1 + (fl1(id, is) * spcdir(id, 3));
                astot1 = astot1 + (fl1(id, is) * spcsig(is));
                atot2 = atot2 + fl2(id, is);
                axtot2 = axtot2 + (fl2(id, is) * spcdir(id, 2));
                aytot2 = aytot2 + (fl2(id, is) * spcdir(id, 3));
                astot2 = astot2 + (fl2(id, is) * spcsig(is));
            }
        }
        if (atot1 < 1.E-9F) {
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    fl(id, is) = w2 * fl2(id, is);
                }
            }
        } else if (atot2 < 1.E-9F) {
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    fl(id, is) = w1 * fl1(id, is);
                }
            }
        } else {
            const float axtot = (w1 * axtot1) + (w2 * axtot2);
            const float aytot = (w1 * aytot1) + (w2 * aytot2);
            if (itest >= 80) {
                io.write(prtest, "(' SINTRP factors ', 8E11.4, /, 15X, 4F7.3)")
                    << atot1 << atot2 << axtot << axtot1 << axtot2 << aytot << aytot1 << aytot2;
            }
            const float deld1 = static_cast<float>(math::atan2(
                                    static_cast<double>((axtot * aytot1) - (aytot * axtot1)),
                                    static_cast<double>((axtot * axtot1) + (aytot * aytot1)))) /
                                c3.ddir;
            const float deld2 = static_cast<float>(math::atan2(
                                    static_cast<double>((axtot * aytot2) - (aytot * axtot2)),
                                    static_cast<double>((axtot * axtot2) + (aytot * aytot2)))) /
                                c3.ddir;
            int idd1a = fortran::nint(deld1);
            float rdd1b = deld1 - static_cast<float>(idd1a);
            if (rdd1b < 0.F) {
                idd1a = idd1a - 1;
                rdd1b = rdd1b + 1.F;
            }
            const int idd1b = idd1a + 1;
            rdd1b = w1 * rdd1b;
            const float rdd1a = w1 - rdd1b;
            int idd2a = fortran::nint(deld2);
            float rdd2b = deld2 - static_cast<float>(idd2a);
            if (rdd2b < 0.F) {
                idd2a = idd2a - 1;
                rdd2b = rdd2b + 1.F;
            }
            const int idd2b = idd2a + 1;
            rdd2b = w2 * rdd2b;
            const float rdd2a = w2 - rdd2b;

            const float asig1 = astot1 / atot1;
            const float asig2 = astot2 / atot2;
            const float atot = (w1 * atot1) + (w2 * atot2);
            const float astot = (w1 * astot1) + (w2 * astot2);
            const float asig = astot / atot;
            const float delsg1 = math::log(asig1 / asig) / c3.frintf;
            int ids1a = fortran::nint(delsg1);
            float rds1b = delsg1 - static_cast<float>(ids1a);
            if (rds1b < 0.F) {
                ids1a = ids1a - 1;
                rds1b = rds1b + 1.F;
            }
            const int ids1b = ids1a + 1;
            const float rds1a = 1.F - rds1b;
            const float delsg2 = math::log(asig2 / asig) / c3.frintf;
            int ids2a = fortran::nint(delsg2);
            float rds2b = delsg2 - static_cast<float>(ids2a);
            if (rds2b < 0.F) {
                ids2a = ids2a - 1;
                rds2b = rds2b + 1.F;
            }
            const int ids2b = ids2a + 1;
            const float rds2a = 1.F - rds2b;
            if (itest >= 80) {
                io.write(prtest, "(' SINTRP factors ', 9E11.4, /, 15X, 4F7.3)")
                    << atot << atot1 << atot2 << axtot << axtot1 << axtot2 << aytot << aytot1
                    << aytot2 << deld1 << deld2 << delsg1 << delsg2;
                io.write(prtest, "(' SINTRP ', 8(I2, F7.3))")
                    << ids1a << rds1a << ids1b << rds1b << ids2a << rds2a << ids2b << rds2b << idd1a
                    << rdd1a << idd1b << rdd1b << idd2a << rdd2a << idd2b << rdd2b;
            }

            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    fl(id, is) = 0.F;
                }
            }
            add_shifted(c3, fl, fl1, idd1a, rdd1a, ids1a, rds1a, ids1b, rds1b);
            add_shifted(c3, fl, fl1, idd1b, rdd1b, ids1a, rds1a, ids1b, rds1b);
            add_shifted(c3, fl, fl2, idd2a, rdd2a, ids2a, rds2a, ids2b, rds2b);
            add_shifted(c3, fl, fl2, idd2b, rdd2b, ids2a, rds2a, ids2b, rds2b);
        }
    }

    if (itest >= 80) {
        float a1 = 0.F;
        float a2 = 0.F;
        float aa = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= msc; ++is) {
                // swanser.f:4632 to 4634: maxss, the array element the source.
                a1 = fortran::maxss(a1, fl1(id, is));
                a2 = fortran::maxss(a2, fl2(id, is));
                aa = fortran::maxss(aa, fl(id, is));
            }
        }
        io.write(prtest, "*") << " SINTRP, maxima " << a1 << a2 << aa;
    }
}

}  // namespace barracuda::swan
