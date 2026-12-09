// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/chgbas.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void chgbas(model::Modules& m, fortran::Io& io, const float* x1_, const float* x2_, float period,
            const float* y1_, float* y2_, int n1, int n2, int itest, int prtest) {
    static int ient = 0;
    strace(m, io, ient, "CHGBAS");
    const fortran::ArrayView<const float, 1> x1(x1_, {n1});
    const fortran::ArrayView<const float, 1> y1(y1_, {n1});
    const fortran::ArrayView<const float, 1> x2(x2_, {n2});
    const fortran::ArrayView<float, 1> y2(y2_, {n2});

    for (int i2 = 1; i2 <= n2; ++i2) {
        y2(i2) = 0.F;
    }
    for (int i2 = 2; i2 <= n2; ++i2) {
        if (x2(i2) <= x2(i2 - 1)) {
            msgerr(m, io, 2, "subr. CHGBAS: values of X2 not increasing");
        }
    }

    const float x2lo = (1.5F * x2(1)) - (0.5F * x2(2));
    const float x2hi = (1.5F * x2(n2)) - (0.5F * x2(n2 - 1));
    bool twice = false;

    for (int i1 = 1; i1 <= n1; ++i1) {
        if (std::abs(y1(i1)) < 1.E-20F) {
            continue;
        }
        float x1a = 0.F;
        if (i1 == 1) {
            x1a = (1.5F * x1(1)) - (0.5F * x1(2));
        } else {
            x1a = 0.5F * (x1(i1) + x1(i1 - 1));
        }
        float x1b = 0.F;
        if (i1 == n1) {
            x1b = (1.5F * x1(n1)) - (0.5F * x1(n1 - 1));
        } else {
            x1b = 0.5F * (x1(i1) + x1(i1 + 1));
        }
        if (x1a > x1b) {
            const float rr = x1a;
            x1a = x1b;
            x1b = rr;
        }

        if (period <= 0.F) {
            if (x1a > x2hi) {
                continue;
            }
            if (x1b < x2lo) {
                continue;
            }
        } else {
            twice = false;
            int iadd = 0;
            while (x1b > x2hi) {
                x1a = x1a - period;
                x1b = x1b - period;
                iadd = iadd + 1;
                if (iadd > 99) {
                    msgerr(m, io, 2, "endless loop in CHGBAS");
                }
            }
            while (x1a < x2lo) {
                x1a = x1a + period;
                x1b = x1b + period;
                iadd = iadd + 1;
                if (iadd > 99) {
                    msgerr(m, io, 2, "endless loop in CHGBAS");
                }
            }
            if (x1a > x2hi) {
                continue;
            }
            if (x1b < x2lo) {
                continue;
            }
            if (x1a < x2lo && (x1a + period) < x2hi) {
                twice = true;
            }
            if (x1b > x2hi && (x1b - period) > x2lo) {
                twice = true;
            }
        }

        // Label 100: a cell straddling the periodic boundary contributes a
        // second time, shifted by one period.
        while (true) {
            for (int i2 = 1; i2 <= n2; ++i2) {
                float x2a = 0.F;
                if (i2 == 1) {
                    x2a = x2lo;
                } else {
                    x2a = 0.5F * (x2(i2) + x2(i2 - 1));
                }
                float x2b = 0.F;
                if (i2 == n2) {
                    x2b = x2hi;
                } else {
                    x2b = 0.5F * (x2(i2) + x2(i2 + 1));
                }
                float rlow = 0.F;
                if (x1a < x2b) {
                    // swanser.f:5338: maxss, X1A the source.
                    rlow = fortran::maxss(x2a, x1a);
                } else {
                    continue;
                }
                float rupp = 0.F;
                if (x1b > x2a) {
                    // swanser.f:5344: minss, X1B the source.
                    rupp = fortran::minss(x2b, x1b);
                } else {
                    continue;
                }
                if (rupp < rlow) {
                    msgerr(m, io, 3, "interpolation error");
                    io.write(prtest, "(' I, XA, XB ', 2(I3, 2(1X,E12.4)))")
                        << i1 << x1a << x1b << i2 << x2a << x2b;
                } else {
                    y2(i2) = y2(i2) + (y1(i1) * (rupp - rlow));
                }
            }
            if (!twice) {
                break;
            }
            if (x1a < x2lo) {
                x1a = x1a + period;
                x1b = x1b + period;
            }
            if (x1b > x2hi) {
                x1a = x1a - period;
                x1b = x1b - period;
            }
            twice = false;
        }
    }

    for (int i2 = 1; i2 <= n2; ++i2) {
        float cellen = 0.F;
        if (i2 == 1) {
            cellen = x2(2) - x2(1);
        } else if (i2 == n2) {
            cellen = x2(n2) - x2(n2 - 1);
        } else {
            cellen = 0.5F * (x2(i2 + 1) - x2(i2 - 1));
        }
        y2(i2) = y2(i2) / cellen;
    }

    if (itest >= 160) {
        io.write(prtest, "(' test CHGBAS ', 2I5)") << n1 << n2;
        {
            auto w = io.write(prtest, "(10 (1X,E10.3))");
            for (int ii = 1; ii <= n1; ++ii) {
                w << x1(ii);
            }
        }
        {
            auto w = io.write(prtest, "(10 (1X,E10.3))");
            for (int ii = 1; ii <= n1; ++ii) {
                w << y1(ii);
            }
        }
        {
            auto w = io.write(prtest, "(10 (1X,E10.3))");
            for (int ii = 1; ii <= n2; ++ii) {
                w << x2(ii);
            }
        }
        {
            auto w = io.write(prtest, "(10 (1X,E10.3))");
            for (int ii = 1; ii <= n2; ++ii) {
                w << y2(ii);
            }
        }
    }
}

}  // namespace barracuda::swan
