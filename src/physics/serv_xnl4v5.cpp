// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from serv_xnl4v5.f90.

#include "physics/serv_xnl4v5.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;

// MINVAL and MAXVAL of a REAL array as gfortran 13 expands them inline: the
// scan starts at the first element not above +Inf (not below -Inf), so
// leading NaNs are skipped and later ones never win; an array of NaNs gives
// NaN, an empty one +HUGE (-HUGE).
float minval(ArrayView<const float, 1> a) {
    float limit = std::numeric_limits<float>::infinity();
    bool fast = false;
    for (fortran::Index i = 1; i <= a.ubound(); ++i) {
        if (fast) {
            if (a(i) < limit) {
                limit = a(i);
            }
        } else if (a(i) <= limit) {
            limit = a(i);
            fast = true;
        }
    }
    if (!fast) {
        limit = a.size() == 0 ? std::numeric_limits<float>::max()
                              : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

float maxval(ArrayView<const float, 1> a) {
    float limit = -std::numeric_limits<float>::infinity();
    bool fast = false;
    for (fortran::Index i = 1; i <= a.ubound(); ++i) {
        if (fast) {
            if (a(i) > limit) {
                limit = a(i);
            }
        } else if (a(i) >= limit) {
            limit = a(i);
            fast = true;
        }
    }
    if (!fast) {
        limit = a.size() == 0 ? -std::numeric_limits<float>::max()
                              : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

}  // namespace

void y_gauleg(float x1, float x2, float* x_, float* w_, int n) {
    const ArrayView<float, 1> x(x_, {n});
    const ArrayView<float, 1> w(w_, {n});
    constexpr double eps = 3.e-14;

    const int m = (n + 1) / 2;
    const double xm = 0.5 * static_cast<double>(x2 + x1);
    // NOLINTNEXTLINE(misc-confusable-identifiers): SWAN's XL and X1
    const double xl = 0.5 * static_cast<double>(x2 - x1);
    for (int i = 1; i <= m; ++i) {
        double z = math::cos((3.141592654 * (static_cast<double>(i) - .25)) /
                             (static_cast<double>(n) + .5));
        double z1 = 0.;
        double pp = 0.;
        do {
            double p1 = 1.;
            double p2 = 0.;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = (((((2. * static_cast<double>(j)) - 1.) * z) * p2) -
                      ((static_cast<double>(j) - 1.) * p3)) /
                     static_cast<double>(j);
            }
            pp = (static_cast<double>(n) * ((z * p1) - p2)) / ((z * z) - 1.);
            z1 = z;

            z = z1 - (p1 / pp);
        } while (std::abs(z - z1) > eps);
        x(i) = static_cast<float>(xm - (xl * z));
        x(n + 1 - i) = static_cast<float>(xm + (xl * z));
        w(i) = static_cast<float>((2. * xl) / (((1. - (z * z)) * pp) * pp));
        w(n + 1 - i) = w(i);
    }
}

BARRACUDA_HD void z_cmpcg(float sigma, float depth, float grav, float& cg) {
    const float k = z_wnumb(sigma, depth, grav);

    if (depth <= 0.F || sigma <= 0.F) {
        cg = -10.F;
    } else {
        if (depth * k > 30.F) {
            cg = grav / (2.F * sigma);
        } else {
            cg = (sigma / k) * (0.5F + ((depth * k) / math::sinh((2.F * depth) * k)));
        }
    }
}

void z_intp1(fortran::Io& io, const float* x1_, const float* y1_, const float* x2_, float* y2_,
             int n1, int n2, int& ierr) {
    const ArrayView<const float, 1> x1(x1_, {n1});
    const ArrayView<const float, 1> y1(y1_, {n1});
    const ArrayView<const float, 1> x2(x2_, {n2});
    const ArrayView<float, 1> y2(y2_, {n2});
    constexpr float eps = 1.e-20F;

    ierr = 0;

    // A single input point gives a constant.
    if (n1 == 1) {
        for (int i2 = 1; i2 <= n2; ++i2) {
            y2(i2) = y1(1);
        }
        return;
    }

    const float xmin1 = minval(x1);
    const float xmax1 = maxval(x1);
    const float xmin2 = minval(x2);
    const float xmax2 = maxval(x2);

    if (std::abs(xmin1 - xmax1) < eps || std::abs(x1(1) - x1(n1)) < eps) {
        ierr = 2;
        return;
    }

    if ((std::abs(xmin2 - xmax2) < eps || std::abs(x2(1) - x2(n2)) < eps) && n2 > 1) {
        ierr = 3;
        return;
    }

    // The data must be monotonic.
    if (x1(1) < x1(n1)) {
        for (int i1 = 1; i1 <= n1 - 1; ++i1) {
            if (x1(i1) > x1(i1 + 1)) {
                ierr = 1;
                io.write(6, "*") << "z_intp1: i1 x1(i1) x1(i1+1):" << i1 << x1(i1) << x1(i1 + 1);
                return;
            }
        }

        for (int i2 = 1; i2 <= n2 - 1; ++i2) {
            if (x2(i2) > x2(i2 + 1)) {
                ierr = ierr + 10;
                io.write(6, "*") << "z_intp1: i2 x2(i2) x2(i2+1):" << i2 << x2(i2) << x2(i2 + 1);
                return;
            }
        }
    } else {
        for (int i1 = 1; i1 <= n1 - 1; ++i1) {
            if (x1(i1) < x1(i1 + 1)) {
                ierr = 2;
                io.write(6, "*") << "z_intp1: i1 x1(i1) x1(i1+1):" << i1 << x1(i1) << x1(i1 + 1);
                return;
            }
        }

        for (int i2 = 1; i2 <= n2 - 1; ++i2) {
            if (x2(i2) < x2(i2 + 1)) {
                ierr = ierr + 20;
                io.write(6, "*") << "z_intp1: i2 x2(i2) x2(i2+1):" << i2 << x2(i2) << x2(i2 + 1);
                return;
            }
        }
    }

    if (ierr == 0) {
        int i1 = 1;
        float s1 = x1(i1);

        for (int i2 = 1; i2 <= n2; ++i2) {
            const float s2 = x2(i2);
            while (s1 <= s2 && i1 < n1) {
                i1 = i1 + 1;
                s1 = x1(i1);
            }

            // Below x1's range, the first value.
            if (i1 == 1) {
                y2(i2) = y1(i1);
            } else {
                const float ds = s2 - x1(i1 - 1);
                const float fac = ds / (x1(i1) - x1(i1 - 1));
                y2(i2) = y1(i1 - 1) + (fac * (y1(i1) - y1(i1 - 1)));
            }

            // Beyond x1's range, the last value.
            if (i2 == n2 && s2 > s1) {
                y2(n2) = y1(n1);
            }
        }
    }
}

void z_polyarea(const float* xpol_, const float* ypol_, int npol, float& area) {
    const ArrayView<const float, 1> xpol(xpol_, {npol});
    const ArrayView<const float, 1> ypol(ypol_, {npol});
    // SWAN also sets CRF, XZ and YZ, and sums SUMX and SUMY, the centre of
    // gravity, in locals that nothing reads.
    if (npol <= 1) {
        area = 0.F;
        return;
    }

    const float xmin = minval(xpol);
    const float xmax = maxval(xpol);
    const float ymin = minval(ypol);
    const float ymax = maxval(ypol);

    // The middle of the range of the coordinates.
    const float xmean = 0.5F * (xmin + xmax);
    const float ymean = 0.5F * (ymin + ymax);

    area = 0.F;

    for (int ipol = 1; ipol <= npol; ++ipol) {
        int ipol1 = ipol + 1;
        if (ipol == npol) {
            ipol1 = 1;
        }
        const float xa = xpol(ipol);
        const float ya = ypol(ipol);
        const float xb = xpol(ipol1);
        const float yb = ypol(ipol1);

        const float darea = 0.5F * (((xa - xmean) * (yb - ymean)) - ((xb - xmean) * (ya - ymean)));
        area = area + darea;
    }
}

BARRACUDA_HD void z_steps(const float* x_, float* dx_, int nx) {
    const ArrayView<const float, 1> x(x_, {nx});
    const ArrayView<float, 1> dx(dx_, {nx});
    if (nx < 1) {
        return;
    }
    if (nx == 1) {
        dx(1) = 0.F;
    } else {
        for (int ix = 2; ix <= nx - 1; ++ix) {
            dx(ix) = 0.5F * (x(ix + 1) - x(ix - 1));
        }

        // With two values, SWAN reads DX(2) before it sets it.
        if (nx >= 4) {
            dx(1) = (dx(2) * dx(2)) / dx(3);
            dx(nx) = (dx(nx - 1) * dx(nx - 1)) / dx(nx - 2);
        } else {
            dx(1) = dx(2);
            dx(nx) = dx(nx - 1);
        }
    }
}

void z_upper(std::span<char> str) {
    const auto nlen = static_cast<int>(str.size());

    const int ial = static_cast<unsigned char>('a');
    const int iau = static_cast<unsigned char>('A');
    const int izl = static_cast<unsigned char>('z');

    for (int i = 1; i <= nlen; ++i) {
        const int c = static_cast<unsigned char>(str[static_cast<std::size_t>(i - 1)]);
        if (c >= ial && c <= izl) {
            str[static_cast<std::size_t>(i - 1)] = static_cast<char>((c - ial) + iau);
        }
    }
}

BARRACUDA_HD float z_wnumb(float w, float d, float grav) {
    float result = 0.F;
    if (d <= 0.F || w <= 0.F) {
        result = -10.F;
    } else {
        const float omega = (w * w) / grav;
        const float y = omega * d;
        float x = 0.F;
        if (y > 15.F) {
            x = y;
        } else {
            const float xx =
                y *
                (y +
                 (1.F /
                  (1.F +
                   (y *
                    (0.66667F +
                     (y *
                      (0.35550F +
                       (y *
                        (0.16084F +
                         (y * (0.06320F +
                               (y * (0.02174F +
                                     (y * (0.00654F +
                                           (y * (0.00171F +
                                                 (y * (0.00039F + (y * 0.00011F))))))))))))))))))));
            x = math::sqrt(xx);
        }
        result = x / d;
    }
    return result;
}

}  // namespace barracuda::swan
