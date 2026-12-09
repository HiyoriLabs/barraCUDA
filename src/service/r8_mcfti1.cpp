// Ported from fftpack51.ftn90.

#include "service/r8_mcfti1.hpp"

#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;
using fortran::Bounds;
using fortran::kAssumedSize;

}  // namespace

void r8_factor(int n, int& nf, double* fac_) {
    const ArrayView<double, 1> fac(fac_, {Bounds(1, kAssumedSize)});

    int nl = n;
    nf = 0;
    int j = 0;
    int ntry = 0;

    while (1 < nl) {
        j = j + 1;

        if (j == 1) {
            ntry = 4;
        } else if (j == 2) {
            ntry = 2;
        } else if (j == 3) {
            ntry = 3;
        } else if (j == 4) {
            ntry = 5;
        } else {
            ntry = ntry + 2;
        }

        for (;;) {
            const int nq = nl / ntry;
            const int nr = nl - ntry * nq;

            if (nr != 0) {
                break;
            }

            nf = nf + 1;
            fac(nf) = static_cast<double>(ntry);
            nl = nq;
        }
    }
}

void r8_mcfti1(int n, double* wa_, double& fnf, double* fac_) {
    const ArrayView<double, 1> wa(wa_, {Bounds(1, kAssumedSize)});
    const ArrayView<double, 1> fac(fac_, {Bounds(1, kAssumedSize)});

    // Get the factorization of N.
    int nf = 0;
    r8_factor(n, nf, fac_);
    fnf = static_cast<double>(nf);
    int iw = 1;
    int l1 = 1;

    // Set up the trigonometric tables.
    for (int k1 = 1; k1 <= nf; ++k1) {
        const auto ip = static_cast<int>(fac(k1));
        const int l2 = l1 * ip;
        const int ido = n / l2;
        r8_tables(ido, ip, wa.at(iw));
        iw = iw + (ip - 1) * (ido + ido);
        l1 = l2;
    }
}

void r8_tables(int ido, int ip, double* wa_) {
    const ArrayView<double, 3> wa(wa_, {ido, ip - 1, 2});

    // gfortran folds 8*ATAN(1.0D+00) to 8 times pi/4 rounded to double.
    const double tpi = 8.0 * 0x1.921fb54442d18p-1;
    const double argz = tpi / static_cast<double>(ip);
    const double arg1 = tpi / static_cast<double>(ido * ip);

    for (int j = 2; j <= ip; ++j) {
        const double arg2 = static_cast<double>(j - 1) * arg1;

        for (int i = 1; i <= ido; ++i) {
            const double arg3 = static_cast<double>(i - 1) * arg2;
            wa(i, j - 1, 1) = math::cos(arg3);
            wa(i, j - 1, 2) = math::sin(arg3);
        }

        if (5 < ip) {
            const double arg4 = static_cast<double>(j - 1) * argz;
            wa(1, j - 1, 1) = math::cos(arg4);
            wa(1, j - 1, 2) = math::sin(arg4);
        }
    }
}

}  // namespace barracuda::swan
