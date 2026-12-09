// Ported from fftpack51.ftn90.

#include "service/cmfm1.hpp"

#include <algorithm>

#include "fortran/array.hpp"
#include "service/cmfk.hpp"
#include "service/fftpack_support.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;
using fortran::Bounds;
using fortran::kAssumedSize;

// C is COMPLEX(KIND=8) C(*) here, and the passes take it as REAL(KIND=8)
// CC(2,...): each element as its real and imaginary parts, which is
// std::complex<double>'s layout too.
BARRACUDA_HD double* parts(std::complex<double>* c) {
    return reinterpret_cast<double*>(c);
}

}  // namespace

BARRACUDA_HD void cmfm1b(int lot, int jump, int n, int inc, std::complex<double>* c_, double* ch_,
                         const double* wa_, double fnf, const double* fac_) {
    double* const c = parts(c_);
    double* const ch = ch_;
    const ArrayView<const double, 1> wa(wa_, {Bounds(1, kAssumedSize)});
    const ArrayView<const double, 1> fac(fac_, {Bounds(1, kAssumedSize)});

    const int nf = fft_int(fnf);
    int na = 0;
    int l1 = 1;
    int iw = 1;
    for (int k1 = 1; k1 <= nf; ++k1) {
        const int ip = fft_int(fac(k1));
        const int l2 = ip * l1;
        const int ido = n / l2;
        const int lid = l1 * ido;
        const int nbr = 1 + na + 2 * std::min(ip - 2, 4);
        const double* const w = wa.at(iw);
        switch (nbr) {
            case 2:
                cmf2kb(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 3:
                cmf3kb(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 4:
                cmf3kb(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 5:
                cmf4kb(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 6:
                cmf4kb(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 7:
                cmf5kb(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 8:
                cmf5kb(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 9:
                cmfgkb(lot, ido, ip, l1, lid, na, c, c, jump, inc, ch, ch, 1, lot, w);
                break;
            case 10:
                cmfgkb(lot, ido, ip, l1, lid, na, ch, ch, 1, lot, c, c, jump, inc, w);
                break;
            default:
                // NBR 1, label 52, which also follows the GO TO for a value
                // out of range.
                cmf2kb(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
        }
        l1 = l2;
        iw = iw + (ip - 1) * (ido + ido);
        if (ip <= 5) {
            na = 1 - na;
        }
    }
}

BARRACUDA_HD void cmfm1f(int lot, int jump, int n, int inc, std::complex<double>* c_, double* ch_,
                         const double* wa_, double fnf, const double* fac_) {
    double* const c = parts(c_);
    double* const ch = ch_;
    const ArrayView<const double, 1> wa(wa_, {Bounds(1, kAssumedSize)});
    const ArrayView<const double, 1> fac(fac_, {Bounds(1, kAssumedSize)});

    const int nf = fft_int(fnf);
    int na = 0;
    int l1 = 1;
    int iw = 1;
    for (int k1 = 1; k1 <= nf; ++k1) {
        const int ip = fft_int(fac(k1));
        const int l2 = ip * l1;
        const int ido = n / l2;
        const int lid = l1 * ido;
        const int nbr = 1 + na + 2 * std::min(ip - 2, 4);
        const double* const w = wa.at(iw);
        switch (nbr) {
            case 2:
                cmf2kf(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 3:
                cmf3kf(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 4:
                cmf3kf(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 5:
                cmf4kf(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 6:
                cmf4kf(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 7:
                cmf5kf(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
            case 8:
                cmf5kf(lot, ido, l1, na, ch, 1, lot, c, jump, inc, w);
                break;
            case 9:
                cmfgkf(lot, ido, ip, l1, lid, na, c, c, jump, inc, ch, ch, 1, lot, w);
                break;
            case 10:
                cmfgkf(lot, ido, ip, l1, lid, na, ch, ch, 1, lot, c, c, jump, inc, w);
                break;
            default:
                // NBR 1, label 52, which also follows the GO TO for a value
                // out of range.
                cmf2kf(lot, ido, l1, na, c, jump, inc, ch, 1, lot, w);
                break;
        }
        l1 = l2;
        iw = iw + (ip - 1) * (ido + ido);
        if (ip <= 5) {
            na = 1 - na;
        }
    }
}

}  // namespace barracuda::swan
