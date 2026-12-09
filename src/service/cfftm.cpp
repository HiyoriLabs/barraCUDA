// Ported from fftpack51.ftn90.

#include "service/cfftm.hpp"

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/cmfm1.hpp"
#include "service/fftpack_support.hpp"
#include "service/r8_mcfti1.hpp"
#include "service/xerfft.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;
using fortran::Bounds;
using fortran::kAssumedSize;

}  // namespace

BARRACUDA_HD void cfftmb(fortran::Io& io, int lot, int jump, int n, int inc,
                         std::complex<double>* c_, int lenc, const double* wsave_, int lensav,
                         double* work_, int lenwrk, int& ier) {
    const ArrayView<const double, 1> wsave(wsave_, {Bounds(1, kAssumedSize)});

    ier = 0;

    // XERFFT stops the program, so none of these goes on.
    if (lenc < (lot - 1) * jump + inc * (n - 1) + 1) {
        ier = 1;
        xerfft(io, "cfftmb ", 6);
    } else if (lensav < 2 * n + fft_int(math::log(static_cast<double>(n)) / math::log(2.0)) + 4) {
        ier = 2;
        xerfft(io, "cfftmb ", 8);
    } else if (lenwrk < 2 * lot * n) {
        ier = 3;
        xerfft(io, "cfftmb ", 10);
    } else if (!xercon(inc, jump, n, lot)) {
        ier = 4;
        xerfft(io, "cfftmb ", -1);
    }

    if (n == 1) {
        return;
    }

    const int iw1 = n + n + 1;

    cmfm1b(lot, jump, n, inc, c_, work_, wsave_, wsave(iw1), wsave.at(iw1 + 1));
}

BARRACUDA_HD void cfftmf(fortran::Io& io, int lot, int jump, int n, int inc,
                         std::complex<double>* c_, int lenc, const double* wsave_, int lensav,
                         double* work_, int lenwrk, int& ier) {
    const ArrayView<const double, 1> wsave(wsave_, {Bounds(1, kAssumedSize)});

    ier = 0;

    // XERFFT stops the program, so none of these goes on.
    if (lenc < (lot - 1) * jump + inc * (n - 1) + 1) {
        ier = 1;
        xerfft(io, "cfftmf ", 6);
    } else if (lensav < 2 * n + fft_int(math::log(static_cast<double>(n)) / math::log(2.0)) + 4) {
        ier = 2;
        xerfft(io, "cfftmf ", 8);
    } else if (lenwrk < 2 * lot * n) {
        ier = 3;
        xerfft(io, "cfftmf ", 10);
    } else if (!xercon(inc, jump, n, lot)) {
        ier = 4;
        xerfft(io, "cfftmf ", -1);
    }

    if (n == 1) {
        return;
    }

    const int iw1 = n + n + 1;

    cmfm1f(lot, jump, n, inc, c_, work_, wsave_, wsave(iw1), wsave.at(iw1 + 1));
}

void cfftmi(fortran::Io& io, int n, double* wsave_, int lensav, int& ier) {
    const ArrayView<double, 1> wsave(wsave_, {Bounds(1, kAssumedSize)});

    ier = 0;

    if (lensav < 2 * n + fft_int(math::log(static_cast<double>(n)) / math::log(2.0)) + 4) {
        ier = 2;
        xerfft(io, "cfftmi ", 3);
    }

    if (n == 1) {
        return;
    }

    const int iw1 = n + n + 1;
    r8_mcfti1(n, wsave_, wsave(iw1), wsave.at(iw1 + 1));
}

BARRACUDA_HD bool xercon(int inc, int jump, int n, int lot) {
    int i = inc;
    int j = jump;

    while (j != 0) {
        const int jnew = fortran::mod(i, j);
        i = j;
        j = jnew;
    }

    // LCM = least common multiple of INC and JUMP.
    const int lcm = (inc * jump) / i;

    return !(lcm <= (n - 1) * inc && lcm <= (lot - 1) * jump);
}

}  // namespace barracuda::swan
