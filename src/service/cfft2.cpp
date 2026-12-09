// Ported from fftpack51.ftn90.

#include "service/cfft2.hpp"

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/math.hpp"
#include "service/cfftm.hpp"
#include "service/fftpack_support.hpp"
#include "service/xerfft.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;

// INT(LOG(REAL(N,KIND=8))/LOG(2.0D+00)), which sizes FFTPACK's work arrays.
// gfortran folds LOG(2.0D+00), which is correctly rounded, as the shim's is.
BARRACUDA_HD int int_log2(int n) {
    return fft_int(math::log(static_cast<double>(n)) / math::log(2.0));
}

#ifdef __CUDA_ARCH__
// The device's transform of the lot sequences of one dimension, of n
// elements inc apart, sequence k from c_ + k * jump (cfft2.hpp): the lanes
// share the sequences out, and each calls CFFTMB, or CFFTMF if forward, with
// LOT 1 on its own, in that sequence's own 2 * n doubles of work_ and with
// its own IER. A nonzero IER goes to XERFFT for srname, as CFFT2B's and
// CFFT2F's does, which traps here.
template <bool forward>
__device__ void each_sequence(fortran::Io& io, const char* srname, int lot, int jump, int n,
                              int inc, std::complex<double>* c_, const double* wsave_, int lensav,
                              double* work_) {
    fortran::do_concurrent(0, lot - 1, [&](int k) {
        int ier1 = 0;
        if constexpr (forward) {
            cfftmf(io, 1, jump, n, inc, c_ + k * jump, inc * (n - 1) + 1, wsave_, lensav,
                   work_ + 2 * n * k, 2 * n, ier1);
        } else {
            cfftmb(io, 1, jump, n, inc, c_ + k * jump, inc * (n - 1) + 1, wsave_, lensav,
                   work_ + 2 * n * k, 2 * n, ier1);
        }
        if (ier1 != 0) {
            xerfft(io, srname, -5);
        }
    });
}
#endif

}  // namespace

// CFFT2B and CFFT2F stay out of line on a device: see qcsource_on_device
// (physics/qcsource.cpp).
__attribute__((noinline)) BARRACUDA_HD void cfft2b(fortran::Io& io, int ldim, int l, int m,
                                                   std::complex<double>* c_, const double* wsave_,
                                                   int lensav, double* work_, int lenwrk,
                                                   int& ier) {
    const ArrayView<const double, 1> wsave(wsave_, {lensav});
    int ier1 = 0;

    ier = 0;

    // XERFFT stops the program, so none of these returns.
    if (ldim < l) {
        ier = 5;
        xerfft(io, "cfft2b", -2);
    } else if (lensav < 2 * l + int_log2(l) + 2 * m + int_log2(m) + 8) {
        ier = 2;
        xerfft(io, "cfft2b", 6);
    } else if (lenwrk < 2 * l * m) {
        ier = 3;
        xerfft(io, "cfft2b", 8);
    }

    // transform x lines of c array
    int iw = 2 * l + int_log2(l) + 3;

#ifdef __CUDA_ARCH__
    // Device only: a lane per sequence, each with its own IER (cfft2.hpp).
    each_sequence<false>(io, "cfft2b", l, 1, m, ldim, c_, wsave.at(iw), 2 * m + int_log2(m) + 4,
                         work_);
#else
    cfftmb(io, l, 1, m, ldim, c_, (l - 1) + ldim * (m - 1) + 1, wsave.at(iw),
           2 * m + int_log2(m) + 4, work_, 2 * l * m, ier1);
#endif

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2b", -5);
    }

    // transform y lines of c array
    iw = 1;

#ifdef __CUDA_ARCH__
    // Device only: a lane per sequence, each with its own IER (cfft2.hpp).
    each_sequence<false>(io, "cfft2b", m, ldim, l, 1, c_, wsave.at(iw), 2 * l + int_log2(l) + 4,
                         work_);
#else
    cfftmb(io, m, ldim, l, 1, c_, (m - 1) * ldim + l, wsave.at(iw), 2 * l + int_log2(l) + 4, work_,
           2 * m * l, ier1);
#endif

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2b", -5);
    }
}

__attribute__((noinline)) BARRACUDA_HD void cfft2f(fortran::Io& io, int ldim, int l, int m,
                                                   std::complex<double>* c_, const double* wsave_,
                                                   int lensav, double* work_, int lenwrk,
                                                   int& ier) {
    const ArrayView<const double, 1> wsave(wsave_, {lensav});
    int ier1 = 0;

    ier = 0;

    // XERFFT stops the program, so none of these returns.
    if (ldim < l) {
        ier = 5;
        xerfft(io, "cfft2f", -2);
    } else if (lensav < 2 * l + int_log2(l) + 2 * m + int_log2(m) + 8) {
        ier = 2;
        xerfft(io, "cfft2f", 6);
    } else if (lenwrk < 2 * l * m) {
        ier = 3;
        xerfft(io, "cfft2f", 8);
    }

    // transform x lines of c array
    int iw = 2 * l + int_log2(l) + 3;

#ifdef __CUDA_ARCH__
    // Device only: a lane per sequence, each with its own IER (cfft2.hpp).
    each_sequence<true>(io, "cfft2f", l, 1, m, ldim, c_, wsave.at(iw), 2 * m + int_log2(m) + 4,
                        work_);
#else
    cfftmf(io, l, 1, m, ldim, c_, (l - 1) + ldim * (m - 1) + 1, wsave.at(iw),
           2 * m + int_log2(m) + 4, work_, 2 * l * m, ier1);
#endif

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2f", -5);
    }

    // transform y lines of c array
    iw = 1;
#ifdef __CUDA_ARCH__
    // Device only: a lane per sequence, each with its own IER (cfft2.hpp).
    each_sequence<true>(io, "cfft2f", m, ldim, l, 1, c_, wsave.at(iw), 2 * l + int_log2(l) + 4,
                        work_);
#else
    cfftmf(io, m, ldim, l, 1, c_, (m - 1) * ldim + l, wsave.at(iw), 2 * l + int_log2(l) + 4, work_,
           2 * m * l, ier1);
#endif

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2f", -5);
    }
}

void cfft2i(fortran::Io& io, int l, int m, double* wsave_, int lensav, int& ier) {
    const ArrayView<double, 1> wsave(wsave_, {lensav});
    int ier1 = 0;

    ier = 0;

    // XERFFT stops the program, so neither of these returns.
    if (lensav < 2 * l + int_log2(l) + 2 * m + int_log2(m) + 8) {
        ier = 2;
        xerfft(io, "cfft2i", 4);
    }

    cfftmi(io, l, wsave.at(1), 2 * l + int_log2(l) + 4, ier1);

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2i", -5);
    }

    cfftmi(io, m, wsave.at(2 * l + int_log2(l) + 3), 2 * m + int_log2(m) + 4, ier1);

    if (ier1 != 0) {
        ier = 20;
        xerfft(io, "cfft2i", -5);
    }
}

}  // namespace barracuda::swan
