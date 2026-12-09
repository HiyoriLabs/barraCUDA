#pragma once

// FFTPACK 5.1's complex transforms of multiple sequences
// (fftpack51.ftn90):
// - CFFTMI: sets up wsave for transforms of length n;
// - CFFTMB and CFFTMF: the backward and forward transforms of lot sequences
//   of length n in c(lenc), the elements of a sequence inc apart and the
//   sequences jump apart, with work(lenwrk) as work space. The forward
//   transform scales by 1/n;
// - XERCON: whether inc, jump, n and lot are consistent, so that no element
//   belongs to two sequences.
// An invalid argument goes to XERFFT, which stops the program. Both backends
// run all but CFFTMI, which only the host runs.

#include <complex>

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"

namespace barracuda::swan {

void cfftmi(fortran::Io& io, int n, double* wsave_, int lensav, int& ier);

BARRACUDA_HD void cfftmb(fortran::Io& io, int lot, int jump, int n, int inc,
                         std::complex<double>* c_, int lenc, const double* wsave_, int lensav,
                         double* work_, int lenwrk, int& ier);

BARRACUDA_HD void cfftmf(fortran::Io& io, int lot, int jump, int n, int inc,
                         std::complex<double>* c_, int lenc, const double* wsave_, int lensav,
                         double* work_, int lenwrk, int& ier);

BARRACUDA_HD bool xercon(int inc, int jump, int n, int lot);

}  // namespace barracuda::swan
