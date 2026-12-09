#pragma once

// FFTPACK 5.1's two-dimensional complex transforms (fftpack51.ftn90):
// - CFFT2I: sets up wsave for transforms of l by m elements;
// - CFFT2B and CFFT2F: the backward and forward transforms of the first l by
//   m elements of c(ldim, m), with work(lenwrk) as work space. The forward
//   transform scales by 1/(l m), so that CFFT2F after CFFT2B gives the input
//   back. Each transforms the l sequences along the second dimension, then
//   the m along the first.
// An invalid argument goes to XERFFT, which stops the program.
//
// Both backends run CFFT2B and CFFT2F; only the host runs CFFT2I. The host
// transforms all the sequences along a dimension in one call of CFFTMB or
// CFFTMF, as SWAN does. On a device the lanes of a warp, which call the
// routine together with the same arguments, share the sequences out: each
// lane transforms whole sequences, one call with LOT 1 at a time, in that
// sequence's own 2 * (its length) doubles of work and with its own IER, and
// the lanes wait for each other between the two dimensions. A sequence's sums
// stay within the sequence either way, so c and ier come out with the same
// bits on both backends; work, which holds each pass's intermediate values,
// is all that differs, and a device promises nothing about it.

#include <complex>

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"

namespace barracuda::swan {

void cfft2i(fortran::Io& io, int l, int m, double* wsave_, int lensav, int& ier);

BARRACUDA_HD void cfft2b(fortran::Io& io, int ldim, int l, int m, std::complex<double>* c_,
                         const double* wsave_, int lensav, double* work_, int lenwrk, int& ier);

BARRACUDA_HD void cfft2f(fortran::Io& io, int ldim, int l, int m, std::complex<double>* c_,
                         const double* wsave_, int lensav, double* work_, int lenwrk, int& ier);

}  // namespace barracuda::swan
