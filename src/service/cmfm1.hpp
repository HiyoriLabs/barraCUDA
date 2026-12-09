#pragma once

// CMFM1B and CMFM1F (fftpack51.ftn90): the backward and forward transforms
// of lot complex sequences of length n in c, the elements of a sequence inc
// apart and the sequences jump apart, one pass per factor of n with ch as
// work space. wa holds the passes' tables, fnf the number of factors and fac
// the factors, as R8_MCFTI1 sets them. Both backends run them.

#include <complex>

#include "mathlib/hd.hpp"

namespace barracuda::swan {

BARRACUDA_HD void cmfm1b(int lot, int jump, int n, int inc, std::complex<double>* c_, double* ch_,
                         const double* wa_, double fnf, const double* fac_);

BARRACUDA_HD void cmfm1f(int lot, int jump, int n, int inc, std::complex<double>* c_, double* ch_,
                         const double* wa_, double fnf, const double* fac_);

}  // namespace barracuda::swan
