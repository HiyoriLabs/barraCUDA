#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCSURF (SwanQCM.ftn90): the source term of QC surf breaking at point
// KCGRD(1) (Smit et al. 2015): the correlation function, the inverse Fourier
// transform of the Wigner distribution on the lag grid's wave numbers KXD,
// KYD, times the bulk dissipation of the previous iteration as a function of
// spatial lag (its internal procedure bdiss), transformed forward again and
// rescaled so that its integral is the bulk dissipation's times the Wigner
// distribution's (varchk); interpolated bilinearly back to the spectral grid
// and divided by the Jacobian into memqcb(:,:,KCGRD(1)). Zero at a dry
// point. cfd, wfd and wsavd are the work arrays of the FFTs, wsavd set up by
// CFFT2I.

#include <complex>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swqcsurf(model::Modules& m, fortran::Io& io, float* memqcb_, const float* ac2_,
              const float* dep2_, std::complex<double>* cfd_, double* wfd_, const double* wsavd_,
              const float* kwave_, const float* cgo_, const float* spcdir_, const float* spcsig_);

}  // namespace barracuda::swan
