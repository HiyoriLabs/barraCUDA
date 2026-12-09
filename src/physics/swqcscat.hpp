#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCSCAT (SwanQCM.ftn90): the source term of QC scattering at point
// KCGRD(1) for all sweeps together (Smit et al. 2015, Akrish et al. 2020): on
// the wave number grid KX, KY, the transport of the Wigner distribution w,
// with derivatives dwdx and dwdy, by the group velocity and current, and its
// convolution with the transforms of the modulations of the relative
// frequency (sigft), group velocity (cgft) and current (uxft, uyft) over the
// coherent region, interpolated bilinearly back to the spectral grid and
// divided by the Jacobian into memqcm(:,:,KCGRD(1)). Zero at a dry point.

#include <complex>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swqcscat(model::Modules& m, fortran::Io& io, float* memqcm_, const float* w_,
              const float* dwdx_, const float* dwdy_, const float* sigft_, const float* cgft_,
              const std::complex<float>* uxft_, const std::complex<float>* uyft_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* spcdir_,
              const float* spcsig_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with SwanQCM's wave number grid
// that the CUDA backend gives the sweep (model/sweep_arrays.hpp). Its lanes
// share out the wave number grid's points, each summing its own convolution
// in SWAN's order, and then the spectrum's bins.
__device__ void swqcscat(model::Sweep& m, fortran::Io& io, float* memqcm_, const float* w_,
                         const float* dwdx_, const float* dwdy_, const float* sigft_,
                         const float* cgft_, const std::complex<float>* uxft_,
                         const std::complex<float>* uyft_, const float* dep2_, const float* kwave_,
                         const float* cgo_, const float* spcdir_, const float* spcsig_);
#endif

}  // namespace barracuda::swan
