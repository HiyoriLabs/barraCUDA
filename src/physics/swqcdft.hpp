#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCDFT (SwanQCM.ftn90): for each frequency, the Fourier transforms over
// the coherent region XPSC around point KCGRD(1) of the modulations, by the
// input depth (plus water levels) around the point, of the relative
// frequency and of the group velocity: their imaginary part into
// sigft(NCOZ,NCOZ,MSC) and their real part into cgft. A frequency whose
// waves are in deep water, or whose depths hardly vary, is skipped, and a
// dry point gives zeros. cft, rft, sft, wft and wsave are the work arrays of
// the FFTs, wsave set up by CFFT2I.

#include <complex>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swqcdft(model::Modules& m, fortran::Io& io, float* sigft_, float* cgft_, const float* dep2_,
             const float* kwave_, const float* cgo_, std::complex<double>* cft_, double* rft_,
             double* sft_, double* wft_, const double* wsave_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the input fields, the
// computational grid and SwanQCM's arrays that the CUDA backend gives the
// sweep (model/sweep_arrays.hpp). Its lanes share out the coherent region's
// points and the transforms' elements.
__device__ void swqcdft(model::Sweep& m, fortran::Io& io, float* sigft_, float* cgft_,
                        const float* dep2_, const float* kwave_, const float* cgo_,
                        std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
                        const double* wsave_);
#endif

}  // namespace barracuda::swan
