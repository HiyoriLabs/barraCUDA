#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCUFT (SwanQCM.ftn90): the Fourier transforms over the coherent region
// XPSC around point KCGRD(1) of the modulations of the ambient current, by
// the input current around the point in computational directions, limited
// to PNUMS(18) times the shallow-water celerity: uxft(NCOZ,NCOZ) of its
// x-component and uyft of its y-component, zero at a dry point. cft, rft,
// sft, wft and wsave are the work arrays of the FFTs, wsave set up by CFFT2I.

#include <complex>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swqcuft(model::Modules& m, fortran::Io& io, std::complex<float>* uxft_,
             std::complex<float>* uyft_, const float* dep2_, const float* ux2_, const float* uy2_,
             std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
             const double* wsave_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the input fields, the
// computational grid and SwanQCM's arrays that the CUDA backend gives the
// sweep (model/sweep_arrays.hpp). Its lanes share out the coherent region's
// points and the transforms' elements.
__device__ void swqcuft(model::Sweep& m, fortran::Io& io, std::complex<float>* uxft_,
                        std::complex<float>* uyft_, const float* dep2_, const float* ux2_,
                        const float* uy2_, std::complex<double>* cft_, double* rft_, double* sft_,
                        double* wft_, const double* wsave_);
#endif

}  // namespace barracuda::swan
