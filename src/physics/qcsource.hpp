#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// QCSOURCE (SwanQCM.ftn90): the source terms of the quasi-coherent
// framework at the point (ix, iy) of sweep swpdir. With IGEN 4 it starts the
// matrix and the processes' coefficients from zero and adds surf breaking
// (SSURF) and, from the second iteration, QC surf breaking (SWQCSURF); with
// IQCM > 0, QC scattering by depth and current (SWQCDFT, SWQCUFT, SWQCWIG or
// SwanGradWig, and SWQCSCAT). The QC terms are computed for the whole
// spectrum at each point once per iteration, in the first sweep that reaches
// it, and FILQCM adds them to imatra over the bins of every sweep.
//
// Both backends run it but for QC surf breaking, which the CUDA backend
// refuses (backend/cuda/unsupported.cpp): SWQCSURF, and on an unstructured
// mesh SwanGradWig, run on the host only.

#include <complex>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void qcsource(model::Modules& m, fortran::Io& io, float* imatra_, float* imatda_, int iter,
              const float* ac2_, const float* dep2_, const float* ux2_, const float* uy2_,
              int swpdir, int ix, int iy, const float* rdx_, const float* rdy_, const float* kwave_,
              const float* cgo_, float* sigft_, float* cgft_, std::complex<float>* uxft_,
              std::complex<float>* uyft_, float* memqcm_, float* memqcb_, float* plqcs_,
              float* plwbrk_, float* dissc0_, float* dissc1_, float* genc0_, float* genc1_,
              float* redc0_, float* redc1_, const float* spcsig_, const float* spcdir_,
              const int* idcmin_, const int* idcmax_, int isstop, const float* ecos_,
              const float* esin_, float etot, float hm, float qb, float smebrk, float kteta,
              float kmespc, std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
              const double* wsave_, std::complex<double>* cfd_, double* wfd_, const double* wsavd_);

#if defined(__CUDACC__)
// QCSOURCE on a device, for the warp's Sweep, with the input fields, the
// computational grid and SwanQCM's arrays that the CUDA backend gives the
// sweep, and its own arrays of the quasi-coherent model: MEMQCM, WSAVE and the
// warp's work arrays (model/sweep_arrays.hpp). RDX and RDY come as the values
// SWQCWIG reads, and the arrays of QC surf breaking, which the backend
// refuses, not at all.
__device__ void qcsource_on_device(model::Sweep& m, fortran::Io& io, float* imatra_, float* imatda_,
                                   int iter, const float* ac2_, const float* dep2_,
                                   const float* ux2_, const float* uy2_, int swpdir, int ix, int iy,
                                   float rdx1, float rdx2, float rdy1, float rdy2,
                                   const float* kwave_, const float* cgo_, float* plqcs_,
                                   float* plwbrk_, float* dissc0_, float* dissc1_, float* genc0_,
                                   float* genc1_, float* redc0_, float* redc1_,
                                   const float* spcsig_, const float* spcdir_, const int* idcmin_,
                                   const int* idcmax_, int isstop, float etot, float hm, float qb,
                                   float smebrk, float kteta, float kmespc);

// The overload that SWOMPU calls on a device, inline, so that SWOMPU keeps
// RDX and RDY in registers, as an out-of-line call that took their addresses
// would keep them in local memory, and keeps no pointer live across SOURCE for
// the arrays that qcsource_on_device takes from the backend: the backend's
// kernel passes them null, and this ignores them.
__device__ inline void qcsource(
    model::Sweep& m, fortran::Io& io, float* imatra_, float* imatda_, int iter, const float* ac2_,
    const float* dep2_, const float* ux2_, const float* uy2_, int swpdir, int ix, int iy,
    const float* rdx_, const float* rdy_, const float* kwave_, const float* cgo_, float* /*sigft_*/,
    float* /*cgft_*/, std::complex<float>* /*uxft_*/, std::complex<float>* /*uyft_*/,
    float* /*memqcm_*/, float* /*memqcb_*/, float* plqcs_, float* plwbrk_, float* dissc0_,
    float* dissc1_, float* genc0_, float* genc1_, float* redc0_, float* redc1_,
    const float* spcsig_, const float* spcdir_, const int* idcmin_, const int* idcmax_, int isstop,
    const float* /*ecos_*/, const float* /*esin_*/, float etot, float hm, float qb, float smebrk,
    float kteta, float kmespc, std::complex<double>* /*cft_*/, double* /*rft_*/, double* /*sft_*/,
    double* /*wft_*/, const double* /*wsave_*/, std::complex<double>* /*cfd_*/, double* /*wfd_*/,
    const double* /*wsavd_*/) {
    qcsource_on_device(m, io, imatra_, imatda_, iter, ac2_, dep2_, ux2_, uy2_, swpdir, ix, iy,
                       rdx_[0], rdx_[1], rdy_[0], rdy_[1], kwave_, cgo_, plqcs_, plwbrk_, dissc0_,
                       dissc1_, genc0_, genc1_, redc0_, redc1_, spcsig_, spcdir_, idcmin_, idcmax_,
                       isstop, etot, hm, qb, smebrk, kteta, kmespc);
}
#endif

}  // namespace barracuda::swan
