#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOMPU (swancom1.ftn): one grid point of one sweep. It sets up the
// stencil (IXCGRD, IYCGRD, KCGRD, ICMAX and the scheme PROPSL), finds
// whether the point is a test point, and at a wet point computes the wave
// numbers and propagation velocities, the bins of the sweep, the wind, the
// first guess of a stationary computation, the integral parameters, the
// transmission and reflection at obstacles, the source terms and the
// transport; it then solves the system for AC2, rescales and limits the
// result and, with LADDS, accumulates the output quantities. On a device,
// cgo1 takes the old time level's group velocities at the stencil, which S&L
// reads, and the host's CAX1 and CAY1 are not used.

#include <complex>

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swompu(
    model::Sweep& m, fortran::Io& io, int swpdir, int ksx, int ksy, int ix, int iy, float ddx,
    float ddy, float dt, float& snlc1, float& dal1, float& dal2, float& dal3, float& xis,
    float* swtsda_, int& inocnv, float* ac2_, float* compda_, const float* spcdir_,
    const float* spcsig_, const int* xytst_, int iter, float* cgo_, float* cax_, float* cay_,
    float* cas_, float* cad_, float* swmatr_, bool* lswmat_, float* kwave_, float* dmw_,
    float* alimw_, bool* groww_, float* ue_, float* sa1_, float* sa2_, float* da1c_, float* da1p_,
    float* da1m_, float* da2c_, float* da2p_, float* da2m_, float* sfnl_, float* dsnl_,
    float* memnl4_, float* qtl1_, float* qtl2_, int* idcmin_, int* idcmax_, int* wwint_,
    float* wwawg_, float* wwswg_, int* iscmin_, int* iscmax_, bool* anywnd_, const float* ac1_,
    int it, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* cross_,
    float* obredf_, float* reflso_, float* fbd_, float* membrg_, float* sigft_, float* cgft_,
    std::complex<float>* uxft_, std::complex<float>* uyft_, std::complex<double>* cft_,
    double* rft_, double* sft_, double* wft_, double* wsave_, std::complex<double>* cfd_,
    double* wfd_, double* wsavd_, float* memqcm_, float* memqcb_, int* islmin_, int* nflim_,
    int* nrscal_, float* memsina_, float* memsinb_, float* cax1_,
    float* cay1_ BARRACUDA_ON_DEVICE(, float* cgo1_));
BARRACUDA_SWEEP_HOST(swompu)

}  // namespace barracuda::swan
