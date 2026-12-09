#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FAC3WW (swancom4.ftn): the frequency- and space-dependent data of the triad
// interactions, for the depths dep(2..MCGRD) and frequencies spcsig. It clears
// QTRI2 and, by ITRIAD:
// - 1 and 11 (LTA): sets the offsets and weights ISP, ISP1, WISP, WISP1, ISM,
//   ISM1, WISM and WISM1 of the frequencies at 2 and 3 times, and at 1/2, 1/3
//   and 2/3 times, a given one, and stores the coupling coefficients of the
//   self-interactions in QTRI2(:,:,1) and of the sum interactions in
//   QTRI2(:,:,2), scaled by the group velocity for ITRIAD 11;
// - 2 and 3 (SPB): stores, for every pair of frequencies, the interpolation
//   weight and index of their difference and sum in QTRI1, the scaled
//   coupling coefficient in QTRI2(:,:,1) and the three interaction
//   coefficients in QTRI2(:,:,2:4);
// - 5 (DCTA): stores the interpolation weight and index of the difference of
//   every pair of frequencies (each pair once with TCOLL) in QTRI1, and the
//   collinear coupling coefficients of both in QTRI2(:,:,1:2).
// Points at or below DEPMIN are dry: wavenumber -1 and group velocity 0.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void fac3ww(model::Modules& m, fortran::Io& io, const float* dep_, const float* spcsig_);

}  // namespace barracuda::swan
