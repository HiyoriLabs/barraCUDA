#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOUTP (swanout1.ftn): processes the NREOQ output requests of list FORQ.
// For each request that is due, SWORDC analyses it and SWODDC its point
// set of list FOPS; SWOEXC, SWOEXD, SWOEXA and SWOEXF then compute the
// requested quantities at the set's points, and SWBLOK (SWBLKP when
// computing in parallel), SWTABP or SWSPEC writes them as a block, a table
// or spectra. ourqt (MAX_OUTP_REQ) holds the requests' output times; ac2
// (MDC, MSC, MCGRD) is the action density, compda (MCGRD, MCMVAR) the
// computed quantities, and xytst the test points AC2TST writes.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoutp(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* spcdir_, const float* compda_, const int* xytst_, const int* kgrpnt_,
            const float* xcgrid_, const float* ycgrid_, double* ourqt_);

}  // namespace barracuda::swan
