#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PLTSRC (swancom2.ftn): writes the source terms at each test point,
// SWTSDA's planes plwnds to plswel (MDC, MSC, NPTST), with the spectrum ac2:
// their integrals to the PAR file (IFPAR), per frequency to the S1D file
// (IFS1D) and as spectra to the S2D file (IFS2D), and then clears the
// planes. A dry test point writes NODATA. IPTST, LXDMP and LYDMP of SWCOMM4
// are its loop's variables.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void pltsrc(model::Modules& m, fortran::Io& io, float* plwnds_, float* plwndd_, float* plwcap_,
            float* plbtfr_, float* plwbrk_, float* plnl4s_, float* plnl4d_, float* pltri_,
            float* plvegt_, float* plturb_, float* plmud_, float* plice_, float* plbrag_,
            float* plqcs_, float* plswel_, const float* ac2_, const float* spcsig_,
            const float* dep2_, const int* xytst_, const int* kgrpnt_);

}  // namespace barracuda::swan
