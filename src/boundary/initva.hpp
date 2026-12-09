#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INITVA (swanpre1.ftn): reads the rest of an INITIAL command and sets the
// initial wave field in ac2: the default (ICOND 1, which SWINCO computes
// later), a spectrum from wave parameters copied to every point of a region
// (ICOND 2), zero (ICOND 3), or the spectra of a hotstart file, free format
// or unformatted, from one node or one file per node (ICOND 4).

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void initva(model::Modules& m, fortran::Io& io, float* ac2_, const float* spcsig_,
            const float* spcdir_, const int* kgrpnt_);

}  // namespace barracuda::swan
