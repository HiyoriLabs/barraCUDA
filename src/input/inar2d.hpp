#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INAR2D (ocpmix.ftn): reads the 2-D array arr(mxa, mya), for example a
// bottom or one wind component, from unit ndsd. A file starts with nhed
// heading lines, which a formatted one echoes to PRINT. idfm 0 reads free
// format, a positive idfm the format rform and a negative one unformatted
// records; idla (1 to 6) gives the layout. The values read are multiplied
// by vfac; points the file leaves out keep their values. At the end of the
// file, the next file of a series listed on unit ndsl, if any, is opened,
// past its nhedf heading lines, and read instead. idla returns -1 when the
// data end, with ndsd 0, and -2 after a read error.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inar2d(model::Modules& m, fortran::Io& io, float* arr_, int mxa, int mya, int ndsl, int& ndsd,
            int idfm, std::string_view rform, int& idla, float vfac, int nhed, int nhedf);

}  // namespace barracuda::swan
