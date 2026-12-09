#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REPARM (ocpmix.ftn): reads how an input grid is to be read: the file name,
// or with SERIES the name of a file whose first line names it; then, for a
// file other than the one REPARM read last, the lay-out idla, the heading
// lines nhedf, nhedt (when idyn is positive) and nhedc (when logc), and the
// format: FREE (idfm 0), UNFORMATTED (-1) or FORMAT with a number or a
// format string in rform. It opens that file, on a free unit returned in
// ndsd, and skips its heading lines, printing the formatted ones. ndsl is
// the unit of the SERIES file.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void reparm(model::Modules& m, fortran::Io& io, int& ndsl, int& ndsd, int& idla, int& idfm,
            std::span<char> rform, int& nhedf, int idyn, int& nhedt, bool logc, int& nhedc);

}  // namespace barracuda::swan
