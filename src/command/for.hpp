#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FOR (ocpmix.ftn): opens a file for sequential access. iunit 0 asks for a
// free unit number from FUNLO up, which FOR returns; another iunit names the
// unit. ddname names the file, and FOR replaces DIRCH1 by DIRCH2 in it. sf
// gives the status, O(ld), N(ew), S(cratch) or U(nknown), then the form,
// F(ormatted) or U(nformatted). iostat 0 prints every message, -1 only the
// errors and -2 none; FOR returns 0 in it or an error code, negative for
// its own errors and the IOSTAT of OPEN for a failed one, in which case
// iunit becomes -1.

#include <string_view>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void for_(model::Modules& m, fortran::Io& io, int& iunit,
          fortran::Character<model::Ocpcomm2::lenfnm>& ddname, std::string_view sf, int& iostat);

}  // namespace barracuda::swan
