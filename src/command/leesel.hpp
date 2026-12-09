#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// LEESEL (ocpcre.ftn): reads the next item of the command file. ELTYPE says
// what it is:
//
//   'INT', 'REAL'  a number, in ELINT or ELREAL, as written in ELTEXT;
//   'CHAR'         a quoted string, in ELTEXT(1:LENCST);
//   'KEY'          a keyword, upper case, in ELTEXT and its first eight
//                  characters in KEYWRD;
//   'EMPT'         an empty item between commas, or one after a repetition
//                  count that ends without a value;
//   'EOR'          the end of a command: ';', '/', '!' or the end of a line;
//   'OTHR'         anything else, in ELTEXT;
//
// and at the end of the file ELTYPE is 'EOF' and ELTEXT 'STOP'. A count
// n*item returns the item n times. Comments between two COMID characters,
// '(' and blanks are skipped, and '_' or '&' continues the command on the
// next line.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void leesel(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
