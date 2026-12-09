#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The procedures of MODULE M_FILEIO (m_fileio.f90), with which the exact
// quadruplets open, delete and close their files.
//
// Z_FILEIO opens the file filename with the status and form that qual names
// (status O, R, S, U or D for delete; form F, U or B) and returns its unit
// in iunit, searching a free one with Z_FLUNIT when iufind is 1. Z_FCLOSE
// closes a unit and sets it to -1. Z_FLUNIT finds the first unit from 60 to
// 200, except 100 to 102, that no file is connected to.

#include <span>
#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void z_fileio(model::Modules& m, fortran::Io& io, std::span<char> filename, std::string_view qual,
              int iufind, int& iunit, int& iostat);

void z_fclose(fortran::Io& io, int& iunit);

void z_flunit(fortran::Io& io, int& iunit, int& ierr);

}  // namespace barracuda::swan
