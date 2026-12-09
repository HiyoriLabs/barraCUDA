#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The node number that the command readers append to an output file name in
// a parallel run: ILPOS = INDEX(FILENM,' ')-1, then
// WRITE (FILENM(ILPOS+1:ILPOS+4), '(''-'',I3.3)') INODE. Also the internal
// WRITE into a substring of FILENM that it is made of.

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

using Filename = fortran::Character<model::Ocpcomm2::lenfnm>;

// WRITE (S(I:J), FORMAT) VALUE. SWAN writes outside S when the substring
// is; the port keeps the characters inside.
template <typename T>
void write_substring(Filename& s, int i, int j, std::string_view format, const T& value) {
    std::string record(static_cast<std::size_t>(j - i + 1), ' ');
    fortran::write_internal(std::span<char>(record), format) << value;
    for (int k = std::max(i, 1); k <= std::min(j, static_cast<int>(Filename::len())); ++k) {
        s(k) = record[static_cast<std::size_t>(k - i)];
    }
}

inline void node_suffix(model::Modules& m) {
    auto& filenm = m.ocpcomm2.filenm;
    const int ilpos = fortran::index(filenm.view(), " ") - 1;
    write_substring(filenm, ilpos + 1, ilpos + 4, "('-',I3.3)", m.m_parall.inode);
}

}  // namespace barracuda::swan
