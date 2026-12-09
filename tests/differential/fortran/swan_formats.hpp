#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The formats of SWAN's data transfer statements, found by reading its
// switched sources as gfortran reads them: every FORMAT statement and every
// literal format of a READ, WRITE or PRINT statement, with whether a READ
// uses it.

#include <cstddef>
#include <set>
#include <string>
#include <vector>

namespace barracuda::differential::io {

struct SwanFormat {
    // "file:line" of the statement.
    std::string where;
    // The format as gfortran passes it to its runtime.
    std::string text;
    // Whether a READ statement uses it.
    bool read = false;
    // Whether a WRITE or PRINT statement uses it, or no statement does.
    bool written = false;
};

struct SwanSources {
    std::size_t files = 0;
    std::vector<SwanFormat> formats;
    // The names, in upper case, of the character variables that statements
    // take their formats from.
    std::set<std::string> format_variables;
    // Statements the scan could not follow: a label no FORMAT statement of
    // the program unit has, or a format expression other than a literal.
    std::vector<std::string> problems;
};

// Scans each .f (fixed form) and .f90 (free form) file in directory.
SwanSources scan_swan_sources(const std::string& directory);

}  // namespace barracuda::differential::io
