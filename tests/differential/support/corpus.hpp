#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The synthetic corpus, whose command files and data the tests of the
// routines that read them take as input.

#include <filesystem>
#include <string>
#include <string_view>

namespace barracuda::differential {

// The text of the corpus file at name, relative to the corpus.
std::string corpus_file(const std::filesystem::path& name);

// The heading of inner.nst as the reference writes it on the corpus's outer
// case (NESTOUT for NGRID 'inner'), and its first spectrum's code, which is
// all BCFILE reads of it. The corpus does not keep the file.
std::string_view inner_nest();

}  // namespace barracuda::differential
