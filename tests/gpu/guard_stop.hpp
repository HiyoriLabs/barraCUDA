#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The cases on which SWBIDW's guard stops a device's sweep, for the tests of
// the stop in conformance_test.cpp and bcuda_test.cpp. Their lowest frequency's
// period is 12 s exactly in float, 2 PI / (2 PI * 0.0833333358), below a
// peak of 14 s, so that SWBIDW meets its tables' last period at the first
// point with waves, which SPREDT's first estimate gives them, where SWAN reads
// outside the tables and a device stops after the guard's message.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace barracuda::test {

// The guard's message, as PRINT has it.
inline constexpr std::string_view kSwbidwStop =
    " ** Terminating error: SWBIDW reads outside its tables at a bottom slope of 0.5 or a "
    "peak period of 12 s\n";

// Stages in dir, a new directory, a tiny basin whose points are all test
// points at TEST 5, which the split sweep's writers run, or, if mesh, the
// corpus case unstructured/dewit with those frequencies and peak.
inline void stage_guard_stop(const std::filesystem::path& dir, bool mesh) {
    namespace fs = std::filesystem;
    const fs::path corpus(BARRACUDA_CORPUS_DIR);
    if (mesh) {
        fs::create_directories(dir.parent_path());
        fs::copy(corpus / "unstructured/dewit", dir, fs::copy_options::recursive);
        std::ifstream file(dir / "INPUT", std::ios::binary);
        std::string input{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        file.close();
        for (const auto& [from, to] :
             {std::pair<std::string_view, std::string_view>{"CIRCLE 36 0.05 1.0 24",
                                                            "CIRCLE 36 0.0833333358 1.0 24"},
              std::pair<std::string_view, std::string_view>{"PAR 1.0 6.", "PAR 1.0 14."}}) {
            const std::size_t at = input.find(from);
            if (at == std::string::npos) {
                ADD_FAILURE() << "unstructured/dewit has no " << from;
                return;
            }
            input.replace(at, from.size(), to);
        }
        std::ofstream(dir / "INPUT", std::ios::binary) << input;
        return;
    }
    fs::create_directories(dir);
    fs::copy_file(corpus / "outputs/test-levels-regular/tiny.bot", dir / "tiny.bot");
    std::ofstream(dir / "INPUT", std::ios::binary)
        << "PROJECT 'BCU' 'STOP'\n"
           "SET LEVEL 0.0\n"
           "MODE STATIONARY TWODIMENSIONAL\n"
           "COORDINATES CARTESIAN\n"
           "CGRID REGULAR 0. 0. 0. 800. 600. 4 3 CIRCLE 24 0.0833333358 1.0 24\n"
           "INPGRID BOTTOM REGULAR 0. 0. 0. 4 3 200. 200.\n"
           "READINP BOTTOM 1.0 'tiny.bot' 3 0 FREE\n"
           "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
           "BOUNDSPEC SEGMENT IJ 0 0 0 3 CONSTANT PAR 1.0 14.0 0.0 25.0\n"
           "OFF QUAD\n"
           "OFF WCAP\n"
           "TRIAD DCTA BIPHASE DEWIT\n"
           "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 1\n"
           "TEST 5,0 POINTS IJ 0 0 1 0 2 0 3 0 4 0 0 1 1 1 2 1 3 1 4 1 &\n"
           "0 2 1 2 2 2 3 2 4 2 0 3 1 3 2 3 3 3 4 3\n"
           "COMPUTE\n"
           "STOP\n";
}

}  // namespace barracuda::test
