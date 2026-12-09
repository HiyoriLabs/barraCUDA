// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TABHED against the reference: the heading of printed output, with titles
// empty, short and filling their fields, and program names of any length.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "output/writers.hpp"
#include "support/modules_bridge.hpp"

extern "C" void tabhed_(const char* prognm, const int* lpr, std::size_t prognm_len);

namespace barracuda::swan {
namespace {

struct Heading {
    std::string_view prognm;
    std::string_view projt1;
    std::string_view projt2;
    std::string_view projt3;
    std::string_view inst;
    std::string_view projid;
    std::string_view projnr;
    std::string_view vertxt;
};

TEST(Tabhed, MatchesReference) {
    const std::string full(80, 'T');
    const std::vector<Heading> headings = {
        {"SWAN", "", "", "", "", "", "", ""},
        {"SWAN", "Haringvliet: stationary run", "with currents", "",
         "Delft University of Technology", "HRINGVLT", "001", "41.51"},
        {"SWAN-NEST", full, full, full, full, full, full, full},
        {"", "a", "b", "c", "d", "e", "f", "g"},
    };
    for (std::size_t icase = 0; icase < headings.size(); ++icase) {
        const Heading& h = headings[icase];
        model::Modules m{};
        auto& c2 = m.ocpcomm2;
        c2.projt1 = h.projt1;
        c2.projt2 = h.projt2;
        c2.projt3 = h.projt3;
        c2.inst = h.inst;
        c2.projid = h.projid;
        c2.projnr = h.projnr;
        c2.vertxt = h.vertxt;

        const std::string prognm(h.prognm);
        const int lpr = 31;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                tabhed_(prognm.data(), &lpr, prognm.size());
                differential::load(after);
            },
            [&](fortran::Io& io) { tabhed(m, io, prognm, lpr); },
            [&] { return testing::joined(differential::differences(m, after)); });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_TRUE(written.files.contains("fort.31")) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
