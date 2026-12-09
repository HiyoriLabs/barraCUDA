// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// LSPLIT against the reference: lines of items separated by blanks, tabs and
// commas, empty items, quoted strings (empty, unterminated, after a leading
// blank, and a leading quote, which does not start one), items longer than
// DATITM's strings, an unterminated last item, and one item too many, also
// on a line with trailing blanks, which the message leaves out, each
// with the test output off and at every level. SWAN stores past the end of
// DATITM once an item beyond NUMITM ends, so in the tests the extra item
// runs to the end of the line.

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "command/lsplit.hpp"
#include "scenario.hpp"

extern "C" void lsplit_(const char* reline, char* datitm, const int* numitm, std::size_t reline_len,
                        std::size_t datitm_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Lsplit : public differential::command::ScenarioTest {
protected:
    struct Line {
        std::string reline;
        int numitm = 5;
    };

    // Splits each line into strings of len characters, which start as '#'.
    void splitting(const std::vector<Line>& lines, int len, int itest) {
        const auto add_items = [len](Outputs& out, const std::vector<char>& datitm) {
            for (std::size_t at = 0; at < datitm.size(); at += static_cast<std::size_t>(len)) {
                out.add("DATITM",
                        std::string_view(datitm.data() + at, static_cast<std::size_t>(len)));
            }
        };
        expect_same(
            {.setup = [itest](model::Modules& m) { m.ocpcomm4.itest = itest; },
             .swan =
                 [&lines, len, &add_items](Outputs& out) {
                     for (const Line& line : lines) {
                         std::vector<char> datitm(static_cast<std::size_t>(line.numitm * len), '#');
                         lsplit_(line.reline.data(), datitm.data(), &line.numitm,
                                 line.reline.size(), static_cast<std::size_t>(len));
                         add_items(out, datitm);
                     }
                 },
             .port =
                 [&lines, len, &add_items](model::Modules& m, fortran::Io& io, Outputs& out) {
                     for (const Line& line : lines) {
                         std::vector<char> datitm(static_cast<std::size_t>(line.numitm * len), '#');
                         std::vector<std::span<char>> items;
                         for (std::size_t at = 0; at < datitm.size();
                              at += static_cast<std::size_t>(len)) {
                             items.emplace_back(datitm.data() + at, static_cast<std::size_t>(len));
                         }
                         lsplit(m, io, line.reline, items);
                         add_items(out, datitm);
                     }
                 }},
            describe("LSPLIT into strings of ", len, " with ITEST ", itest));
    }
};

std::string padded(std::string text) {
    text.resize(80, ' ');
    return text;
}

TEST_F(Lsplit, MatchesReference) {
    const std::vector<Line> lines = {
        {padded("19870530.153000 1.5 2.0 270. 0.1")},
        {padded("1.5,2.0,,3")},
        {padded("a , b ,, c")},
        {padded("a\tb\t\tc\t")},
        {padded(" 'hello world' 2.0 'x'")},
        {padded("'hello world' 2.0")},
        {padded(" '' x ''")},
        {padded(",a,b")},
        {padded(",,")},
        {padded(" 'ab',c 'd'e")},
        {padded("ab'cd ef")},
        {padded("a234567890123456789012345 b")},
        {padded(" 'a23456789012345678901234' b")},
        {padded("")},
        {"abc"},
        {"a b"},
        {" 'abc"},
        {""},
        {"a b c d e f"},
        {"a,b,c,d,e,f"},
        {"a b c d e 'f g"},
        {padded("a b c d e 'f g")},
        {"a b", 1},
        {"a,,b c", 3},
    };
    for (const int itest : {0, 130, 150, 250}) {
        splitting(lines, 18, itest);
    }
    for (const int len : {1, 4, 30}) {
        splitting(lines, len, 0);
    }
}

}  // namespace
}  // namespace barracuda::swan
