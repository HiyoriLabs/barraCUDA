// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// LEESEL against the reference: command files read item by item until the
// end of the file, covering keywords, integers, reals with exponents and
// overflow, quoted strings, empty items, the ends of commands, comments,
// continuation lines, repetition counts, other items, long lines and the end
// of the file, with LEESEL's test output and the trace.

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "command/leesel.hpp"
#include "scenario.hpp"

extern "C" void leesel_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Leesel : public differential::command::ScenarioTest {};

constexpr int kMaxCalls = 60;

// Whether to stop reading, after the end of the file. At the end of a line,
// the next item comes from a new line, as NWLINE arranges in SWAN.
bool after_item(Outputs& out, const model::Modules& m, bool& next_line) {
    add_item(out, m);
    next_line = m.ocpcomm1.eltype == "EOR" && m.ocpcomm1.karnr > model::Ocpcomm1::lineln;
    return m.ocpcomm1.eltype == "EOF";
}

TEST_F(Leesel, MatchesReference) {
    const std::string inputs[] = {
        // Keywords.
        "COMPUTE STAT\n",
        "compute Stationary\n",
        "Comp_ute A-B.C_D x1.5 VERYLONGKEYWORD12345\n",
        "KEY=5 K2: 6 K3 = 7 K4 :8 K5==9\n",
        // Numbers.
        "1 -12 +7 007 0\n",
        "1.5 .5 5. -.25 +.75 -0 -0.0\n",
        "1E5 1e-2 1d+2 1D3 2^3 1.5e2 -.25e-3 7e0\n",
        "3.14159265358979323846 0.1 0.30000000000000004 123.456e-7\n",
        "1e400 1e-400 -1e308 4.9e-324 2.2250738585072014e-308\n",
        "2147483647 2147483648 -2147483648 4294967296 12345678901234567890\n",
        "1e2147483647 1e4294967296 1e-2147483648 1.5e99999999999\n",
        "1.5.3 1+ 1e 1e+ 1.5e2x 12abc + - . +. -e5 .e5\n",
        "1,2,,3 , 4\n",
        "1\t2\t\t3\n",
        // Strings.
        "'abc' 'it''s' '' ''''\n",
        "'a b' , 'c',,'d'\n",
        "'unterminated string\n",
        "'a'b 'x'\t,y\n",
        "'tab\tinside' 'lower case'\n",
        // Ends of commands, comments and continuation lines.
        "a;b/c ; d\n",
        "a ! the rest is a comment\nb\n",
        "a $ comment $ b $ unclosed comment\nc\n",
        "$ whole line comment $\nd\n",
        "(a) (1, 2)\n",
        "a &\n b _\n c\n",
        "a _ b\nc\n",
        "COMPUTE &\n",
        // Repetition counts.
        "3*5 2*'x' 2*KEY 3*, 2*1.5\n",
        "0*5 -2*5 1.5*2 2*3*4\n",
        "2*\n4\n",
        "4 * 5\n",
        "3*! comment\n",
        // Other items.
        "#!x\n@ * ? a=b =c\n",
        "x=1;y=2\n",
        // Lines and files.
        "\n\n   \n\t\nEND\n",
        "",
        "last line without newline",
        "ab\r\ncd\r\n",
        std::string(185, 'K') + "\n",
        "'" + std::string(178, 's') + "'\n",
        "'" + std::string(177, 's') + "'\n",
        std::string(175, ' ') + "12345678\n",
        "$" + std::string(178, ' ') + "$\nz\n",
        "$" + std::string(177, ' ') + "$\nz\n",
    };
    const std::pair<int, int> tests[] = {{0, 0}, {120, 0}, {330, 1}};
    for (const std::string& input : inputs) {
        for (const std::pair<int, int>& levels : tests) {
            const auto setup = [levels](model::Modules& m) {
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = levels.first;
                m.ocpcomm4.itrace = levels.second;
            };
            expect_same(
                {.input = input,
                 .setup = setup,
                 .swan =
                     [](Outputs& out) {
                         bool next_line = false;
                         for (int call = 0; call < kMaxCalls; ++call) {
                             if (next_line) {
                                 change_reference([](model::Modules& s) { s.ocpcomm1.karnr = 0; });
                             }
                             leesel_();
                             if (after_item(out, reference_state(), next_line)) {
                                 break;
                             }
                         }
                     },
                 .port =
                     [](model::Modules& m, fortran::Io& io, Outputs& out) {
                         bool next_line = false;
                         for (int call = 0; call < kMaxCalls; ++call) {
                             if (next_line) {
                                 m.ocpcomm1.karnr = 0;
                             }
                             leesel(m, io);
                             if (after_item(out, m, next_line)) {
                                 break;
                             }
                         }
                     }},
                describe("LEESEL with ITEST ", levels.first, ", ITRACE ", levels.second));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
