// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// COPYCH against the reference: strings copied into one or more integers
// and back, shorter and longer than the integers hold, with characters above
// 127, control characters and blanks, overflow that is blank and that is
// not, with and without an earlier 802, a first character code above 127
// coming back, lengths of 0, 360 and above 360, another MOVE, and each with the
// test output off and on. SWAN writes STRING(1:80) for a length above 360,
// so those strings have at least 80 characters.

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "command/copych.hpp"
#include "scenario.hpp"

extern "C" void copych_(char* string, const char* move, int* iarray, int* lenarr, int* ierr,
                        std::size_t string_len, std::size_t move_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Copych : public differential::command::ScenarioTest {
protected:
    struct Call {
        std::string string;
        char move = 'T';
        std::vector<int> iarray;
        int lenarr = 1;
        int ierr = 0;
    };

    void copying(const std::vector<Call>& calls, int itest) {
        const auto add = [](Outputs& out, const std::string& string, const std::vector<int>& iarray,
                            int lenarr, int ierr) {
            out.add("STRING", std::string_view(string));
            for (const int value : iarray) {
                out.add("IARRAY", value);
            }
            out.add("LENARR", lenarr);
            out.add("IERR", ierr);
        };
        expect_same({.setup = [itest](model::Modules& m) { m.ocpcomm4.itest = itest; },
                     .swan =
                         [&calls, &add](Outputs& out) {
                             for (Call call : calls) {
                                 copych_(call.string.data(), &call.move, call.iarray.data(),
                                         &call.lenarr, &call.ierr, call.string.size(), 1);
                                 add(out, call.string, call.iarray, call.lenarr, call.ierr);
                             }
                         },
                     .port =
                         [&calls, &add](model::Modules& m, fortran::Io& io, Outputs& out) {
                             for (Call call : calls) {
                                 copych(m, io, call.string, call.move, call.iarray, call.lenarr,
                                        call.ierr);
                                 add(out, call.string, call.iarray, call.lenarr, call.ierr);
                             }
                         }},
                    describe("COPYCH with ITEST ", itest));
    }
};

// Four characters as COPYCH packs them.
constexpr int pack(std::string_view four) {
    int value = 0;
    for (const char c : four) {
        value = 128 * value + static_cast<unsigned char>(c);
    }
    return value;
}

TEST_F(Copych, MatchesReference) {
    const std::string long_string =
        "0123456789abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?";
    std::vector<int> long_array(400, 0);
    for (std::size_t i = 0; i < long_array.size(); ++i) {
        long_array[i] = pack("ab c") + static_cast<int>(i);
    }
    const std::vector<Call> calls = {
        {.string = "ABCD", .iarray = {-1}},
        {.string = "AB", .iarray = {-1, -1}, .lenarr = 2},
        {.string = "", .iarray = {-1}},
        {.string = "SPEC1D", .iarray = {-1}},
        {.string = "SPEC1D", .iarray = {-1, -1, -1}, .lenarr = 3, .ierr = 5},
        {.string = "A\xE9"
                   "B\x80",
         .iarray = {-1}},
        {.string = std::string("\x7F\x01\x00 ", 4), .iarray = {-1}, .ierr = 802},
        {.string = long_string, .iarray = long_array, .lenarr = 360},
        {.string = long_string, .iarray = long_array, .lenarr = 361},
        {.string = "xyz", .iarray = {-1}, .lenarr = 0},
        {.string = "ABCD", .move = 'F', .iarray = {pack("ABCD")}},
        {.string = "ABCD", .move = 'F', .iarray = {pack("AB  ")}},
        {.string = "AB", .move = 'F', .iarray = {pack("AB  ")}},
        {.string = "AB", .move = 'F', .iarray = {pack("ABCD")}},
        {.string = "AB", .move = 'F', .iarray = {pack("ABCD")}, .ierr = 802},
        {.string = "AB",
         .move = 'F',
         .iarray = {pack("A  D"), pack("EFGH")},
         .lenarr = 2,
         .ierr = 7},
        {.string = "ABCDEFG", .move = 'F', .iarray = {pack("abcd"), pack("ef")}, .lenarr = 2},
        {.string = "ABCDEFGHIJ", .move = 'F', .iarray = {pack("abcd"), pack("efgh")}, .lenarr = 2},
        {.string = "ABCD",
         .move = 'F',
         .iarray = {200 * 128 * 128 * 128 + pack(std::string_view("\0xyz", 4))}},
        {.string = "ABCD", .move = 'F', .iarray = {255 * 128 * 128 * 128 + 127}},
        {.string = "ABCD", .move = 'F', .iarray = {0}},
        {.string = "ABC", .move = 'F', .iarray = {pack(std::string_view("AB\0 ", 4))}},
        {.string = "ABC", .move = 'F', .iarray = {pack("ABC\1")}},
        {.string = "xyz", .move = 'F', .iarray = {pack("abcd")}, .lenarr = 0},
        {.string = long_string, .move = 'F', .iarray = long_array, .lenarr = 361},
        {.string = long_string + long_string, .move = 'F', .iarray = long_array, .lenarr = 6},
        {.string = "ABCD", .move = 'X', .iarray = {pack("abcd")}},
        {.string = "ABCD", .move = 't', .iarray = {pack("abcd")}, .ierr = 3},
        {.string = "ABCD", .move = ' ', .iarray = {pack("abcd"), 0, 0, 0, 0, 0, 0}, .lenarr = 7},
    };
    for (const int itest : {0, 50, 230}) {
        copying(calls, itest);
    }
}

}  // namespace
}  // namespace barracuda::swan
