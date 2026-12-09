// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TXPBLA against the reference: empty and blank texts, blanks and tabs on
// either side or inside, single characters, bytes above 127, and random texts
// over that alphabet.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "grid/txpbla.hpp"

extern "C" void txpbla_(const char* text, int* if_, int* il, std::size_t text_len);

namespace barracuda::swan {
namespace {

TEST(Txpbla, MatchesReference) {
    std::vector<std::string> texts = {"",           " ",         "\t",          "  \t \t ",
                                      "x",          " x",        "x ",          "\tx\t",
                                      "ab cd",      " a\tb ",    "\t\t a \t\t", "\xa0",
                                      " \xff \x80", "\x09\x0a ", "\x0b\x0c\r"};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::string alphabet = std::string(" \tqZ7(\xe9\n") + '\0';
    std::uniform_int_distribution<std::size_t> length(0, 40);
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    for (int n = 0; n < 200; ++n) {
        std::string text(length(rng), ' ');
        for (char& c : text) {
            c = alphabet[pick(rng)];
        }
        texts.push_back(text);
    }

    for (const std::string& text : texts) {
        int port_if = -7;
        int port_il = -7;
        txpbla(text, port_if, port_il);
        int ref_if = -7;
        int ref_il = -7;
        txpbla_(text.data(), &ref_if, &ref_il, text.size());
        EXPECT_EQ(port_if, ref_if) << "text '" << text << "'";
        EXPECT_EQ(port_il, ref_il) << "text '" << text << "'";
    }
}

}  // namespace
}  // namespace barracuda::swan
