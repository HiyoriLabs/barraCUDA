// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SVARTP against the reference, called on a command that NWLINE has started
// until it gives the default: every output quantity's keyword in one command,
// words that only start with one, lower case, the old names PPER, RPER, DTM,
// FWID and OUT, unknown keywords, the default ZZZZ written out, at the end of
// the command, at the end of the file and in place of a number or a string,
// and with trace and test output.

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/nwline.hpp"
#include "command/svartp.hpp"
#include "scenario.hpp"
#include "session.hpp"

extern "C" void svartp_(int* ivtype);

extern "C" void nwline_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::Outputs;
using differential::command::reference_state;

class Svartp : public differential::command::SessionTest {
protected:
    // Calls SVARTP until it gives 999, recording IVTYPE and the item.
    void expect_reads(std::string input, std::string_view what,
                      std::function<void(model::Modules&)> setup = {}) {
        expect_same({.input = std::move(input),
                     .setup = std::move(setup),
                     .swan =
                         [](Outputs& out) {
                             nwline_();
                             for (int call = 0; call < kMaxCalls; ++call) {
                                 int ivtype = -1;
                                 svartp_(&ivtype);
                                 out.add("IVTYPE", ivtype);
                                 add_item(out, reference_state());
                                 if (ivtype == kDefault) {
                                     break;
                                 }
                             }
                         },
                     .port =
                         [](model::Modules& m, fortran::Io& io, Outputs& out) {
                             nwline(m, io);
                             for (int call = 0; call < kMaxCalls; ++call) {
                                 int ivtype = -1;
                                 svartp(m, io, ivtype);
                                 out.add("IVTYPE", ivtype);
                                 add_item(out, m);
                                 if (ivtype == kDefault) {
                                     break;
                                 }
                             }
                         }},
                    what);
    }

private:
    static constexpr int kMaxCalls = 400;
    static constexpr int kDefault = 999;
};

TEST_F(Svartp, EveryQuantity) {
    // OVKEYW as SWINIT sets it, one keyword a line.
    const std::string keywords = initial([](const model::Modules& m) {
        std::string text;
        for (int ivt = 1; ivt <= model::Swcomm1::nmovar; ++ivt) {
            text += std::string(m.swcomm1.ovkeyw(ivt).trimmed()) + "\n";
        }
        return text;
    });
    ASSERT_FALSE(keywords.empty());
    std::string command;
    std::string line;
    int on_line = 0;
    for (const char c : keywords) {
        if (c != '\n') {
            line += c;
            continue;
        }
        if (!line.empty()) {
            command += line + " ";
            if (++on_line == 8) {
                command += "&\n";
                on_line = 0;
            }
        }
        line.clear();
    }
    expect_reads(command + "\n", "every OVKEYW keyword, then the end of the command");
}

TEST_F(Svartp, Words) {
    expect_reads("HSIGN DIRECTION TMM10 TM02X DEPTHS XP YPOS WIND\n", "longer words");
    expect_reads("hsign dir tm01 Depth\n", "lower case");
    expect_reads("PPER RPER DTM FWID OUT\n", "old names");
    expect_reads("PPERIOD RPERX DTMEAN FWIDTH OUTPUT\n", "old names, longer");
    expect_reads("ZZZZ HS\n", "ZZZZ written out");
    expect_reads("ZZZZZZ\n", "ZZZZ, longer");
}

TEST_F(Svartp, Unknown) {
    expect_reads("QQQ HS ABCDEFGHIJ DIR\n", "unknown keywords between known ones");
    expect_reads("HS 3.5 DIR\n", "a number");
    expect_reads("HS 'DIR' TM01\n", "a string");
    expect_reads("HS , DIR\n", "an empty item");
    expect_reads("", "an empty file");
    expect_reads("HS", "the end of the file after a keyword");
}

TEST_F(Svartp, TraceAndTest) {
    const auto traced = [](model::Modules& m) {
        m.ocpcomm4.itrace = 3;
        m.ocpcomm4.ltrace = true;
        m.ocpcomm4.itest = 10;
    };
    expect_reads("HS QQQ DIR PPER\n", "with trace and test output", traced);
}

}  // namespace
}  // namespace barracuda::swan
