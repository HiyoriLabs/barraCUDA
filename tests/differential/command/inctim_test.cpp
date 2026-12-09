// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INCTIM against the reference: command files read item by item as times
// in each coding, as values and as naam=value for the right and a wrong
// name, quoted and not, with empty items, repetitions, a wrong month name,
// the ends of commands and lines and the end of the file, for each kont and
// with the default equal to the first time or not; and from each kind of
// item waiting at the first call. Every item that stands for a time reads in
// its coding: SWAN leaves the time of an unreadable one undefined.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/inctim.hpp"
#include "scenario.hpp"

extern "C" void inctim_(const int* ioptim, const char* naam, double* rv, const char* kont,
                        const double* rsta, std::size_t naam_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Inctim : public differential::command::ScenarioTest {
protected:
    // Calls INCTIM (ioptim, 'TBEG', RV, kont, rsta) until the end of the
    // file, with RV 99 at first, using each item it leaves and starting a
    // new line at the end of one.
    static Scenario reading(std::string input, int ioptim, const std::string& kont, double rsta,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [ioptim, kont, rsta](Outputs& out) {
                        double rv = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inctim_(&ioptim, "TBEG", &rv, kont.data(), &rsta, 4, kont.size());
                            out.add("RV", rv);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [ioptim, kont, rsta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        double rv = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inctim(m, io, ioptim, "TBEG", rv, kont, rsta);
                            out.add("RV", rv);
                            if (after_call(out, m)) {
                                break;
                            }
                            advance(m);
                        }
                    }};
    }

    static constexpr double kStart = 99.;

private:
    static constexpr int kMaxCalls = 24;

    // Whether to stop reading, at the end of the file.
    static bool after_call(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        out.add("REFDAY", m.ocpcomm1.refday);
        return m.ocpcomm1.eltype == "EOF";
    }

    // Uses the item INCTIM left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Inctim, MatchesReference) {
    // A repetition count stays at the front of the item INCTIM reads (2*X
    // reads as 2X), so each repeated time reads in its coding with it.
    const std::pair<int, std::string> inputs[] = {
        {1,
         "19870530.153000 19870530.153001 TBEG=20000229.235959 tbeg = 19870531 ,, "
         "19000101.000000; 21001231.235959 / XX=19991231.235959 2*0000101.120000 3*, "
         "'19870530.153000' 1987053\n\n19870530.153000 &\n 19870601.000000 ! comment\nTBEG=\n"},
        {2,
         "'30-May-87 15:30:00' '30-may-87 15:30:01' 30-Jun-87 TBEG='01-JAN-29 00:00:00' "
         "'30-Mai-87 15:30:00' ,, XX=31-Dec-30 2*'29-Feb-00 12:00:00' 3*,\n"},
        {3,
         "'05/30/87 15:30:00' '12/31/29 23:59:59' TBEG='01/01/30 00:00:00' 05/30/87 ,, "
         "XX='05/30/87'\n"},
        {4, "15:30:00 23:59:59 TBEG=00:00:00 ,, 153000 XX=12:00:00 '07:08:09' 2*0:01:02\n"},
        {5, "'87/05/30 15:30:00' TBEG='29/12/31 23:59:59' '30/01/01' ; '87/05/31'\n"},
        {6,
         "8705301530 2902282359 TBEG=3001010000 ,, 87053015 XX=8705301530 2*8705301530 3*, "
         "'8705301530' 8705301530.5\n"},
    };
    const char* konts[] = {"REQ", "UNC", "STA", "RQI", "REP", "NSKP"};
    // The default either differs from every time read or equals the first,
    // 15:30:00 on the reference day.
    const std::pair<double, const char*> defaults[] = {{-1., "-1"}, {55800., "55800"}};
    for (const auto& [ioptim, input] : inputs) {
        for (const char* kont : konts) {
            for (const auto& [rsta, label] : defaults) {
                const auto setup = [](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = 10;
                };
                expect_same(reading(input, ioptim, kont, rsta, setup),
                            describe("INCTIM (", ioptim, ", 'TBEG', RV, '", kont, "', ", label,
                                     ") with ITEST 10"));
            }
        }
        const auto quiet = [](model::Modules& m) { m.ocpcomm1.karnr = 0; };
        expect_same(reading(input, ioptim, "REQ", -1., quiet),
                    describe("INCTIM (", ioptim, ", 'TBEG', RV, 'REQ', -1)"));
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, ioptim, "STA", -1., traced),
                    describe("INCTIM (", ioptim, ", 'TBEG', RV, 'STA', -1) with ITRACE 1"));
    }

    // Each kind of item waiting at the first call.
    struct Start {
        const char* eltype;
        const char* eltext;
    };
    const Start starts[] = {{"KEY", "TBEG"},        {"KEY", "XX"},          {"EOR", ""},
                            {"INT", "8705301530"},  {"REAL", "8705301530"}, {"CHAR", "8705301530"},
                            {"OTHR", "8705301530"}, {"EMPT", ""},           {"EOF", ""},
                            {"ERR", "87x"},         {"XYZ", "8705301530"}};
    for (const Start& start : starts) {
        for (const char* kont : {"REQ", "REP", "NSKP"}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.eltext = start.eltext;
                m.ocpcomm1.lencst = static_cast<int>(std::string_view(start.eltext).size());
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = 10;
            };
            expect_same(reading("2902282359\n", 6, kont, -1., setup),
                        describe("INCTIM (6, 'TBEG', RV, '", kont, "', -1) from ELTYPE '",
                                 start.eltype, "', ELTEXT '", start.eltext, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
