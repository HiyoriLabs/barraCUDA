// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FOR against the reference: sequences of calls that open new, old, unknown
// and scratch files, formatted and unformatted, on free unit numbers and on
// given ones; that find the file or the unit open already, under the same
// name or another; that fail for a missing or an existing file, a directory
// path that does not exist, a unit number out of range or no file name; with
// each iostat that chooses the messages, FOR's test output and the trace.
// After each call that opens a formatted file, MSGERR writes a line to it,
// which shows where it went.
//
// Not covered: a scratch unit given again, whose name SWAN compares while it
// is undefined; and a file open already on another unit than the one given,
// which the reference's runtime, lacking the options a main program passes
// it, refuses to connect where SWAN connects it.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "scenario.hpp"

extern "C" void for_(int* iunit, char* ddname, const char* sf, int* iostat, std::size_t ddname_len,
                     std::size_t sf_len);
extern "C" void msgerr_(const int* lev, const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

using Ddname = fortran::Character<model::Ocpcomm2::lenfnm>;

// One call of FOR, and whether a line is to be written to the formatted
// file it opens.
struct Call {
    int iunit;
    std::string_view ddname;
    std::string_view sf;
    int iostat;
    bool probe = false;
};

class For : public differential::command::ScenarioTest {
protected:
    // Makes the calls in turn, in a directory that holds old.txt and the
    // directory sub, with FOR's settings from OCPINI and the changes setup
    // makes.
    static Scenario calling(const std::vector<Call>& calls,
                            std::function<void(model::Modules&)> setup) {
        return {.setup =
                    [setup = std::move(setup)](model::Modules& m) {
                        m.ocpcomm4.iunmin = 0;
                        m.ocpcomm4.iunmax = 99999;
                        m.ocpcomm4.funlo = 21;
                        m.ocpcomm4.funhi = 99999;
                        m.ocpcomm2.dirch1 = "\\";
                        m.ocpcomm2.dirch2 = "/";
                        // Scratch files go to the scenario's directory.
                        (void)::setenv("TMPDIR", ".", 1);
                        // libgfortran words a failed OPEN's message with
                        // strerror_l in the user's locale, whose newlocale
                        // can leave errno, and so IOSTAT, at ENOENT. The C
                        // locale keeps the error of open(2), which
                        // fortran::Io reports.
                        (void)::setenv("LC_ALL", "C", 1);
                        std::ofstream("old.txt") << "old line\n";
                        std::filesystem::create_directory("sub");
                        if (setup) {
                            setup(m);
                        }
                    },
                .swan =
                    [calls](Outputs& out) {
                        for (const Call& call : calls) {
                            int iunit = call.iunit;
                            Ddname ddname;
                            ddname = call.ddname;
                            int iostat = call.iostat;
                            ::for_(&iunit, ddname.span().data(), call.sf.data(), &iostat,
                                   ddname.view().size(), call.sf.size());
                            record(out, iunit, ddname, iostat, reference_state().ocpcomm4.hiopen);
                            if (call.probe && iunit > 0) {
                                change_reference(
                                    [iunit](model::Modules& m) { m.ocpcomm4.printf = iunit; });
                                const int lev = 1;
                                msgerr_(&lev, kProbe.data(), kProbe.size());
                                change_reference(
                                    [](model::Modules& m) { m.ocpcomm4.printf = kPrintf; });
                            }
                        }
                    },
                .port =
                    [calls](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (const Call& call : calls) {
                            int iunit = call.iunit;
                            Ddname ddname;
                            ddname = call.ddname;
                            int iostat = call.iostat;
                            for_(m, io, iunit, ddname, call.sf, iostat);
                            record(out, iunit, ddname, iostat, m.ocpcomm4.hiopen);
                            if (call.probe && iunit > 0) {
                                m.ocpcomm4.printf = iunit;
                                msgerr(m, io, 1, kProbe);
                                m.ocpcomm4.printf = kPrintf;
                            }
                        }
                    }};
    }

private:
    static constexpr int kPrintf = 16;
    static constexpr std::string_view kProbe = "written to the file FOR opened";

    static void record(Outputs& out, int iunit, const Ddname& ddname, int iostat, int hiopen) {
        out.add("IUNIT", iunit);
        out.add("DDNAME", ddname);
        out.add("IOSTAT", iostat);
        out.add("HIOPEN", hiopen);
    }
};

TEST_F(For, MatchesReference) {
    struct Sequence {
        const char* what;
        std::vector<Call> calls;
        std::function<void(model::Modules&)> setup;
    };
    std::vector<Sequence> sequences = {
        {"a new file, the same file again and unknown files",
         {{0, "new.txt", "NF", 0, true},
          {0, "new.txt", "NF", 0},
          {0, "new.txt", "UU", -1},
          {0, "unknown.txt", "UU", 0},
          {0, "old.txt", "UF", 0, true}},
         {}},
        {"old files that exist or not",
         {{0, "old.txt", "OF", 0, true},
          {0, "missing.txt", "OF", 0},
          {0, "missing.txt", "OU", -1},
          {0, "missing.txt", "OF", -2},
          {0, "sub", "OF", 0}},
         {}},
        {"new files that exist",
         {{0, "old.txt", "NF", 0},
          {0, "old.txt", "NU", -1},
          {0, "old.txt", "NF", -2},
          {0, "new.txt", "NF", 0, true}},
         {}},
        {"the free unit numbers running out",
         {{0, "a.txt", "UF", 0, true},
          {0, "b.txt", "UF", 0},
          {0, "c.txt", "UF", 0, true},
          {0, "d.txt", "UF", 0},
          {0, "e.txt", "UF", 0, true},
          {0, "f.txt", "UF", -1},
          {0, "g.txt", "UF", -2, true}},
         [](model::Modules& m) {
             m.ocpcomm4.funlo = 409;
             m.ocpcomm4.funhi = 419;
         }},
        {"a given unit, reopened with other names",
         {{40, "u40.txt", "UF", 0, true},
          {40, "u40.txt", "UF", 0},
          {40, "u40.txt", "UF", -1},
          {40, "v40.txt", "UF", 0, true},
          {40, "w40.txt", "UF", -1, true},
          {40, "x40.txt", "UF", -2, true},
          {40, "missing.txt", "OF", 0},
          {40, "missing.txt", "OF", 0},
          {0, "new.txt", "NF", 0}},
         {}},
        {"given units without a name",
         {{41, "", "UF", 0, true},
          {41, "", "UU", 0},
          {41, "", "NU", 0},
          {42, "", "SF", 0, true},
          {43, "", "SU", -1},
          {44, "", "OF", 0}},
         {}},
        {"given units with a missing file",
         {{45, "missing.txt", "OF", 0},
          {45, "missing.txt", "OU", -1},
          {45, "missing.txt", "OF", -2},
          {45, "old.txt", "OF", 0, true},
          {99999, "new.txt", "NF", 0, true}},
         {}},
        {"directory separators",
         {{0, ".\\sep.txt", "NF", 0, true},
          {0, ".\\sep.txt", "NF", 0},
          {0, "nodir\\x.txt", "OF", 0},
          {46, "nodir\\y.txt", "UF", 0},
          {47, ".\\sep2.txt", "NF", 0, true}},
         {}},
        {"PRINT, the error file and standard output open already",
         {{0, "", "OF", 0},
          {0, "fort.16", "OF", 0},
          {16, "fort.16", "UF", 0},
          {16, "fort.16", "UF", -1},
          {0, "Errfile", "OF", 0},
          {6, "out6.txt", "UF", 0, true}},
         {}},
    };
    for (const int iostat : {0, -1, -2}) {
        sequences.push_back({"units out of range and no file name",
                             {{0, "", "OF", iostat},
                              {0, "", "SF", iostat},
                              {-1, "q.txt", "OF", iostat},
                              {100000, "q.txt", "OF", iostat},
                              {0, "q.txt", "UF", iostat, true}},
                             {}});
    }
    for (const Sequence& sequence : sequences) {
        for (const int itest : {0, 30, 80}) {
            const auto setup = [&sequence, itest](model::Modules& m) {
                m.ocpcomm4.itest = itest;
                if (sequence.setup) {
                    sequence.setup(m);
                }
            };
            expect_same(calling(sequence.calls, setup),
                        describe(sequence.what, " with ITEST ", itest));
        }
    }
    const auto traced = [](model::Modules& m) { m.ocpcomm4.itrace = 1; };
    expect_same(calling({{0, "new.txt", "NF", 0}, {0, "new.txt", "NF", 0}}, traced),
                "a new file twice with ITRACE 1");
}

}  // namespace
}  // namespace barracuda::swan
