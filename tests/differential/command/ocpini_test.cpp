// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// OCPINI against the reference, on a fixed clock: without an initialisation
// file, which it writes; with files of each version, which it reads and
// rewrites when older than 4; with a wrong version, an unreadable or short
// file, and one it cannot open (a directory); a print file name that is
// blank or cannot be opened; a test file of its own, also blank; a screen
// file, also when 'screen' is a directory; each time coding option; with
// and without the command file, also missing; as master and not; and in a
// parallel run: the processor speeds, also of processors 10 and 12, and
// speeds in an older file, which it ignores; the print and test file names
// of the process, also a blank test file name; a print file name without a
// blank; an older file rewritten with the speeds; a run that has already
// met a terminating error; and SWSYNC traced.

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "command/clock.hpp"
#include "command/ocpini.hpp"
#include "reference_clock.hpp"
#include "scenario.hpp"

extern "C" void ocpini_(const char* inifil, const int* lread, int* inerr, std::size_t inifil_len);

namespace barracuda::swan {
namespace {

using differential::command::FixedClock;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::set_reference_time;

constexpr LocalTime kTime = {2024, 5, 17, 9, 3, 7, 250};

// An initialisation file's lines, as text so that a test can spoil them.
struct Init {
    std::string version = "4";
    // The version whose lines the file has.
    int layout = 4;
    std::string inst = "Delft University of Technology";
    std::string inputf = "3";
    std::string inpfil = "INPUT";
    std::string printf_ = "4";
    std::string outfil = "PRINT";
    std::string prtest = "4";
    std::string tstfil;
    std::string screen = "6";
    std::string iunmax = "99999";
    std::string comid = "$";
    std::string tabc = "\t";
    std::string dirch1 = "\\";
    std::string dirch2 = "/";
    std::string itmopt = "1";
    // The lines after ITMOPT.
    std::vector<std::string> more;
    // The number of lines to keep, if not all.
    std::optional<std::size_t> lines;

    [[nodiscard]] std::string text() const {
        // A value in the first 40 columns, then what it is.
        const auto line = [](std::string value, std::string_view meaning) {
            value.resize(40, ' ');
            return value + std::string(meaning);
        };
        std::vector<std::string> all = {
            line(version, "version of initialisation file"),
            line(inst, "name of institute"),
            line(inputf, "command file ref. number"),
            line(inpfil, "command file name"),
            line(printf_, "print file ref. number"),
            line(outfil, "print file name"),
            line(prtest, "test file ref. number"),
            line(tstfil, "test file name"),
            line(screen, "screen ref. number"),
            line(iunmax, "highest file ref. number"),
            line(comid, "comment identifier"),
            line(tabc, "TAB character"),
        };
        if (layout >= 2) {
            all.push_back(line(dirch1, "dir sep char in input file"));
            all.push_back(line(dirch2, "dir sep char replacing previous one"));
        }
        if (layout < 3) {
            all.insert(all.end(), {"HPGL", "3", "1.5 2.5 -3.5", "2"});
        }
        all.push_back(line(itmopt, "default time coding option"));
        all.insert(all.end(), more.begin(), more.end());
        std::string text;
        for (std::size_t i = 0; i < all.size() && i < lines.value_or(all.size()); ++i) {
            text += all[i] + "\n";
        }
        return text;
    }
};

struct Case {
    std::string what;
    // The initialisation file, if there is one.
    std::optional<Init> init{};
    bool lread = false;
    // Files and directories to make first.
    std::vector<std::pair<std::string, std::string>> files{};
    std::vector<std::string> directories{};
    std::function<void(model::Modules&)> setup{};
};

void write_file(const std::string& name, const std::string& text) {
    std::ofstream file(name, std::ios::binary);
    file << text;
}

void add_speeds(Outputs& out, const model::Modules& m) {
    const auto& iweig = m.m_parall.iweig;
    out.add("IWEIG allocated", iweig.allocated());
    if (iweig.allocated()) {
        for (auto i = iweig.lbound(); i <= iweig.ubound(); ++i) {
            out.add("IWEIG", iweig(i));
        }
    }
}

class Ocpini : public differential::command::ScenarioTest {
protected:
    void initialising(const Case& c) {
        expect_same({.setup =
                         [&c](model::Modules& m) {
                             if (c.init) {
                                 write_file("swaninit", c.init->text());
                             }
                             for (const auto& [name, text] : c.files) {
                                 write_file(name, text);
                             }
                             for (const std::string& name : c.directories) {
                                 std::filesystem::create_directory(name);
                             }
                             if (c.setup) {
                                 c.setup(m);
                             }
                         },
                     .swan =
                         [&c](Outputs& out) {
                             set_reference_time(kTime);
                             const int lread = c.lread ? 1 : 0;
                             int inerr = -7;
                             ocpini_("swaninit", &lread, &inerr, 8);
                             out.add("INERR", inerr);
                             add_speeds(out, reference_state());
                         },
                     .port =
                         [&c](model::Modules& m, fortran::Io& io, Outputs& out) {
                             const FixedClock clock(kTime);
                             int inerr = -7;
                             ocpini(m, io, clock, "swaninit", c.lread, inerr);
                             out.add("INERR", inerr);
                             add_speeds(out, m);
                         }},
                    c.what);
    }
};

TEST_F(Ocpini, MatchesReference) {
    const Init v4{};
    const auto with = [&v4](const std::function<void(Init&)>& change) {
        Init init = v4;
        change(init);
        return init;
    };
    const auto version = [&with](int layout) {
        return with([layout](Init& init) {
            init.version = std::to_string(layout);
            init.layout = layout;
        });
    };
    const auto parallel = [](model::Modules& m) {
        m.m_parall.parll = true;
        m.m_parall.nproc = 3;
        m.m_parall.inode = 2;
    };
    const auto parallel_traced = [&parallel](model::Modules& m) {
        parallel(m);
        m.ocpcomm4.ltrace = true;
        m.ocpcomm4.itrace = 1;
    };
    const std::vector<Case> cases = {
        {.what = "no initialisation file"},
        {.what = "no initialisation file, with the command file",
         .lread = true,
         .files = {{"INPUT", "PROJECT 'p' '1'\n"}}},
        {.what = "no initialisation file and no command file", .lread = true},
        {.what = "no initialisation file, not master",
         .setup = [](model::Modules& m) { m.m_parall.iammaster = false; }},
        {.what = "version 4", .init = v4},
        {.what = "version 4 with other units and names",
         .init = with([](Init& init) {
             init.inst = "Institute with a name of exactly forty c";
             init.inputf = "33";
             init.inpfil = "my command file";
             init.printf_ = "34";
             init.outfil = "my print file";
             init.prtest = "35";
             init.tstfil = "my test file";
             init.screen = "7";
             init.iunmax = "500";
             init.comid = "!";
             init.tabc = ",";
             init.dirch1 = "/";
             init.dirch2 = "\\";
             init.itmopt = "3";
         }),
         .lread = true,
         .files = {{"my command file", "$ comment\n"}}},
        {.what = "version 4 with a blank command file name",
         .init = with([](Init& init) { init.inpfil = ""; }),
         .lread = true},
        {.what = "version 4 with a blank test file name",
         .init = with([](Init& init) { init.prtest = "18"; })},
        {.what = "version 4 with a blank print file name",
         .init = with([](Init& init) { init.outfil = ""; })},
        {.what = "version 4 with a print file it cannot open",
         .init = with([](Init& init) { init.outfil = "missing/PRINT"; })},
        {.what = "version 4 with a screen file",
         .init = with([](Init& init) { init.screen = "9"; })},
        {.what = "version 4 with a screen file it cannot open",
         .init = with([](Init& init) { init.screen = "9"; }),
         .directories = {"screen"}},
        {.what = "version 3", .init = version(3)},
        {.what = "version 2", .init = version(2)},
        {.what = "version 1", .init = version(1)},
        {.what = "version 5", .init = with([](Init& init) { init.version = "5"; })},
        {.what = "version 0", .init = with([](Init& init) { init.version = "0"; })},
        {.what = "version -1", .init = with([](Init& init) { init.version = "-1"; })},
        {.what = "version 5, not master",
         .init = with([](Init& init) { init.version = "5"; }),
         .setup = [](model::Modules& m) { m.m_parall.iammaster = false; }},
        {.what = "version 3, not master",
         .init = version(3),
         .setup = [](model::Modules& m) { m.m_parall.iammaster = false; }},
        {.what = "an unreadable version", .init = with([](Init& init) { init.version = "four"; })},
        {.what = "an empty initialisation file", .init = with([](Init& init) { init.lines = 0; })},
        {.what = "an initialisation file that ends after the institute",
         .init = with([](Init& init) { init.lines = 2; })},
        {.what = "an initialisation file that ends before ITMOPT",
         .init = with([](Init& init) { init.lines = 14; })},
        {.what = "version 2 that ends in the plot options", .init = with([](Init& init) {
                                                                init.version = "2";
                                                                init.layout = 2;
                                                                init.lines = 16;
                                                            })},
        {.what = "an unreadable command file unit",
         .init = with([](Init& init) { init.inputf = "three"; })},
        {.what = "an unreadable time coding option",
         .init = with([](Init& init) { init.itmopt = "1.5"; })},
        {.what = "an initialisation file that is a directory", .directories = {"swaninit"}},
        {.what = "parallel, speeds of each processor",
         .init = with([](Init& init) {
             init.outfil = "";
             init.more = {"   80                                   speed of processor   3",
                          "  120                                   speed of processor  1",
                          "   90 processor 2"};
         }),
         .setup = parallel},
        {.what = "parallel, fewer speeds than processors",
         .init = with([](Init& init) {
             init.outfil = "";
             init.more = {"   70                                   speed of processor   2"};
         }),
         .setup = parallel},
        {.what = "parallel, an unreadable speed",
         .init = with([](Init& init) {
             init.outfil = "";
             init.more = {"   70 speed of processor 1", "  7x0 speed of processor 2",
                          "   60 speed of processor 3"};
         }),
         .setup = parallel},
        {.what = "parallel, version 3 without speeds",
         .init = with([](Init& init) {
             init.version = "3";
             init.layout = 3;
             init.outfil = "a-print-file-name-of-forty-characters-xx";
         }),
         .setup = parallel},
        {.what = "parallel, version 3 with a speed, which it ignores",
         .init = with([](Init& init) {
             init.version = "3";
             init.layout = 3;
             init.more = {"   80                                   speed of processor   3"};
         }),
         .setup = parallel},
        {.what = "parallel, twelve processors",
         .init = with([](Init& init) {
             init.more = {"   55                                   speed of processor  10",
                          "   65                                   speed of processor  12"};
         }),
         .setup =
             [](model::Modules& m) {
                 m.m_parall.parll = true;
                 m.m_parall.nproc = 12;
                 m.m_parall.inode = 11;
             }},
        {.what = "parallel, the print and test files of process 2",
         .init = with([](Init& init) {
             init.prtest = "18";
             init.tstfil = "TEST";
             init.more = {"   80                                   speed of processor   3"};
         }),
         .setup = parallel},
        {.what = "parallel, a blank test file name",
         .init = with([](Init& init) { init.prtest = "18"; }),
         .setup = parallel},
        {.what = "parallel, after a terminating error",
         .init = v4,
         .setup =
             [&parallel](model::Modules& m) {
                 parallel(m);
                 m.ocpcomm4.leverr = 4;
             }},
        {.what = "parallel, version 3, rewritten with the speeds",
         .init = version(3),
         .setup = parallel},
        {.what = "parallel, version 3, not master",
         .init = version(3),
         .setup =
             [&parallel](model::Modules& m) {
                 parallel(m);
                 m.m_parall.iammaster = false;
             }},
        {.what = "parallel, tracing SWSYNC", .init = v4, .setup = parallel_traced},
    };
    for (const Case& c : cases) {
        initialising(c);
    }
    for (const char* itmopt : {"1", "2", "3", "4", "5", "6"}) {
        initialising({.what = std::string("time coding option ") + itmopt,
                      .init = with([itmopt](Init& init) { init.itmopt = itmopt; })});
    }
}

}  // namespace
}  // namespace barracuda::swan
