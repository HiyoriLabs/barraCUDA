// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REPARM against the reference: sequences of calls, one command line each,
// that read a file name or a SERIES file naming one, also in more than the
// 36 characters that REPARM reads of it; each lay-out, number of
// heading lines, with NHEDT and NHEDVEC or without, by position and by name;
// each format: FREE, UNFORMATTED, FORMAT with each number, a wrong one, a
// format string or nothing, no format and a wrong keyword; the same file
// again, under a long name and with DIRCH1, and files that are open already,
// missing or a directory; and heading lines past the end of the file. After
// each call the next record of each file REPARM opened shows where it left
// that file.
//
// Not covered: a SERIES file that cannot be opened for another reason than
// that it is missing, or that is open already, and ITEST 80 with SERIES,
// where FOR's messages and test output show the IOSTAT that SWAN leaves
// undefined.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/reparm.hpp"
#include "fortran/io_probe.hpp"
#include "scenario.hpp"

extern "C" void reparm_(int* ndsl, int* ndsd, int* idla, int* idfm, char* rform, int* nhedf,
                        const int* idyn, int* nhedt, const int* logc, int* nhedc,
                        std::size_t rform_len);

namespace barracuda::swan {
namespace {

namespace io = differential::io;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

// The arguments REPARM keeps from call to call, as SWAN's IFL arrays keep
// them for an input grid.
struct Arguments {
    int ndsl = 0;
    int ndsd = 0;
    int idla = 9;
    int idfm = 9;
    fortran::Character<40> rform = "(previous)";
    int nhedf = 9;
    int nhedt = 9;
    int nhedc = 9;
};

// The other arguments of one call, which reads one line of the command file.
struct Call {
    int idyn = 0;
    bool logc = false;
};

class Reparm : public differential::command::ScenarioTest {
protected:
    // Calls REPARM once for each of calls, each on a new line of input, in
    // a directory with the files make_files creates.
    static Scenario reading(std::string input, const std::vector<Call>& calls, int itest,
                            int itrace) {
        return {
            .input = std::move(input),
            .setup =
                [itest, itrace](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    // OCPINI's unit, which keeps the command file out of
                    // the units FOR gives out.
                    m.ocpcomm4.inputf = 3;
                    m.ocpcomm4.itest = itest;
                    m.ocpcomm4.itrace = itrace;
                    m.ocpcomm4.iunmin = 0;
                    m.ocpcomm4.iunmax = 99999;
                    m.ocpcomm4.funlo = 21;
                    m.ocpcomm4.funhi = 99999;
                    m.ocpcomm2.dirch1 = "\\";
                    m.ocpcomm2.dirch2 = "/";
                    // libgfortran words a failed OPEN's message in the
                    // user's locale, which can leave IOSTAT at ENOENT
                    // (see for_test.cpp); the C locale keeps open(2)'s.
                    (void)::setenv("LC_ALL", "C", 1);
                    make_files();
                },
            .swan =
                [calls](Outputs& out) {
                    Arguments a;
                    for (const Call& call : calls) {
                        const int logc = call.logc ? 1 : 0;
                        reparm_(&a.ndsl, &a.ndsd, &a.idla, &a.idfm, a.rform.data(), &a.nhedf,
                                &call.idyn, &a.nhedt, &logc, &a.nhedc, a.rform.view().size());
                        record(out, a, reference_state());
                        if (a.ndsl > 0) {
                            add_next(out, "NDSL", io::reference_read(a.ndsl, "(A)", {line()}));
                        }
                        if (a.ndsd > 0) {
                            add_next(out, "NDSD",
                                     a.idfm == -1 ? io::reference_read(a.ndsd, "", {io::integer(0)})
                                                  : io::reference_read(a.ndsd, "(A)", {line()}));
                        }
                        change_reference(next_line);
                    }
                },
            .port =
                [calls](model::Modules& m, fortran::Io& fio, Outputs& out) {
                    Arguments a;
                    for (const Call& call : calls) {
                        reparm(m, fio, a.ndsl, a.ndsd, a.idla, a.idfm, a.rform.span(), a.nhedf,
                               call.idyn, a.nhedt, call.logc, a.nhedc);
                        record(out, a, m);
                        if (a.ndsl > 0) {
                            add_next(out, "NDSL", io::port_read(fio, a.ndsl, "(A)", {line()}));
                        }
                        if (a.ndsd > 0) {
                            add_next(out, "NDSD",
                                     a.idfm == -1 ? io::port_read(fio, a.ndsd, "", {io::integer(0)})
                                                  : io::port_read(fio, a.ndsd, "(A)", {line()}));
                        }
                        next_line(m);
                    }
                }};
    }

private:
    // The files the calls read: text files with heading lines, an
    // unformatted file of three records, SERIES files and a directory.
    static void make_files() {
        std::ofstream("data.txt") << "heading one\nheading two\n1 2 3\n4 5 6\n";
        std::ofstream("long.txt") << std::string(100, 'h') << "\nx\n\n7 8 9\n";
        std::ofstream("short.txt") << "only\ntwo\n";
        for (int i = 1; i <= 9; ++i) {
            std::ofstream(describe("d", i, ".txt")) << "head of d" << i << "\n" << i << " 0\n";
        }
        std::ofstream("a_file_name_longer_than_thirty_six_chars.txt") << "head\nlong\n";
        // The name's first 36 characters, all that REPARM reads of list3.txt.
        std::ofstream("a_file_name_longer_than_thirty_six_c") << "head\nshort\n";
        std::ofstream("list.txt") << "data.txt\nlong.txt\n";
        std::ofstream("list2.txt") << "missing.txt\n";
        std::ofstream("list3.txt") << "a_file_name_longer_than_thirty_six_chars.txt\n";
        std::ofstream bin("data.bin", std::ios::binary);
        for (const std::int32_t value : {11, 22, 33}) {
            const std::int32_t length = sizeof value;
            bin.write(reinterpret_cast<const char*>(&length), sizeof length);
            bin.write(reinterpret_cast<const char*>(&value), sizeof value);
            bin.write(reinterpret_cast<const char*>(&length), sizeof length);
        }
        std::filesystem::create_directory("sub");
    }

    static io::Item line() { return io::character(std::string(40, ' ')); }

    static void record(Outputs& out, const Arguments& a, const model::Modules& m) {
        out.add("NDSL", a.ndsl);
        out.add("NDSD", a.ndsd);
        out.add("IDLA", a.idla);
        out.add("IDFM", a.idfm);
        out.add("RFORM", a.rform);
        out.add("NHEDF", a.nhedf);
        out.add("NHEDT", a.nhedt);
        out.add("NHEDC", a.nhedc);
        out.add("FILENM", m.ocpcomm2.filenm);
        out.add("LEVERR", m.ocpcomm4.leverr);
    }

    // The next record of a unit, which a READ has just read.
    static void add_next(Outputs& out, std::string_view unit, const io::Result& next) {
        out.add(describe("next record of ", unit, ": IOSTAT"), next.iostat);
        const io::Item& item = next.items.at(0);
        out.add(describe("next record of ", unit),
                item.type == io::Type::kCharacter ? item.text : std::to_string(item.integer));
    }

    // Leaves the rest of the line, as the next command does.
    static void next_line(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        m.ocpcomm1.karnr = 0;
    }
};

TEST_F(Reparm, MatchesReference) {
    struct Sequence {
        const char* what;
        std::string input;
        std::vector<Call> calls;
        bool series = false;
    };
    const std::vector<Sequence> sequences = {
        {"each format, with heading lines",
         "'data.txt' 1 2 FREE\n"
         "'data.txt' 3 1 UNFORMATTED\n"
         "'data.bin' idla=3 nhedf=2 UNFORMATTED\n"
         "'long.txt' 4 3 FORMAT 1\n"
         "'d1.txt' 2 0 FORMAT 5\n"
         "'d2.txt' FORMAT 6\n"
         "'d3.txt' 1 1 FORMAT 8\n"
         "'d4.txt' 1 0 FORMAT '(5F10.2)'\n"
         "'d5.txt' 1 0 FORMAT 2 '(2F4.1)'\n"
         "'d6.txt' 1 0 FORMAT 3\n"
         "'d7.txt' 1 0\n"
         "'d8.txt' 1 0 BINARY\n"
         "'d9.txt' 1 0 FORMAT\n",
         std::vector<Call>(13)},
        {"NHEDT and NHEDVEC",
         "'d1.txt' 1 1 2 3 FREE\n"
         "'d2.txt' 2 1 3 FREE\n"
         "'d3.txt' 3 1 2 FREE\n"
         "'d4.txt' nhedvec=1 nhedt=1 idla=5 nhedf=1 FREE\n"
         "'d5.txt' idla=4 nhedf=1 nhedt=1 nhedvec=1 FREE\n",
         {{1, true}, {0, true}, {1, false}, {1, true}, {1, true}}},
        {"a SERIES file", "SERIES 'list.txt' 1 1 FREE\n'd1.txt' 1 0 FREE\n", std::vector<Call>(2),
         true},
        {"a SERIES file that names a missing file",
         "SERIES 'list2.txt' 1 0 FREE\n'd1.txt' 1 0 FREE\n", std::vector<Call>(2), true},
        {"a missing SERIES file", "SERIES 'missing.txt' 1 0 FREE\n", std::vector<Call>(1), true},
        {"a SERIES file that names a file in more than 36 characters",
         "SERIES 'list3.txt' 1 1 FREE\n", std::vector<Call>(1), true},
        {"the same file again, files open already, missing or a directory",
         "'sub' 1 0 FREE\n"
         "'d1.txt' 1 1 FORMAT 1\n"
         "'d1.txt' 5 0 FREE\n"
         "'d2.txt' FREE\n"
         "'d1.txt' 1 0 FREE\n"
         "'.\\d3.txt' 1 1 FREE\n"
         "'.\\d3.txt' 1 0 FREE\n"
         "'a_file_name_longer_than_thirty_six_chars.txt' 1 0 FREE\n"
         "'a_file_name_longer_than_thirty_six_chars.txt' 1 0 FREE\n"
         "'missing.txt' 1 0 FREE\n"
         "'d4.txt' 1 1 FREE\n",
         std::vector<Call>(11)},
        {"formatted heading lines past the end of the file", "'short.txt' 1 5 FREE\n",
         std::vector<Call>(1)},
        {"unformatted heading lines past the end of the file", "'data.bin' 1 5 UNFORMATTED\n",
         std::vector<Call>(1)},
    };
    for (const Sequence& sequence : sequences) {
        for (const int itest : {0, 30, 80}) {
            if (itest == 80 && sequence.series) {
                continue;
            }
            expect_same(reading(sequence.input, sequence.calls, itest, 0),
                        describe(sequence.what, " with ITEST ", itest));
        }
    }
    expect_same(reading("'data.txt' 1 2 FREE\n'data.txt' 1 2 FREE\n", std::vector<Call>(2), 0, 1),
                "a file twice with ITRACE 1");
}

}  // namespace
}  // namespace barracuda::swan
