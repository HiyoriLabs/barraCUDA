// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Z_FILEIO, Z_FCLOSE and Z_FLUNIT (m_fileio.f90) against the reference:
// files that exist or not, connected to a unit or not, with every status
// and form of the qualifier and the invalid ones, a unit given or searched
// for, the node number that a parallel run appends to the name, and the
// search for a free unit when units are busy or none is free.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "physics/m_fileio.hpp"
#include "physics/xnl_test.hpp"

namespace barracuda::swan {
namespace {

namespace dio = differential::io;

// A unit open before the call, on a file of the side's directory.
struct Opened {
    int unit = 0;
    std::string file;
    std::string form;
};

struct FileCase {
    std::string name{};
    // The files in the directory before the call.
    std::map<std::string, std::string> files{};
    std::vector<Opened> opened{};
    std::string filename{};
    std::string qual{};
    int iufind = 1;
    int iunit = -7;
    bool parll = false;
    int inode = 1;
};

// The length of SWAN's TEMPFILE.
constexpr std::size_t kNameLength = 80;

std::string padded(const std::string& name) {
    std::string text = name;
    text.resize(kNameLength, ' ');
    return text;
}

// What a side found: Z_FILEIO's results, the file name it may have changed,
// and whether the unit is open afterwards.
struct Found {
    int iunit = 0;
    int iostat = 0;
    std::string filename;
    bool opened = false;
    // The unit after Z_FCLOSE closed it.
    int closed = 0;
};

std::string found_differences(const Found& port, const Found& reference) {
    std::string report;
    const auto describe = [](const Found& f) {
        return std::to_string(f.iunit) + " " + std::to_string(f.iostat) + " " +
               std::to_string(int{f.opened}) + " " + std::to_string(f.closed);
    };
    if (describe(port) != describe(reference)) {
        report += "iunit, iostat, opened, closed: port " + describe(port) + ", reference " +
                  describe(reference) + "\n";
    }
    if (port.filename != reference.filename) {
        report +=
            "filename: port '" + port.filename + "', reference '" + reference.filename + "'\n";
    }
    return report;
}

// The record each side writes to a unit that Z_FILEIO connected, by the
// form that the qualifier asks for: a line, or an unformatted record.
std::vector<dio::Item> record() {
    return {dio::character("written by the test")};
}

std::string format_of(const std::string& qual) {
    return qual.size() > 1 && qual[1] == 'F' ? "(a)" : "";
}

void expect_same(const FileCase& fc) {
    test::Case c;
    c.files = fc.files;
    c.setup = [&] {
        model::Modules m{};
        m.m_parall.parll = fc.parll;
        m.m_parall.inode = fc.inode;
        return m;
    };
    Found port;
    Found reference;
    c.reference = [&] {
        for (const Opened& o : fc.opened) {
            (void)dio::reference_open({.unit = o.unit, .file = o.file, .form = o.form});
        }
        std::string filename = padded(fc.filename);
        reference.iunit = fc.iunit;
        __m_fileio_MOD_z_fileio(filename.data(), fc.qual.data(), &fc.iufind, &reference.iunit,
                                &reference.iostat, filename.size(), fc.qual.size());
        reference.filename = filename;
        if (reference.iunit > 0) {
            reference.opened = dio::reference_inquire_unit(reference.iunit).opened;
            if (reference.opened) {
                (void)dio::reference_write(reference.iunit, format_of(fc.qual), record());
                reference.closed = reference.iunit;
                __m_fileio_MOD_z_fclose(&reference.closed);
            }
        }
        for (const Opened& o : fc.opened) {
            if (dio::reference_inquire_unit(o.unit).opened) {
                (void)dio::reference_close(o.unit);
            }
        }
    };
    c.port = [&](model::Modules& m, fortran::Io& io) {
        for (const Opened& o : fc.opened) {
            (void)io.open({.unit = o.unit, .file = o.file, .form = o.form});
        }
        std::string filename = padded(fc.filename);
        port.iunit = fc.iunit;
        z_fileio(m, io, filename, fc.qual, fc.iufind, port.iunit, port.iostat);
        port.filename = filename;
        if (port.iunit > 0) {
            port.opened = io.inquire_unit(port.iunit).opened;
            if (port.opened) {
                (void)dio::port_write(io, port.iunit, format_of(fc.qual), record());
                port.closed = port.iunit;
                z_fclose(io, port.closed);
            }
        }
        for (const Opened& o : fc.opened) {
            if (io.inquire_unit(o.unit).opened) {
                (void)io.close(o.unit);
            }
        }
    };
    c.outputs = [&] { return found_differences(port, reference); };
    EXPECT_EQ(test::compare(fc.name, c), "") << fc.name;
}

TEST(ZFileio, MatchesReference) {
    const std::string text = "LOGGING 1\nPRINT 2\n";
    const std::string binary("\x04\x00\x00\x00\x2a\x00\x00\x00\x04\x00\x00\x00", 12);
    const std::vector<FileCase> cases = {
        {.name = "new UF searched", .filename = "xnl4v5.log", .qual = "UF"},
        {.name = "new UU unit given",
         .filename = "quad99999.bqf",
         .qual = "UU",
         .iufind = 0,
         .iunit = 77},
        {.name = "new RF with busy units",
         .opened = {{60, "a.txt", "formatted"},
                    {61, "b.txt", "formatted"},
                    {62, "c.txt", "unformatted"}},
         .filename = "new.txt",
         .qual = "RF"},
        {.name = "new SF", .filename = "s.txt", .qual = "SF"},
        {.name = "new SU", .filename = "s.bin", .qual = "SU"},
        {.name = "missing OF searched", .filename = "xnl4v5.cfg", .qual = "OF"},
        {.name = "missing OF unit given",
         .filename = "x.cfg",
         .qual = "OF",
         .iufind = 0,
         .iunit = 70},
        {.name = "existing OF searched",
         .files = {{"xnl4v5.cfg", text}},
         .filename = "xnl4v5.cfg",
         .qual = "OF"},
        {.name = "existing OU connected",
         .files = {{"quad00010.bqf", binary}},
         .opened = {{75, "quad00010.bqf", "unformatted"}},
         .filename = "quad00010.bqf",
         .qual = "OU"},
        {.name = "existing UF without unit",
         .files = {{"x.txt", text}},
         .filename = "x.txt",
         .qual = "UF",
         .iufind = 0,
         .iunit = -1},
        {.name = "existing UF unit given",
         .files = {{"x.txt", text}},
         .filename = "x.txt",
         .qual = "UF",
         .iufind = 0,
         .iunit = 66},
        {.name = "existing UU searched",
         .files = {{"quad00020.bqf", binary}},
         .opened = {{60, "a.txt", "formatted"}},
         .filename = "quad00020.bqf",
         .qual = "UU"},
        {.name = "existing DF searched",
         .files = {{"xnl4v5.err", text}},
         .filename = "xnl4v5.err",
         .qual = "DF"},
        {.name = "existing DF connected",
         .files = {{"xnl4v5.tst", text}},
         .opened = {{80, "xnl4v5.tst", "formatted"}},
         .filename = "xnl4v5.tst",
         .qual = "DF"},
        {.name = "existing DU unit given",
         .files = {{"x.int", binary}},
         .filename = "x.int",
         .qual = "DU",
         .iufind = 0,
         .iunit = 90},
        {.name = "missing DF", .filename = "xnl4v5.trf", .qual = "DF"},
        {.name = "bad status", .filename = "x.txt", .qual = "XF"},
        {.name = "bad form", .filename = "x.txt", .qual = "UX"},
        {.name = "form R", .filename = "x.txt", .qual = "UR"},
        {.name = "bad IUFIND", .filename = "x.txt", .qual = "UF", .iufind = 2, .iunit = 64},
        {.name = "parallel", .filename = "xnl4v5.log", .qual = "UF", .parll = true, .inode = 3},
        {.name = "parallel unit given",
         .filename = "xnl4v5.prt",
         .qual = "UF",
         .iufind = 0,
         .iunit = 68,
         .parll = true,
         .inode = 12},
        {.name = "new UB", .filename = "b.bin", .qual = "UB"},
        {.name = "existing DB", .files = {{"b.bin", binary}}, .filename = "b.bin", .qual = "DB"},
        {.name = "new without unit", .filename = "y.txt", .qual = "UF", .iufind = 0, .iunit = 0},
        {.name = "new in a missing directory", .filename = "nodir/x.txt", .qual = "UF"},
    };
    for (const FileCase& fc : cases) {
        expect_same(fc);
    }
}

// Z_FLUNIT with units from 60 open: it skips 100 to 102, and finds none
// when every unit to 200 is open.
TEST(ZFlunit, MatchesReference) {
    for (const int last : {59, 61, 99, 150, 200}) {
        test::Case c;
        int port_unit = 0;
        int port_err = 0;
        int ref_unit = 0;
        int ref_err = 0;
        const auto units = [last] {
            std::vector<int> all;
            for (int unit = 60; unit <= last; ++unit) {
                all.push_back(unit);
            }
            return all;
        };
        c.reference = [&] {
            for (const int unit : units()) {
                const std::string file = "u" + std::to_string(unit);
                (void)dio::reference_open({.unit = unit, .file = file});
            }
            __m_fileio_MOD_z_flunit(&ref_unit, &ref_err);
            for (const int unit : units()) {
                (void)dio::reference_close(unit);
            }
        };
        c.port = [&](model::Modules& /*m*/, fortran::Io& io) {
            for (const int unit : units()) {
                const std::string file = "u" + std::to_string(unit);
                (void)io.open({.unit = unit, .file = file});
            }
            z_flunit(io, port_unit, port_err);
            for (const int unit : units()) {
                (void)io.close(unit);
            }
        };
        c.outputs = [&] {
            if (port_unit == ref_unit && port_err == ref_err) {
                return std::string();
            }
            return "iunit, ierr: port " + std::to_string(port_unit) + " " +
                   std::to_string(port_err) + ", reference " + std::to_string(ref_unit) + " " +
                   std::to_string(ref_err) + "\n";
        };
        EXPECT_EQ(test::compare("open to " + std::to_string(last), c), "") << last;
    }
}

}  // namespace
}  // namespace barracuda::swan
