// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// MKPATH against the reference, which runs mkdir through the shell: a new
// directory, with trailing blanks and with a long name; mkdir failing, for an
// existing directory or file, a missing parent and no name; the shell unable
// to run a command (exit status 126 and 127), exiting with another status or
// killed; error messages too long for MSGSTR; a command that copies PRINT,
// which shows that the units are flushed first; and with trace output.

#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <utility>

#include "command/mkpath.hpp"
#include "command/ocpmix.hpp"
#include "scenario.hpp"
#include "session.hpp"

extern "C" void mkpath_(const char* path, int* ierr, std::size_t path_len);
extern "C" void msgerr_(const int* lev, const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::Outputs;

class Mkpath : public differential::command::SessionTest {
protected:
    // Writes a message to PRINT, so that it has something to flush, then
    // calls MKPATH (path), recording IERR.
    void expect_makes(const std::string& path, std::string_view what,
                      std::map<std::string, std::string> files = {}, bool traced = false) {
        expect_same({.files = std::move(files),
                     .setup =
                         [traced](model::Modules& m) {
                             m.ocpcomm4.itrace = traced ? 3 : 0;
                             m.ocpcomm4.ltrace = traced;
                         },
                     .swan =
                         [path](Outputs& out) {
                             const int lev = 0;
                             const std::string_view text = "before MKPATH";
                             msgerr_(&lev, text.data(), text.size());
                             int ierr = -1;
                             mkpath_(path.data(), &ierr, path.size());
                             out.add("IERR", ierr);
                         },
                     .port =
                         [path](model::Modules& m, fortran::Io& io, Outputs& out) {
                             msgerr(m, io, 0, "before MKPATH");
                             int ierr = -1;
                             mkpath(m, io, path, ierr);
                             out.add("IERR", ierr);
                         }},
                    what);
    }
};

TEST_F(Mkpath, Creates) {
    expect_makes("newdir", "a new directory");
    expect_makes("newdir    ", "with trailing blanks");
    expect_makes("one two", "two new directories");
    expect_makes(std::string(120, 'd'), "a name too long for the message, but no message");
    expect_makes("copy && cp fort.16 copy/", "a copy of PRINT, flushed before the command");
}

TEST_F(Mkpath, MkdirFails) {
    expect_makes("old", "an existing directory", {{"old/kept", "kept\n"}});
    expect_makes("file", "an existing file", {{"file", "kept\n"}});
    expect_makes("no/such/dir", "a missing parent");
    expect_makes("", "no name");
    expect_makes("    ", "a blank name");
}

TEST_F(Mkpath, ShellFails) {
    expect_makes("x; no_such_command_for_mkpath", "a command not found");
    expect_makes("x; exit 126", "a command not executable");
    expect_makes("x; exit 5", "another exit status");
    expect_makes("x; kill -9 $$", "the shell killed");
}

TEST_F(Mkpath, LongMessage) {
    // 'Error while creating path '//TRIM(PATH)//' - exit status number is '
    // is 51 characters and the path, and I5 adds 5; MSGSTR has 140.
    for (const std::size_t length : {84, 85, 89, 90, 100}) {
        const std::string name(length, 'f');
        expect_makes(name, "an existing file whose name has " + std::to_string(length) + " bytes",
                     {{name, "kept\n"}});
    }
    expect_makes("x; exit 127", "a short message for the shell's failure");
}

TEST_F(Mkpath, Trace) {
    expect_makes("newdir", "a new directory, with trace output", {}, true);
    expect_makes("old", "an existing directory, with trace output", {{"old/kept", "kept\n"}}, true);
}

}  // namespace
}  // namespace barracuda::swan
