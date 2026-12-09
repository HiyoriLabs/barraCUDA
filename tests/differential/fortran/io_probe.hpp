#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The same Fortran I/O statement run by gfortran's runtime, through
// io_probe.f90.in, and by fortran::Io, with what each leaves behind: the
// record of an internal file, IOSTAT, IOMSG and the items a READ assigns.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "fortran/io.hpp"

namespace barracuda::differential::io {

// The numbering io_probe.f90.in uses.
enum class Type : int { kCharacter = 1, kInteger = 2, kReal = 3, kDouble = 4, kLogical = 5 };

// One item of an I/O list. A READ into a CHARACTER item reads into text,
// which keeps its length. A LOGICAL item is integer 1 or 0.
struct Item {
    Type type = Type::kInteger;
    std::string text;
    std::int32_t integer = 0;
    float real = 0.0F;
    double real8 = 0.0;
};

Item character(std::string_view text);
Item integer(std::int32_t value);
Item real(float value);
Item real8(double value);
Item logical(bool value);
std::string describe(const Item& item);
std::string describe(const std::vector<Item>& items);

struct Result {
    // An internal file's variable after the statement.
    std::string record;
    int iostat = 0;
    std::string iomsg;
    // The items after a READ.
    std::vector<Item> items;
};

// Empty when the results agree bit for bit, and otherwise what differs.
std::string difference(const Result& port, const Result& reference);

// Internal files. record is the variable's value before the statement.
// Without handled, the statement has no IOSTAT=, so an error ends the
// program.
Result reference_write_internal(std::string_view format, const std::vector<Item>& items,
                                std::string record, bool handled = true);
Result port_write_internal(std::string_view format, const std::vector<Item>& items,
                           std::string record, bool handled = true);
Result reference_read_internal(std::string_view format, std::vector<Item> items,
                               std::string_view record, bool handled = true);
Result port_read_internal(std::string_view format, std::vector<Item> items, std::string_view record,
                          bool handled = true);

// External units. An empty format means unformatted transfer, and rec is
// REC= unless it is 0.
Result reference_write(int unit, std::string_view format, const std::vector<Item>& items,
                       int rec = 0, bool handled = true);
Result port_write(fortran::Io& io, int unit, std::string_view format,
                  const std::vector<Item>& items, int rec = 0, bool handled = true);
Result reference_read(int unit, std::string_view format, std::vector<Item> items, int rec = 0,
                      bool handled = true);
Result port_read(fortran::Io& io, int unit, std::string_view format, std::vector<Item> items,
                 int rec = 0, bool handled = true);

// OPEN, CLOSE, REWIND, BACKSPACE and FLUSH, handled when spec.handles or
// handles has any condition.
Result reference_open(const fortran::OpenSpec& spec);
Result reference_close(int unit, std::string_view status = {}, bool handled = true);
Result reference_rewind(int unit, bool handled = true);
Result reference_backspace(int unit, bool handled = true);
Result reference_flush(int unit, bool handled = true);
fortran::Inquiry reference_inquire_unit(int unit);
fortran::Inquiry reference_inquire_file(std::string_view file);

// A function run in a child process, with its exit status and output.
struct Exit {
    // The exit status, or -1 after a signal.
    int status = -1;
    std::string out;
    std::string err;
};
Exit run_child(const std::function<void()>& body);

// The part of a runtime error report that fortran::Io reproduces: gfortran
// prints its "Fortran runtime error: " message after the line of the
// statement and before a backtrace.
std::string runtime_error_message(std::string_view err);

// The bytes of a file, or "<missing>".
std::string file_bytes(const std::string& path);

}  // namespace barracuda::differential::io
