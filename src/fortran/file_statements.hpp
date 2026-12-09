#pragma once

// The statements that connect, inquire about and position a unit, after
// libgfortran's io/open.c, io/close.c, io/inquire.c and io/file_pos.c.

#include <string_view>

#include "fortran/io.hpp"
#include "fortran/io_error.hpp"
#include "fortran/unit.hpp"

namespace barracuda::fortran::detail {

// st_open.
void open_unit(UnitTable& units, const OpenSpec& spec, IoStatus& status);
// st_close. close_status is STATUS=, empty when omitted.
void close_unit(UnitTable& units, int number, std::string_view close_status, IoStatus& status);
// st_rewind, st_backspace and st_flush.
void rewind_unit(UnitTable& units, int number, IoStatus& status);
void backspace_unit(UnitTable& units, int number, IoStatus& status);
void flush_unit(UnitTable& units, int number, IoStatus& status);
// st_inquire by unit and by file, for the specifiers of an Inquiry.
Inquiry inquire_unit(const UnitTable& units, int number);
Inquiry inquire_file(const UnitTable& units, std::string_view file);

}  // namespace barracuda::fortran::detail
