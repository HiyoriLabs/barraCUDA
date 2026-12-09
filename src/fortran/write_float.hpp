#pragma once

// Real output editing, after libgfortran's io/write_float.def: the
// characters of one F, E, EN, ES, D or G field, or of a list-directed real.
// The digits come from snprintf of the exact binary value, rounded as
// libgfortran rounds them, so the fields match gfortran byte for byte.

#include <string>

#include "fortran/format.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"

namespace barracuda::fortran::detail {

// The value of a REAL item: kind 4 or 8, read from its bytes.
struct RealValue {
    const void* source;
    int kind;
};

// write_float_0: an F, E, EN, ES, D or G field with a nonzero width, and
// F0.d. An error in the descriptor is raised and gives an empty field.
std::string float_field(const FormatNode& f, EditModes& modes, IoStatus& status, RealValue value);

// write_real_w0: E0.d, EN0.d, ES0.d, D0.d and G0, the shortest field.
std::string float_field_w0(const FormatNode& f, EditModes& modes, IoStatus& status,
                           RealValue value);

// write_real: the list-directed field, 1PG16.9E2 or 1PG25.17E3 with the
// extra digit of a scale factor of 1 removed.
std::string float_field_list(EditModes& modes, IoStatus& status, RealValue value);

}  // namespace barracuda::fortran::detail
