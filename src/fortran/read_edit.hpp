#pragma once

// The edit descriptors of formatted input, after libgfortran's io/read.c:
// each takes one field of the record through an Input and stores its value
// in the item, or raises gfortran's error and skips the rest of the record.

#include <cstddef>
#include <cstdint>

#include "fortran/format.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"

namespace barracuda::fortran::detail {

// What an editor reads through.
class Input {
public:
    Input() = default;
    Input(const Input&) = delete;
    Input(Input&&) = delete;
    Input& operator=(const Input&) = delete;
    Input& operator=(Input&&) = delete;
    virtual ~Input() = default;

    // read_block_form: the next *length bytes of the record, *length
    // shortened when the record or a comma ends the field first. Null after
    // the condition that stopped the statement.
    virtual const char* read_block(std::size_t* length) = 0;
    // next_record (dtp, 1): what a bad value does once its error is raised.
    virtual void abandon_record() = 0;
    // sf_read_comma: whether a comma ends a field early, as it does for
    // every field but A.
    virtual void set_read_comma(bool on) = 0;
    virtual EditModes& modes() = 0;
    virtual IoStatus& status() = 0;
};

// set_integer: the low kind bytes of value.
void set_integer(char* dest, std::int64_t value, int kind);
// convert_real: the REAL of kind bytes that strtod reads from buffer, in the
// statement's rounding mode. Returns true after raising the error of a
// buffer that holds no number.
bool convert_real(Input& in, char* dest, const char* buffer, int kind);
// convert_infnan: an infinity or quiet NaN with the sign of buffer, which
// is "inf..." or "nan..." after an optional sign.
void convert_infnan(char* dest, const char* buffer, int kind);

// A, and G with a CHARACTER item of length bytes.
void read_a(Input& in, const FormatNode& f, char* dest, std::size_t length);
// L, and G with a LOGICAL item.
void read_l(Input& in, const FormatNode& f, char* dest, int kind);
// I, and G with an INTEGER item.
void read_decimal(Input& in, const FormatNode& f, char* dest, int kind);
// B, O and Z, whose radix is 2, 8 or 16.
void read_radix(Input& in, const FormatNode& f, char* dest, int kind, int radix);
// F, E, EN, ES, D, and G with a REAL item.
void read_f(Input& in, const FormatNode& f, char* dest, int kind);

}  // namespace barracuda::fortran::detail
