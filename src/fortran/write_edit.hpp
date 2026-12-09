#pragma once

// The edit descriptors of formatted output, after libgfortran's io/write.c:
// each writes one field into the record through an Output, which gives the
// room for it at the current position.

#include <cstddef>
#include <string_view>

#include "fortran/format.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"

namespace barracuda::fortran::detail {

// The intrinsic types of the items SWAN transfers, bt in libgfortran.
enum class ItemType { kInteger, kLogical, kReal, kCharacter };

// One scalar item of an I/O list. kind is 4 or 8 for a number and 1 for
// CHARACTER, whose size is its length. source is the item of an output
// list and target that of an input list.
struct Item {
    ItemType type = ItemType::kInteger;
    int kind = 4;
    std::size_t size = 4;
    const char* source = nullptr;
    char* target = nullptr;
};

// type_name: the name of a type in an error message.
std::string_view type_name(ItemType type);

// What an editor writes through.
class Output {
public:
    Output() = default;
    Output(const Output&) = delete;
    Output(Output&&) = delete;
    Output& operator=(const Output&) = delete;
    Output& operator=(Output&&) = delete;
    virtual ~Output() = default;

    // write_block: length bytes at the position in the record, which the
    // caller fills. Null after the condition that stopped the statement.
    virtual char* write_block(std::size_t length) = 0;
    virtual EditModes& modes() = 0;
    virtual IoStatus& status() = 0;
};

// A: the characters of the item, or the bytes of any other item.
void write_a(Output& out, const FormatNode& f, const char* source, std::size_t len);
// L, and G with a LOGICAL item. The value is the integer of kind bytes.
void write_l(Output& out, const FormatNode& f, const char* source, int kind);
// I, and G with an INTEGER item.
void write_i(Output& out, const FormatNode& f, const char* source, int kind);
// B, O and Z, which show the bytes of any item.
void write_b(Output& out, const FormatNode& f, const char* source, int kind);
void write_o(Output& out, const FormatNode& f, const char* source, int kind);
void write_z(Output& out, const FormatNode& f, const char* source, int kind);
// F, E, EN, ES, D and G with a REAL item, of a nonzero width or F0.d.
void write_float(Output& out, const FormatNode& f, const char* source, int kind);
// E0.d, EN0.d, ES0.d, D0.d and G0 with a REAL item.
void write_real_w0(Output& out, const FormatNode& f, const char* source, int kind);
// X and TR, and the skips of T and TL: len bytes of which the last
// nspaces are blanks, the others keeping what the record holds.
void write_x(Output& out, int len, int nspaces);
// A quoted or Hollerith literal of the format text.
void write_constant_string(Output& out, const FormatNode& f, std::string_view format_text);

}  // namespace barracuda::fortran::detail
