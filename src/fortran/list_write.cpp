#include "fortran/list_write.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

#include "fortran/format.hpp"
#include "fortran/write_float.hpp"

namespace barracuda::fortran::detail {

void ListWriter::write(const Item& item) {
    if (first_item_) {
        first_item_ = false;
        write_char(' ');
    } else if (item.type != ItemType::kCharacter || !char_flag_) {
        // write_separator.
        write_char(' ');
    }
    switch (item.type) {
        case ItemType::kInteger: {
            // write_integer: Iw for the kind, without a minimum of digits.
            FormatNode f;
            f.w = item.kind == 8 ? 20 : 11;
            f.d = -1;
            write_i(out_, f, item.source, item.kind);
            break;
        }
        case ItemType::kLogical: {
            // write_logical: T or F.
            FormatNode f;
            f.format = Token::kL;
            f.w = 1;
            write_l(out_, f, item.source, item.kind);
            break;
        }
        case ItemType::kCharacter:
            write_character(item.source, item.size);
            break;
        case ItemType::kReal:
            write_real(item);
            break;
    }
    char_flag_ = item.type == ItemType::kCharacter;
}

void ListWriter::write_char(char c) {
    char* p = out_.write_block(1);
    if (p != nullptr) {
        *p = c;
    }
}

// write_character without delimiters, and write_float_string.
void ListWriter::write_character(const char* source, std::size_t length) {
    char* p = out_.write_block(length);
    if (p != nullptr) {
        std::copy_n(source, length, p);
    }
}

void ListWriter::write_real(const Item& item) {
    const std::string field =
        float_field_list(out_.modes(), out_.status(), RealValue{item.source, item.kind});
    write_character(field.data(), field.size());
}

}  // namespace barracuda::fortran::detail
