#pragma once

// List-directed output, after libgfortran's io/write.c: the items of a
// WRITE with format *, in one record that starts with a blank and has a
// blank between items. Namelist output is not ported.

#include "fortran/write_edit.hpp"

namespace barracuda::fortran::detail {

// The items of one list-directed WRITE statement.
class ListWriter {
public:
    explicit ListWriter(Output& out) : out_(out) {}

    // list_formatted_write_scalar: writes the item, after a blank before
    // the first item and a separator before the others.
    void write(const Item& item);

private:
    void write_char(char c);
    void write_character(const char* source, std::size_t length);
    void write_real(const Item& item);

    Output& out_;
    bool first_item_ = true;
    // The previous item was CHARACTER. Without DELIM=, which this runtime
    // does not have, adjacent CHARACTER items have no separator between.
    bool char_flag_ = false;
};

}  // namespace barracuda::fortran::detail
