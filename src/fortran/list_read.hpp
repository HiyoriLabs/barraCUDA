#pragma once

// List-directed input, after libgfortran's io/list_read.c: the values of a
// READ with format *, read a character at a time, with their separators,
// repeat counts and null values. Namelist input is not ported.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "fortran/read_edit.hpp"
#include "fortran/unit.hpp"
#include "fortran/write_edit.hpp"

namespace barracuda::fortran::detail {

// What list-directed input reads through.
class ListInput : public Input {
public:
    // The unit of the statement.
    virtual Unit& unit() = 0;
    // hit_eof: the END condition, or the error of reading past the endfile.
    virtual void hit_eof() = 0;
    // The number of the item being read, from 1, for error messages.
    [[nodiscard]] virtual int item_count() const = 0;
};

// The values of one list-directed READ statement. A value with a repeat
// count is kept for the items that follow.
class ListReader {
public:
    explicit ListReader(ListInput& in) : in_(in) {}

    // list_formatted_read_scalar: reads the item, which a null value or an
    // earlier slash leaves as it was.
    void read(const Item& item);
    // finish_list_read: skips the rest of the record of the last value.
    void finish();

private:
    // What happens to an item before a value is read for it.
    enum class Start : std::uint8_t { kValue, kRepeat, kNull, kEnd, kStop };

    Start start(const Item& item);
    void read_value(const Item& item);
    void assign(const Item& item);

    // The characters of the input, with one put back by unget_char.
    int next_char();
    int check_buffers();
    int next_char_external();
    int next_char_internal();
    void unget_char(int c);
    int eat_spaces();
    bool eat_line();
    void eat_separator();
    bool finish_separator();

    bool convert_integer(int length, bool negative);
    bool parse_repeat();
    int scan_digits();
    void null_value(int c);
    void bad_value(int c, const std::string& message);
    void raise(const std::string& message);
    [[nodiscard]] std::string message(std::string_view before, std::string_view after = {}) const;

    void read_logical(int length);
    void read_possible_name(int v, int length);
    void read_integer(int length);
    void end_integer(int c, int length, bool negative);
    void read_character();
    void read_string(char quote);
    void end_string(int c);
    void read_real(char* dest, int length);
    void read_infnan(int c, char* dest, int length);
    bool check_type(ItemType type, int kind);

    void push_char(int c) { saved_.push_back(static_cast<char>(c)); }
    void free_saved() { saved_.clear(); }
    void l_push_char(int c);
    void free_line();

    // SCRATCH_SIZE, the size of the line buffer.
    static constexpr std::size_t kScratchSize = 300;

    ListInput& in_;
    // The characters of the value being read, or of a repeated string.
    std::string saved_;
    // The type of the last value, or none for a null value.
    std::optional<ItemType> saved_type_;
    std::size_t saved_length_ = 0;
    int repeat_count_ = 0;
    bool first_item_ = true;
    // A slash ended the input.
    bool input_complete_ = false;
    // The last character read ended a record.
    bool at_eol_ = false;
    bool comma_flag_ = false;
    // An internal file has given its end of record.
    bool at_eof_ = false;
    // The last INTEGER or LOGICAL value, or a REAL being repeated.
    std::array<char, 32> value_{};
    // The characters of a logical value that looked like the start of a
    // name, which are read again after a parenthesis or equals sign.
    std::array<char, kScratchSize> line_buffer_{};
    bool line_buffer_allocated_ = false;
    bool line_buffer_enabled_ = false;
    std::size_t line_buffer_pos_ = 0;
};

}  // namespace barracuda::fortran::detail
