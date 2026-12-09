// List-directed input, after libgfortran's io/list_read.c. The functions
// keep libgfortran's names, and its labels become the steps of read_real.

#include "fortran/list_read.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace barracuda::fortran::detail {

namespace {

// MAX_REPEAT: less than ten times the largest INTEGER(4).
constexpr int kMaxRepeat = 200000000;
// last_char when no character was put back.
constexpr int kNoChar = EOF - 1;
// check_buffers gives back at most this many characters of the line buffer.
constexpr std::size_t kLineReplay = 64;
// possible_name looks this far for a parenthesis or an equals sign.
constexpr int kNameLength = 63;

bool is_digit(int c) {
    return c >= '0' && c <= '9';
}

// is_separator, and CASE_SEPARATORS, outside namelist input.
bool is_separator(int c) {
    return c == '/' || c == ',' || c == '\n' || c == ' ' || c == '\t' || c == '\r' || c == ';';
}

// safe_tolower in the C locale, which gives EOF as 255.
int to_lower(int c) {
    const int u = static_cast<unsigned char>(c);
    return u >= 'A' && u <= 'Z' ? u - 'A' + 'a' : u;
}

// A character as libgfortran keeps it in a plain char, which is signed:
// a byte above 127 is negative, and 0xFF is EOF.
int char_code(char byte) {
    const int u = static_cast<unsigned char>(byte);
    return u < 0x80 ? u : u - 0x100;
}

bool is_exponent_letter(int c) {
    return c == 'E' || c == 'e' || c == 'D' || c == 'd' || c == 'Q' || c == 'q';
}

bool starts_infnan(int c) {
    return c == 'i' || c == 'I' || c == 'n' || c == 'N';
}

// si_max: the largest INTEGER of kind bytes.
std::uint64_t si_max(int kind) {
    return kind >= 8 ? std::uint64_t{INT64_MAX} : (std::uint64_t{1} << (8 * kind - 1)) - 1;
}

}  // namespace

void ListReader::read(const Item& item) {
    switch (start(item)) {
        case Start::kValue:
            read_value(item);
            if (saved_type_ && *saved_type_ != ItemType::kCharacter) {
                saved_length_ = item.size;
            }
            if (in_.status().ok()) {
                assign(item);
            }
            break;
        case Start::kRepeat:
            assign(item);
            break;
        case Start::kNull:
            break;
        case Start::kEnd:
            free_line();
            in_.hit_eof();
            break;
        case Start::kStop:
            return;
    }
    (void)fbuf_flush_list(in_.unit(), Mode::kListReading);
}

// The part of list_formatted_read_scalar before a value is read: the
// separator after the last value, or a repeated value.
ListReader::Start ListReader::start(const Item& item) {
    if (first_item_) {
        first_item_ = false;
        input_complete_ = false;
        repeat_count_ = 1;
        at_eol_ = false;
        const int c = eat_spaces();
        if (c == EOF) {
            return Start::kEnd;
        }
        if (is_separator(c) && !(c == ',' && in_.modes().decimal == Decimal::kComma)) {
            // A null value, unless the record was empty.
            repeat_count_ = 0;
            eat_separator();
            if (c != '\n' && c != '\r') {
                return Start::kNull;
            }
            at_eol_ = true;
            if (finish_separator()) {
                return Start::kEnd;
            }
        }
        return Start::kValue;
    }
    if (repeat_count_ > 0) {
        return check_type(item.type, item.kind) ? Start::kStop : Start::kRepeat;
    }
    if (input_complete_) {
        return Start::kNull;
    }
    if (at_eol_) {
        (void)finish_separator();
    } else {
        (void)eat_spaces();
        // Blanks before the end of the record.
        if (at_eol_) {
            (void)finish_separator();
        }
    }
    saved_type_.reset();
    repeat_count_ = 1;
    return Start::kValue;
}

void ListReader::read_value(const Item& item) {
    switch (item.type) {
        case ItemType::kInteger:
            read_integer(item.kind);
            break;
        case ItemType::kLogical:
            read_logical(item.kind);
            break;
        case ItemType::kCharacter:
            read_character();
            break;
        case ItemType::kReal:
            read_real(item.target, item.kind);
            // A REAL is read into the item, and kept for a repeat count.
            if (repeat_count_ > 0) {
                std::copy_n(item.target, item.size, value_.begin());
            }
            break;
    }
}

// set_value: the item takes the value, which is dropped once its repeat
// count is used up.
void ListReader::assign(const Item& item) {
    if (saved_type_) {
        switch (*saved_type_) {
            case ItemType::kReal:
                if (repeat_count_ > 0) {
                    std::copy_n(value_.begin(), item.size, item.target);
                }
                break;
            case ItemType::kInteger:
            case ItemType::kLogical:
                std::copy_n(value_.begin(), item.size, item.target);
                break;
            case ItemType::kCharacter: {
                const std::size_t m = std::min(item.size, saved_.size());
                std::copy_n(saved_.begin(), m, item.target);
                std::fill_n(item.target + m, item.size - m, ' ');
                break;
            }
        }
    }
    if (--repeat_count_ <= 0) {
        free_saved();
    }
}

void ListReader::finish() {
    free_saved();
    Unit& unit = in_.unit();
    (void)fbuf_flush(unit, Mode::kReading);
    if (at_eol_) {
        at_eol_ = false;
        return;
    }
    if (!unit.internal()) {
        const int c = next_char();
        if (c == EOF) {
            free_line();
            in_.hit_eof();
            return;
        }
        if (c != '\n') {
            (void)eat_line();
        }
    }
    free_line();
}

int ListReader::next_char() {
    return in_.unit().internal() ? next_char_internal() : next_char_external();
}

// check_buffers: the character put back, or the next of the line buffer,
// or 0 for neither.
int ListReader::check_buffers() {
    Unit& unit = in_.unit();
    int c = '\0';
    if (unit.last_char != kNoChar) {
        c = unit.last_char;
        unit.last_char = kNoChar;
    } else if (line_buffer_enabled_) {
        c = char_code(line_buffer_[line_buffer_pos_]);
        if (c != '\0' && line_buffer_pos_ < kLineReplay) {
            line_buffer_[line_buffer_pos_] = '\0';
            line_buffer_pos_++;
        } else {
            line_buffer_pos_ = 0;
            line_buffer_enabled_ = false;
        }
    }
    at_eol_ = c == '\n' || c == '\r' || c == EOF;
    return c;
}

// next_char_default.
int ListReader::next_char_external() {
    int c = check_buffers();
    if (c != '\0') {
        return c;
    }
    Unit& unit = in_.unit();
    c = unit.fbuf->getc(*unit.stream);
    if (c != EOF && unit.flags.access == Access::kStream) {
        unit.strm_pos++;
    }
    at_eol_ = c == '\n' || c == EOF;
    return c;
}

// next_char_internal: the record ends with a newline, and then the file.
int ListReader::next_char_internal() {
    int c = check_buffers();
    if (c != '\0') {
        return c;
    }
    Unit& unit = in_.unit();
    std::int64_t length = 0;
    if (unit.bytes_left > 0) {
        char byte = 0;
        length = unit.stream->read(&byte, 1);
        c = char_code(byte);
    }
    if (at_eof_) {
        return EOF;
    }
    if (length == 0) {
        c = '\n';
        at_eof_ = true;
    }
    unit.bytes_left--;
    at_eol_ = c == '\n' || c == EOF;
    return c;
}

void ListReader::unget_char(int c) {
    in_.unit().last_char = c;
}

// eat_spaces: returns the character after the blanks, put back.
int ListReader::eat_spaces() {
    int c = 0;
    do {
        c = next_char();
    } while (c != EOF && (c == ' ' || c == '\r' || c == '\t'));
    unget_char(c);
    return c;
}

// eat_line: true at the end of the file.
bool ListReader::eat_line() {
    int c = 0;
    do {
        c = next_char();
    } while (c != EOF && c != '\n');
    return c == EOF;
}

// eat_separator: a separator after a value. At the end of a record it
// stops, and finish_separator reads the rest if another item follows.
void ListReader::eat_separator() {
    const bool decimal_comma = in_.modes().decimal == Decimal::kComma;
    comma_flag_ = false;
    int c = next_char();
    if (c == ' ' || c == '\t') {
        (void)eat_spaces();
        c = next_char();
        if (c == ',' || c == ';') {
            // The other mode's separator is put back as this mode's.
            if (c == ',' && decimal_comma) {
                unget_char(';');
            } else if (c == ';' && !decimal_comma) {
                unget_char(',');
            }
            comma_flag_ = true;
            (void)eat_spaces();
            return;
        }
    }
    switch (c) {
        case ',':
            if (decimal_comma) {
                raise("Comma not allowed as separator with DECIMAL='comma'");
                unget_char(c);
                break;
            }
            comma_flag_ = true;
            (void)eat_spaces();
            break;
        case ';':
            if (!decimal_comma) {
                raise("Semicolon not allowed as separator with DECIMAL='point'");
                unget_char(c);
                break;
            }
            comma_flag_ = true;
            (void)eat_spaces();
            break;
        case '/':
            input_complete_ = true;
            break;
        case '\r': {
            const int n = next_char();
            if (n == EOF) {
                return;
            }
            if (n != '\n') {
                unget_char(n);
                break;
            }
            at_eol_ = true;
            break;
        }
        case '\n':
            at_eol_ = true;
            break;
        default:
            unget_char(c);
            break;
    }
}

// finish_separator: the rest of a separator that a record ended. True at
// the end of the file.
bool ListReader::finish_separator() {
    for (;;) {
        (void)eat_spaces();
        int c = next_char();
        switch (c) {
            case EOF:
                return true;
            case ',':
                if (comma_flag_) {
                    unget_char(c);
                    return false;
                }
                c = eat_spaces();
                if (c == EOF) {
                    return true;
                }
                if (c == '\n' || c == '\r') {
                    continue;
                }
                return false;
            case '/':
                input_complete_ = true;
                return false;
            case '\n':
            case '\r':
                continue;
            default:
                unget_char(c);
                return false;
        }
    }
}

// convert_integer: the digits saved into the value of kind length, or into
// the repeat count when length is -1. True after raising an error.
bool ListReader::convert_integer(int length, bool negative) {
    const bool repeat = length == -1;
    const std::uint64_t max =
        repeat ? std::uint64_t{kMaxRepeat} : si_max(length) + (negative ? 1 : 0);
    const std::uint64_t max10 = max / 10;
    std::uint64_t v = 0;
    for (const char digit : saved_) {
        if (digit == '\0') {
            break;
        }
        const auto c = static_cast<std::uint64_t>(digit - '0');
        if (v > max10 || 10 * v > max - c) {
            free_saved();
            raise(repeat ? message("Repeat count overflow in item ", " of list input")
                         : message("Integer overflow while reading item "));
            return true;
        }
        v = 10 * v + c;
    }
    bool error = false;
    if (!repeat) {
        set_integer(value_.data(), static_cast<std::int64_t>(negative ? 0 - v : v), length);
    } else {
        repeat_count_ = static_cast<int>(v);
        if (repeat_count_ == 0) {
            raise(message("Zero repeat count in item ", " of list input"));
            error = true;
        }
    }
    free_saved();
    return error;
}

// parse_repeat: the repeat count of a LOGICAL value, which cannot start
// with a digit. True when nothing is left to read for the item.
bool ListReader::parse_repeat() {
    int c = next_char();
    if (c != EOF) {
        if (is_separator(c)) {
            null_value(c);
            return true;
        }
        if (!is_digit(c)) {
            unget_char(c);
            return false;
        }
        int repeat = c - '0';
        for (;;) {
            c = next_char();
            if (is_digit(c)) {
                repeat = 10 * repeat + c - '0';
                if (repeat > kMaxRepeat) {
                    raise(message("Repeat count overflow in item ", " of list input"));
                    return true;
                }
            } else if (c == '*') {
                if (repeat == 0) {
                    raise(message("Zero repeat count in item ", " of list input"));
                    return true;
                }
                repeat_count_ = repeat;
                return false;
            } else {
                break;
            }
        }
    }
    free_saved();
    if (c == EOF) {
        free_line();
        in_.hit_eof();
        return true;
    }
    (void)eat_line();
    raise(message("Bad repeat count in item ", " of list input"));
    return true;
}

// The digits after the first, saved. Returns the character after them.
int ListReader::scan_digits() {
    for (;;) {
        const int c = next_char();
        if (!is_digit(c)) {
            return c;
        }
        push_char(c);
    }
}

// A separator where a value would start: the item keeps its value.
void ListReader::null_value(int c) {
    unget_char(c);
    eat_separator();
}

// The end of a bad value: the rest of the record is skipped, and c, the
// character that made it bad, may be the end of the file instead.
void ListReader::bad_value(int c, const std::string& message) {
    free_saved();
    if (c == EOF) {
        free_line();
        in_.hit_eof();
        return;
    }
    if (c != '\n') {
        (void)eat_line();
    }
    free_line();
    raise(message);
}

void ListReader::raise(const std::string& message) {
    in_.status().raise(IoError::kReadValue, message);
}

std::string ListReader::message(std::string_view before, std::string_view after) const {
    std::string text(before);
    text += std::to_string(in_.item_count());
    text += after;
    return text;
}

void ListReader::read_logical(int length) {
    if (parse_repeat()) {
        return;
    }
    int c = to_lower(next_char());
    l_push_char(c);
    int v = 0;
    switch (c) {
        case 't':
        case 'f':
            v = c == 't' ? 1 : 0;
            c = next_char();
            l_push_char(c);
            if (!is_separator(c) && c != EOF) {
                read_possible_name(v, length);
                return;
            }
            unget_char(c);
            break;
        case '.':
            c = to_lower(next_char());
            if (c != 't' && c != 'f') {
                bad_value(c, message("Bad logical value while reading item "));
                return;
            }
            v = c == 't' ? 1 : 0;
            break;
        case '!':
            bad_value(c, message("Bad logical value while reading item "));
            return;
        default:
            if (is_separator(c)) {
                null_value(c);
                return;
            }
            unget_char(c);
            bad_value(c, message("Bad logical value while reading item "));
            return;
    }
    saved_type_ = ItemType::kLogical;
    saved_length_ = static_cast<std::size_t>(length);
    // The rest of the value is ignored, as in .TRUE.
    do {
        c = next_char();
    } while (c != EOF && !is_separator(c));
    unget_char(c);
    eat_separator();
    set_integer(value_.data(), v, length);
    free_line();
}

// possible_name: a T or F with more after it. In namelist input it may be
// the name of an object; elsewhere a parenthesis or an equals sign makes
// the item null and its characters are read again for the next item.
void ListReader::read_possible_name(int v, int length) {
    int c = 0;
    for (int i = 0; i < kNameLength; ++i) {
        c = next_char();
        if (c == '(') {
            l_push_char(c);
            line_buffer_enabled_ = true;
            line_buffer_pos_ = 0;
            return;
        }
        if (is_separator(c)) {
            // The separator is not read again.
            saved_type_ = ItemType::kLogical;
            saved_length_ = static_cast<std::size_t>(length);
            set_integer(value_.data(), v, length);
            free_saved();
            free_line();
            return;
        }
        l_push_char(c);
        if (c == '=') {
            line_buffer_enabled_ = true;
            line_buffer_pos_ = 0;
            return;
        }
    }
    bad_value(c, message("Bad logical value while reading item "));
}

// read_integer: the digits before a '*' are a repeat count.
void ListReader::read_integer(int length) {
    bool negative = false;
    int c = next_char();
    if (c == '-' || c == '+') {
        negative = c == '-';
        c = next_char();
        if (c == EOF) {
            bad_value(c, message("Bad integer for item ", " in list input"));
            return;
        }
    } else if (is_separator(c)) {
        null_value(c);
        return;
    } else if (is_digit(c)) {
        push_char(c);
        c = scan_digits();
        if (c != '*') {
            end_integer(c, length, false);
            return;
        }
        push_char('\0');
        if (convert_integer(-1, false)) {
            return;
        }
        c = next_char();
        if (c == EOF) {
            bad_value(c, message("Bad integer for item ", " in list input"));
            return;
        }
        if (is_separator(c)) {
            null_value(c);
            return;
        }
        if (c == '-' || c == '+') {
            negative = c == '-';
            c = next_char();
        }
    }
    if (!is_digit(c)) {
        bad_value(c, message("Bad integer for item ", " in list input"));
        return;
    }
    push_char(c);
    end_integer(scan_digits(), length, negative);
}

// The end of the digits of an INTEGER, where c follows them.
void ListReader::end_integer(int c, int length, bool negative) {
    if (!is_separator(c) && c != EOF) {
        bad_value(c, message("Bad integer for item ", " in list input"));
        return;
    }
    unget_char(c);
    eat_separator();
    push_char('\0');
    const bool error = convert_integer(length, negative);
    free_saved();
    if (!error) {
        saved_type_ = ItemType::kInteger;
    }
}

// read_character: a string between apostrophes or quotes, which may run
// over records, or one up to a separator.
void ListReader::read_character() {
    int c = next_char();
    if (c == EOF) {
        free_saved();
        free_line();
        in_.hit_eof();
        return;
    }
    if (is_separator(c)) {
        null_value(c);
        return;
    }
    if (c == '"' || c == '\'') {
        read_string(static_cast<char>(c));
        return;
    }
    push_char(c);
    if (!is_digit(c)) {
        read_string(' ');
        return;
    }
    // The digits may be a repeat count.
    c = scan_digits();
    if (is_separator(c) || c == EOF) {
        // A string of digits.
        unget_char(c);
        end_string(next_char());
        return;
    }
    if (c != '*') {
        push_char(c);
        read_string(' ');
        return;
    }
    push_char('\0');
    if (convert_integer(-1, false)) {
        return;
    }
    c = next_char();
    if (c == EOF) {
        free_saved();
        free_line();
        in_.hit_eof();
        return;
    }
    if (is_separator(c)) {
        null_value(c);
        return;
    }
    if (c == '"' || c == '\'') {
        read_string(static_cast<char>(c));
        return;
    }
    push_char(c);
    read_string(' ');
}

// get_string: the rest of a string, which a quote ends, or a separator when
// quote is a blank. A doubled quote stands for one, and the ends of the
// records within quotes are dropped.
void ListReader::read_string(char quote) {
    for (;;) {
        int c = next_char();
        if (c == EOF) {
            end_string(c);
            return;
        }
        if (c == '"' || c == '\'') {
            if (c != quote) {
                push_char(c);
                continue;
            }
            c = next_char();
            if (c == EOF) {
                end_string(c);
                return;
            }
            if (c == quote) {
                push_char(c);
                continue;
            }
            unget_char(c);
            end_string(next_char());
            return;
        }
        if (is_separator(c)) {
            if (quote == ' ') {
                unget_char(c);
                end_string(next_char());
                return;
            }
            if (c != '\n' && c != '\r') {
                push_char(c);
            }
            continue;
        }
        push_char(c);
    }
}

// done_eof: a string must end at a separator.
void ListReader::end_string(int c) {
    if (is_separator(c) || c == EOF) {
        unget_char(c);
        eat_separator();
        saved_type_ = ItemType::kCharacter;
    } else {
        free_saved();
        raise(message("Invalid string input in item "));
    }
    free_line();
}

// read_real: a REAL read straight into dest.
void ListReader::read_real(char* dest, int length) {
    // The labels of libgfortran's read_real that follow its first character.
    enum class Step : std::uint8_t {
        // The digits so far may be a repeat count.
        kRepeatDigits,
        kGotRepeat,
        kGotSign,
        // The first character after a sign or repeat count.
        kFirstDigit,
        kRealLoop,
        kExp1,
        kExp2,
        kDone,
        kBad
    };
    const bool decimal_comma = in_.modes().decimal == Decimal::kComma;
    bool seen_dp = false;
    Step step = Step::kRepeatDigits;
    int c = next_char();
    if (decimal_comma ? c == '.' : c == ';') {
        step = Step::kBad;
    } else {
        if (decimal_comma && c == ',') {
            c = '.';
        }
        if (is_digit(c)) {
            push_char(c);
        } else if (c == '.') {
            push_char(c);
            seen_dp = true;
        } else if (c == '+' || c == '-') {
            step = Step::kGotSign;
        } else if (is_separator(c)) {
            null_value(c);
            return;
        } else if (starts_infnan(c)) {
            read_infnan(c, dest, length);
            return;
        } else {
            step = Step::kBad;
        }
    }
    for (;;) {
        switch (step) {
            case Step::kRepeatDigits:
                c = next_char();
                if (decimal_comma && c == '.') {
                    step = Step::kBad;
                    break;
                }
                if (decimal_comma && c == ',') {
                    c = '.';
                }
                if (is_digit(c)) {
                    push_char(c);
                } else if (c == '.') {
                    if (seen_dp) {
                        step = Step::kBad;
                    } else {
                        seen_dp = true;
                        push_char(c);
                        step = Step::kRealLoop;
                    }
                } else if (is_exponent_letter(c)) {
                    step = Step::kExp1;
                } else if (c == '+' || c == '-') {
                    push_char('e');
                    push_char(c);
                    c = next_char();
                    step = Step::kExp2;
                } else if (c == '*') {
                    push_char('\0');
                    step = Step::kGotRepeat;
                } else {
                    step = is_separator(c) || c == EOF ? Step::kDone : Step::kBad;
                }
                break;
            case Step::kGotRepeat:
                if (convert_integer(-1, false)) {
                    return;
                }
                c = next_char();
                if (c == EOF) {
                    step = Step::kBad;
                } else if (is_separator(c)) {
                    null_value(c);
                    return;
                } else if (c == '-' || c == '+') {
                    step = Step::kGotSign;
                } else {
                    push_char('+');
                    step = Step::kFirstDigit;
                }
                break;
            case Step::kGotSign:
                push_char(c);
                c = next_char();
                step = c == EOF ? Step::kBad : Step::kFirstDigit;
                break;
            case Step::kFirstDigit:
                if (c == ',' && decimal_comma) {
                    c = '.';
                }
                if (!is_digit(c) && c != '.') {
                    if (starts_infnan(c)) {
                        read_infnan(c, dest, length);
                        return;
                    }
                    step = Step::kBad;
                } else if (c == '.' && seen_dp) {
                    step = Step::kBad;
                } else {
                    seen_dp = seen_dp || c == '.';
                    push_char(c);
                    step = Step::kRealLoop;
                }
                break;
            case Step::kRealLoop:
                c = next_char();
                if (c == ',' && decimal_comma) {
                    c = '.';
                }
                if (is_digit(c)) {
                    push_char(c);
                } else if (is_separator(c) || c == EOF) {
                    step = Step::kDone;
                } else if (c == '.') {
                    if (seen_dp) {
                        step = Step::kBad;
                    } else {
                        seen_dp = true;
                        push_char(c);
                    }
                } else if (is_exponent_letter(c)) {
                    step = Step::kExp1;
                } else if (c == '+' || c == '-') {
                    push_char('e');
                    push_char(c);
                    c = next_char();
                    step = Step::kExp2;
                } else {
                    step = Step::kBad;
                }
                break;
            case Step::kExp1:
                push_char('e');
                c = next_char();
                if (c == EOF) {
                    step = Step::kBad;
                    break;
                }
                if (c != '+' && c != '-') {
                    push_char('+');
                } else {
                    push_char(c);
                    c = next_char();
                }
                step = Step::kExp2;
                break;
            case Step::kExp2:
                if (!is_digit(c)) {
                    step = Step::kBad;
                    break;
                }
                push_char(c);
                c = scan_digits();
                step = is_separator(c) || c == EOF ? Step::kDone : Step::kBad;
                break;
            case Step::kDone: {
                unget_char(c);
                eat_separator();
                push_char('\0');
                const bool error = convert_real(in_, dest, saved_.c_str(), length);
                free_saved();
                if (!error) {
                    saved_type_ = ItemType::kReal;
                }
                return;
            }
            case Step::kBad:
                bad_value(c, message("Bad real number in item ", " of list input"));
                return;
        }
    }
}

// The inf_nan label of read_real: INF, INFINITY, NAN or NAN(...), in either
// case, after an optional sign.
void ListReader::read_infnan(int c, char* dest, int length) {
    const auto next_is = [&](char lower) {
        c = next_char();
        return to_lower(c) == lower;
    };
    const bool is_inf = c == 'i' || c == 'I';
    bool match = false;
    if (is_inf) {
        match = next_is('n') && next_is('f');
        if (match) {
            c = next_char();
            if (!is_separator(c) && c != EOF) {
                match = to_lower(c) == 'i' && next_is('n') && next_is('i') && next_is('t') &&
                        next_is('y');
                if (match) {
                    c = next_char();
                }
            }
        }
    } else {
        match = next_is('a') && next_is('n');
        if (match) {
            c = next_char();
            if (c == '(') {
                // libgfortran never stops here at the end of a file.
                for (c = next_char(); c != ')'; c = next_char()) {
                    if (is_separator(c) || c == EOF) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    c = next_char();
                }
            }
        }
    }
    if (!match || (!is_separator(c) && c != EOF)) {
        bad_value(c, message("Bad real number in item ", " of list input"));
        return;
    }
    saved_ += is_inf ? "inf" : "nan";
    free_line();
    unget_char(c);
    eat_separator();
    push_char('\0');
    convert_infnan(dest, saved_.c_str(), length);
    free_saved();
    saved_type_ = ItemType::kReal;
}

// check_type: a repeated value must suit the next item.
bool ListReader::check_type(ItemType type, int kind) {
    if (saved_type_ && *saved_type_ != type) {
        std::string text = "Read type ";
        text += type_name(*saved_type_);
        text += " where ";
        text += type_name(type);
        text += " was expected for item ";
        text += std::to_string(in_.item_count());
        free_line();
        raise(text);
        return true;
    }
    if (!saved_type_ || *saved_type_ == ItemType::kCharacter) {
        return false;
    }
    if (saved_length_ != static_cast<std::size_t>(kind)) {
        std::string text = "Read kind ";
        text += std::to_string(saved_length_);
        text += ' ';
        text += type_name(*saved_type_);
        text += " where kind ";
        text += std::to_string(kind);
        text += " is required for item ";
        text += std::to_string(in_.item_count());
        free_line();
        raise(text);
        return true;
    }
    return false;
}

// l_push_char: libgfortran writes past the end of its buffer, where this
// drops the character.
void ListReader::l_push_char(int c) {
    if (!line_buffer_allocated_) {
        line_buffer_.fill('\0');
        line_buffer_allocated_ = true;
    }
    if (line_buffer_pos_ < line_buffer_.size()) {
        line_buffer_[line_buffer_pos_++] = static_cast<char>(c);
    }
}

void ListReader::free_line() {
    line_buffer_pos_ = 0;
    line_buffer_enabled_ = false;
    line_buffer_allocated_ = false;
}

}  // namespace barracuda::fortran::detail
