// The edit descriptors of formatted input, after libgfortran's io/read.c.

#include "fortran/read_edit.hpp"

#include <locale.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <limits>
#include <string>
#include <string_view>

namespace barracuda::fortran::detail {

namespace {

constexpr int kExponentLimit = 10000;
constexpr int kDecimalRadix = 10;

// gfc_strtod reads numbers in the C locale, whatever the program's is.
locale_t c_locale() {
    static const locale_t locale = ::newlocale(LC_ALL_MASK, "C", nullptr);
    return locale;
}

template <typename T>
void store(char* dest, T value) {
    const auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
    std::copy(bytes.begin(), bytes.end(), dest);
}

void store_real(char* dest, double value, int kind) {
    if (kind == 4) {
        store(dest, static_cast<float>(value));
    } else {
        store(dest, value);
    }
}

constexpr bool is_digit(char c) {
    return c >= '0' && c <= '9';
}
constexpr bool is_alnum(char c) {
    return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
constexpr char to_lower(char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

// si_max: HUGE of the integer kind.
std::uint64_t si_max(int kind) {
    switch (kind) {
        case 1:
            return std::numeric_limits<std::int8_t>::max();
        case 4:
            return std::numeric_limits<std::int32_t>::max();
        default:
            return std::numeric_limits<std::int64_t>::max();
    }
}

const char* eat_leading_spaces(std::size_t* width, const char* p) {
    while (*width != 0 && *p == ' ') {
        --*width;
        ++p;
    }
    return p;
}

// next_char: the next character of the field, or NUL at its end. A blank
// stays a blank, as the blank status of a statement is never unspecified.
char next_char(const char** p, std::size_t* w) {
    if (*w == 0) {
        return '\0';
    }
    const char c = **p;
    ++*p;
    --*w;
    return c;
}

void bad_integer(Input& in) {
    in.status().raise(IoError::kReadValue, "Bad value during integer read");
    in.abandon_record();
}

void integer_overflow(Input& in) {
    in.status().raise(IoError::kReadOverflow, "Value overflowed during integer read");
    in.abandon_record();
}

void bad_float(Input& in) {
    in.status().raise(IoError::kReadValue, "Bad value during floating point read");
    in.abandon_record();
}

// read_default_char1: the field, its rightmost characters when it is
// longer than the item, blank-padded when it is shorter.
void read_default_char1(Input& in, char* p, std::size_t len, std::size_t width) {
    const char* s = in.read_block(&width);
    if (s == nullptr) {
        return;
    }
    if (width > len) {
        s += width - len;
    }
    const std::size_t m = std::min(width, len);
    std::copy_n(s, m, p);
    if (len > width) {
        std::fill_n(p + m, len - width, ' ');
    }
}

// The INF, INFINITY and NAN forms of read_f, with an optional parenthesized
// suffix after NAN. buffer holds the sign; w >= 3 and p is at the letter.
void read_infnan(Input& in, char* dest, int kind, std::string& buffer, const char* p,
                 std::size_t w) {
    int seen_paren = 0;
    const std::size_t save = buffer.size();
    const Blank blank = in.modes().blank;
    for (; w > 0; --w, ++p) {
        char out = to_lower(*p);
        switch (*p) {
            case ' ':
                if (blank == Blank::kZero) {
                    out = '0';
                    break;
                }
                out = '\0';
                if (seen_paren == 1) {
                    bad_float(in);
                    return;
                }
                break;
            case '(':
                seen_paren++;
                out = '\0';
                break;
            case ')':
                if (seen_paren++ != 1) {
                    bad_float(in);
                    return;
                }
                break;
            default:
                if (!is_alnum(out)) {
                    bad_float(in);
                    return;
                }
        }
        buffer += out;
    }
    if (seen_paren != 0 && seen_paren != 2) {
        bad_float(in);
        return;
    }
    // The name ends at the first NUL, as strcmp sees it.
    const std::string_view name(buffer.c_str() + save);
    if (name == "inf" || name == "infinity") {
        if (seen_paren != 0) {
            bad_float(in);
            return;
        }
    } else if (name != "nan") {
        bad_float(in);
        return;
    }
    convert_infnan(dest, buffer.c_str(), kind);
}

}  // namespace

void set_integer(char* dest, std::int64_t value, int kind) {
    switch (kind) {
        case 1:
            store(dest, static_cast<std::int8_t>(value));
            break;
        case 4:
            store(dest, static_cast<std::int32_t>(value));
            break;
        default:
            store(dest, value);
            break;
    }
}

bool convert_real(Input& in, char* dest, const char* buffer, int kind) {
    int round_mode = FE_TONEAREST;
    switch (in.modes().round) {
        case Round::kUp:
            round_mode = FE_UPWARD;
            break;
        case Round::kDown:
            round_mode = FE_DOWNWARD;
            break;
        case Round::kZero:
            round_mode = FE_TOWARDZERO;
            break;
        default:
            // COMPATIBLE and PROCESSOR_DEFINED round to nearest.
            break;
    }
    const int old_round_mode = std::fegetround();
    (void)std::fesetround(round_mode);
    char* end = nullptr;
    if (kind == 4) {
        store(dest, ::strtof_l(buffer, &end, c_locale()));
    } else {
        store(dest, ::strtod_l(buffer, &end, c_locale()));
    }
    (void)std::fesetround(old_round_mode);
    if (end == buffer) {
        in.status().raise(IoError::kReadValue, "Error during floating point read");
        in.abandon_record();
        return true;
    }
    return false;
}

void convert_infnan(char* dest, const char* buffer, int kind) {
    const char* s = buffer;
    bool plus = true;
    if (*s == '+') {
        ++s;
    } else if (*s == '-') {
        ++s;
        plus = false;
    }
    const double value = *s == 'i' ? std::numeric_limits<double>::infinity()
                                   : std::numeric_limits<double>::quiet_NaN();
    store_real(dest, plus ? value : -value, kind);
}

void read_a(Input& in, const FormatNode& f, char* dest, std::size_t length) {
    // A without a width takes the length of the item.
    const std::size_t w = f.w == -1 ? length : static_cast<std::size_t>(f.w);
    in.set_read_comma(false);
    read_default_char1(in, dest, length, w);
    in.set_read_comma(in.modes().decimal != Decimal::kComma);
}

void read_l(Input& in, const FormatNode& f, char* dest, int kind) {
    auto w = static_cast<std::size_t>(f.w);
    const char* p = in.read_block(&w);
    if (p == nullptr) {
        return;
    }
    // libgfortran looks past an empty field; nothing there is a value.
    bool bad = w == 0;
    while (!bad && *p == ' ') {
        bad = --w == 0;
        ++p;
    }
    if (!bad && *p == '.') {
        bad = --w == 0;
        ++p;
    }
    if (!bad) {
        switch (*p) {
            case 't':
            case 'T':
                set_integer(dest, 1, kind);
                return;
            case 'f':
            case 'F':
                set_integer(dest, 0, kind);
                return;
            default:
                break;
        }
    }
    in.status().raise(IoError::kReadValue, "Bad value on logical read");
    in.abandon_record();
}

void read_decimal(Input& in, const FormatNode& f, char* dest, int kind) {
    auto w = static_cast<std::size_t>(f.w);
    const char* p = in.read_block(&w);
    if (p == nullptr) {
        return;
    }
    p = eat_leading_spaces(&w, p);
    if (w == 0) {
        set_integer(dest, 0, kind);
        return;
    }
    bool negative = false;
    if (*p == '-' || *p == '+') {
        negative = *p == '-';
        ++p;
        if (--w == 0) {
            bad_integer(in);
            return;
        }
    }
    std::uint64_t maxv = si_max(kind);
    if (negative) {
        maxv++;
    }
    const std::uint64_t maxv_10 = maxv / kDecimalRadix;
    std::uint64_t value = 0;
    for (;;) {
        char c = next_char(&p, &w);
        if (c == '\0') {
            break;
        }
        if (c == ' ') {
            if (in.modes().blank == Blank::kNull) {
                while (w > 0 && *p == ' ') {
                    ++p;
                    --w;
                }
                continue;
            }
            if (in.modes().blank == Blank::kZero) {
                c = '0';
            }
        }
        if (!is_digit(c)) {
            bad_integer(in);
            return;
        }
        if (value > maxv_10) {
            integer_overflow(in);
            return;
        }
        const auto digit = static_cast<std::uint64_t>(c - '0');
        value *= kDecimalRadix;
        if (value > maxv - digit) {
            integer_overflow(in);
            return;
        }
        value += digit;
    }
    set_integer(dest, static_cast<std::int64_t>(negative ? 0 - value : value), kind);
}

void read_radix(Input& in, const FormatNode& f, char* dest, int kind, int radix) {
    auto w = static_cast<std::size_t>(f.w);
    const char* p = in.read_block(&w);
    if (p == nullptr) {
        return;
    }
    p = eat_leading_spaces(&w, p);
    if (w == 0) {
        set_integer(dest, 0, kind);
        return;
    }
    const std::uint64_t maxv = 2 * si_max(kind) + 1;
    const std::uint64_t maxv_r = maxv / static_cast<std::uint64_t>(radix);
    bool negative = false;
    if (*p == '-' || *p == '+') {
        negative = *p == '-';
        ++p;
        if (--w == 0) {
            bad_integer(in);
            return;
        }
    }
    std::uint64_t value = 0;
    for (;;) {
        char c = next_char(&p, &w);
        if (c == '\0') {
            break;
        }
        if (c == ' ') {
            if (in.modes().blank == Blank::kNull) {
                continue;
            }
            if (in.modes().blank == Blank::kZero) {
                c = '0';
            }
        }
        int digit = -1;
        if (is_digit(c)) {
            digit = c - '0';
        } else if (radix == 16 && c >= 'a' && c <= 'f') {
            digit = c - 'a' + kDecimalRadix;
        } else if (radix == 16 && c >= 'A' && c <= 'F') {
            digit = c - 'A' + kDecimalRadix;
        }
        if (digit < 0 || digit >= radix) {
            bad_integer(in);
            return;
        }
        if (value > maxv_r) {
            integer_overflow(in);
            return;
        }
        // No digit can then pass maxv, as both maxv + 1 and the radix are
        // powers of two, so libgfortran's second check never fires.
        value *= static_cast<std::uint64_t>(radix);
        value += static_cast<std::uint64_t>(digit);
    }
    set_integer(dest, static_cast<std::int64_t>(negative ? 0 - value : value), kind);
}

// read_f: the field rewritten as a clean number for strtod, with the
// implied decimal point and the scale factor in its exponent.
void read_f(Input& in, const FormatNode& f, char* dest, int kind) {
    auto w = static_cast<std::size_t>(f.w);
    const char* p = in.read_block(&w);
    if (p == nullptr) {
        return;
    }
    p = eat_leading_spaces(&w, p);
    if (w == 0) {
        store_real(dest, 0.0, kind);
        return;
    }
    std::string buffer;
    buffer.reserve(w + 11);
    if (*p == '-' || *p == '+') {
        if (*p == '-') {
            buffer += '-';
        }
        ++p;
        --w;
    }
    p = eat_leading_spaces(&w, p);
    if (w == 0) {
        store_real(dest, 0.0, kind);
        return;
    }
    if (w >= 3 && (*p == 'i' || *p == 'I' || *p == 'n' || *p == 'N')) {
        read_infnan(in, dest, kind, buffer, p, w);
        return;
    }
    const Blank blank = in.modes().blank;
    const Decimal decimal = in.modes().decimal;
    bool seen_dp = false;
    bool seen_int_digit = false;
    bool seen_dec_digit = false;
    bool has_exponent = false;
    auto digit = [&](char c) {
        buffer += c;
        (seen_dp ? seen_dec_digit : seen_int_digit) = true;
    };
    for (; w > 0 && !has_exponent; ++p, --w) {
        switch (*p) {
            case ',':
            case '.':
                if ((*p == ',') != (decimal == Decimal::kComma) || seen_dp) {
                    bad_float(in);
                    return;
                }
                if (!seen_int_digit) {
                    buffer += '0';
                }
                buffer += '.';
                seen_dp = true;
                break;
            case ' ':
                if (blank == Blank::kZero) {
                    digit('0');
                }
                break;
            case '0':
            case '1':
            case '2':
            case '3':
            case '4':
            case '5':
            case '6':
            case '7':
            case '8':
            case '9':
                digit(*p);
                break;
            case '-':
            case '+':
                // The sign starts the exponent and stays in the field.
                has_exponent = true;
                ++w;
                --p;
                break;
            case 'e':
            case 'E':
            case 'd':
            case 'D':
            case 'q':
            case 'Q':
                has_exponent = true;
                break;
            default:
                bad_float(in);
                return;
        }
    }
    std::int64_t exponent = -in.modes().scale_factor;
    if (has_exponent) {
        p = eat_leading_spaces(&w, p);
        std::int64_t exponent_sign = 1;
        if (w > 0 && (*p == '-' || *p == '+')) {
            if (*p == '-') {
                exponent_sign = -1;
            }
            ++p;
            --w;
        }
        // A digit string is required.
        if (w == 0) {
            bad_float(in);
            return;
        }
        exponent = 0;
        for (; w > 0; ++p, --w) {
            if (*p == ' ') {
                if (blank == Blank::kZero) {
                    exponent *= kDecimalRadix;
                }
            } else if (!is_digit(*p)) {
                bad_float(in);
                return;
            } else {
                exponent = exponent * kDecimalRadix + (*p - '0');
            }
            if (exponent >= kExponentLimit * std::int64_t{kDecimalRadix}) {
                // Past any exponent that can pass the check below.
                exponent = kExponentLimit * std::int64_t{kDecimalRadix};
            }
        }
        exponent *= exponent_sign;
    }
    // Without a decimal point, the last d digits are the fraction.
    if (!seen_dp) {
        exponent -= f.d;
    }
    // "1." ends in a fraction digit, and "E+NN" has a significand of 0.
    if (!seen_dec_digit && (seen_dp || !seen_int_digit)) {
        buffer += '0';
    }
    if (exponent != 0) {
        buffer += 'e';
        if (exponent < 0) {
            buffer += '-';
            exponent = -exponent;
        }
        if (exponent >= kExponentLimit) {
            bad_float(in);
            return;
        }
        std::array<char, 4> digits{};
        for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
            *it = static_cast<char>('0' + exponent % kDecimalRadix);
            exponent /= kDecimalRadix;
        }
        buffer.append(digits.data(), digits.size());
    }
    (void)convert_real(in, dest, buffer.c_str(), kind);
}

}  // namespace barracuda::fortran::detail
