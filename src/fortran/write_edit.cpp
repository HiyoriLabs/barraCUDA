#include "fortran/write_edit.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "fortran/write_float.hpp"

namespace barracuda::fortran::detail {

namespace {

// extract_int and extract_uint for the kinds of SWAN's items.
std::int64_t extract_int(const char* source, int len) {
    switch (len) {
        case 1: {
            std::int8_t value = 0;
            std::memcpy(&value, source, sizeof value);
            return value;
        }
        case 4: {
            std::int32_t value = 0;
            std::memcpy(&value, source, sizeof value);
            return value;
        }
        default: {
            std::int64_t value = 0;
            std::memcpy(&value, source, sizeof value);
            return value;
        }
    }
}

std::uint64_t extract_uint(const char* source, int len) {
    switch (len) {
        case 1:
            return static_cast<std::uint8_t>(extract_int(source, len));
        case 4:
            return static_cast<std::uint32_t>(extract_int(source, len));
        default:
            return static_cast<std::uint64_t>(extract_int(source, len));
    }
}

enum class SignMark : std::uint8_t { kNone, kMinus, kPlus };

SignMark calculate_sign(const EditModes& modes, bool negative) {
    if (negative) {
        return SignMark::kMinus;
    }
    return modes.sign == Sign::kPlus ? SignMark::kPlus : SignMark::kNone;
}

// btoa, otoa and xtoa: the digits of n in base 2**bits.
std::string unsigned_digits(std::uint64_t n, int bits) {
    if (n == 0) {
        return "0";
    }
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1;
    std::string digits;
    while (n != 0) {
        const auto digit = static_cast<int>(n & mask);
        digits += static_cast<char>(digit > 9 ? 'A' + digit - 10 : '0' + digit);
        n >>= bits;
    }
    std::reverse(digits.begin(), digits.end());
    return digits;
}

// write_boz. libgfortran passes the value as an int, so only its low 32
// bits decide whether it is zero.
void write_boz(Output& out, const FormatNode& f, const std::string& q, std::uint64_t value) {
    int w = f.w;
    const int m = f.d;
    if (m == 0 && static_cast<std::uint32_t>(value) == 0) {
        if (w == 0) {
            w = 1;
        }
        char* p = out.write_block(static_cast<std::size_t>(w));
        if (p != nullptr) {
            std::memset(p, ' ', static_cast<std::size_t>(w));
        }
        return;
    }
    const auto digits = static_cast<int>(q.size());
    if (w == 0) {
        w = std::max(digits, m);
    }
    char* p = out.write_block(static_cast<std::size_t>(w));
    if (p == nullptr) {
        return;
    }
    const int nzero = digits < m ? m - digits : 0;
    const int nblank = w - (nzero + digits);
    if (nblank < 0) {
        std::memset(p, '*', static_cast<std::size_t>(w));
        return;
    }
    std::memset(p, ' ', static_cast<std::size_t>(nblank));
    p += nblank;
    std::memset(p, '0', static_cast<std::size_t>(nzero));
    p += nzero;
    std::copy_n(q.data(), q.size(), p);
}

void put_field(Output& out, const std::string& field) {
    char* p = out.write_block(field.size());
    if (p != nullptr) {
        std::copy_n(field.data(), field.size(), p);
    }
}

}  // namespace

std::string_view type_name(ItemType type) {
    switch (type) {
        case ItemType::kInteger:
            return "INTEGER";
        case ItemType::kLogical:
            return "LOGICAL";
        case ItemType::kReal:
            return "REAL";
        case ItemType::kCharacter:
            break;
    }
    return "CHARACTER";
}

void write_a(Output& out, const FormatNode& f, const char* source, std::size_t len) {
    // The length of A is in w; a zero one only comes from G0.
    const std::size_t wlen =
        f.w < 0 || (f.format == Token::kG && f.w == 0) ? len : static_cast<std::size_t>(f.w);
    char* p = out.write_block(wlen);
    if (p == nullptr) {
        return;
    }
    if (wlen < len) {
        std::memcpy(p, source, wlen);
    } else {
        std::memset(p, ' ', wlen - len);
        std::memcpy(p + wlen - len, source, len);
    }
}

void write_l(Output& out, const FormatNode& f, const char* source, int kind) {
    const int wlen = f.format == Token::kG && f.w == 0 ? 1 : f.w;
    char* p = out.write_block(static_cast<std::size_t>(wlen));
    if (p == nullptr) {
        return;
    }
    const std::int64_t n = extract_int(source, kind);
    std::memset(p, ' ', static_cast<std::size_t>(wlen - 1));
    p[wlen - 1] = n != 0 ? 'T' : 'F';
}

// write_decimal.
void write_i(Output& out, const FormatNode& f, const char* source, int kind) {
    int w = f.w;
    const int m = f.format == Token::kG ? -1 : f.d;
    const std::int64_t n = extract_int(source, kind);
    if (m == 0 && n == 0) {
        if (w == 0) {
            w = 1;
        }
        char* p = out.write_block(static_cast<std::size_t>(w));
        if (p != nullptr) {
            std::memset(p, ' ', static_cast<std::size_t>(w));
        }
        return;
    }
    const EditModes& modes = out.modes();
    const SignMark sign = calculate_sign(modes, n < 0);
    // Unsigned negation keeps the most negative value.
    const std::uint64_t absn =
        n < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(n) : static_cast<std::uint64_t>(n);
    const int nsign = sign == SignMark::kNone ? 0 : 1;
    const std::string q = std::to_string(absn);
    const auto digits = static_cast<int>(q.size());
    if (w == 0) {
        w = std::max(digits, m) + nsign;
    }
    char* p = out.write_block(static_cast<std::size_t>(w));
    if (p == nullptr) {
        return;
    }
    const int nzero = digits < m ? m - digits : 0;
    const int nblank = w - (nsign + nzero + digits);
    if (nblank < 0) {
        std::memset(p, '*', static_cast<std::size_t>(w));
        return;
    }
    std::memset(p, ' ', static_cast<std::size_t>(nblank));
    p += nblank;
    if (sign == SignMark::kPlus) {
        *p++ = '+';
    } else if (sign == SignMark::kMinus) {
        *p++ = '-';
    }
    std::memset(p, '0', static_cast<std::size_t>(nzero));
    p += nzero;
    std::copy_n(q.data(), q.size(), p);
}

void write_b(Output& out, const FormatNode& f, const char* source, int kind) {
    const std::uint64_t n = extract_uint(source, kind);
    write_boz(out, f, unsigned_digits(n, 1), n);
}

void write_o(Output& out, const FormatNode& f, const char* source, int kind) {
    const std::uint64_t n = extract_uint(source, kind);
    write_boz(out, f, unsigned_digits(n, 3), n);
}

void write_z(Output& out, const FormatNode& f, const char* source, int kind) {
    const std::uint64_t n = extract_uint(source, kind);
    write_boz(out, f, unsigned_digits(n, 4), n);
}

void write_float(Output& out, const FormatNode& f, const char* source, int kind) {
    put_field(out, float_field(f, out.modes(), out.status(), RealValue{source, kind}));
}

void write_real_w0(Output& out, const FormatNode& f, const char* source, int kind) {
    put_field(out, float_field_w0(f, out.modes(), out.status(), RealValue{source, kind}));
}

void write_x(Output& out, int len, int nspaces) {
    char* p = out.write_block(static_cast<std::size_t>(len));
    if (p == nullptr) {
        return;
    }
    if (nspaces > 0 && len - nspaces >= 0) {
        std::memset(p + (len - nspaces), ' ', static_cast<std::size_t>(nspaces));
    }
}

void write_constant_string(Output& out, const FormatNode& f, std::string_view format_text) {
    int length = f.w;
    if (length == 0) {
        return;
    }
    char* p = out.write_block(static_cast<std::size_t>(length));
    if (p == nullptr) {
        return;
    }
    std::size_t q = f.string;
    const char delimiter = format_text[q - 1];
    for (; length > 0; length--) {
        const char c = format_text[q++];
        *p++ = c;
        if (c == delimiter && c != 'H' && c != 'h') {
            q++;
        }
    }
}

}  // namespace barracuda::fortran::detail
