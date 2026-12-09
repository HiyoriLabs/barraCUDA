#include "fortran/write_float.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace barracuda::fortran::detail {

namespace {

enum class SignMark : std::uint8_t { kNone, kMinus, kPlus };

// calculate_sign. A processor-defined sign is none, as options.optional_plus
// is 0.
SignMark calculate_sign(const EditModes& modes, bool negative) {
    if (negative) {
        return SignMark::kMinus;
    }
    return modes.sign == Sign::kPlus ? SignMark::kPlus : SignMark::kNone;
}

// Whether libgfortran rounds the digits itself rather than leave it to
// snprintf.
bool own_rounding(Round round) {
    return round != Round::kUnspecified && round != Round::kProcDefined;
}

// atoi, which cert-err34-c rejects.
int c_atoi(const char* text) {
    return static_cast<int>(std::strtol(text, nullptr, 10));
}

bool is_odd_digit(char c) {
    return c == '1' || c == '3' || c == '5' || c == '7' || c == '9';
}

// determine_precision: the digits snprintf prints, except for EN. For G it
// only sizes the buffer.
int determine_precision(EditModes& modes, const FormatNode& f, int len) {
    int precision = f.d;
    switch (f.format) {
        case Token::kF:
        case Token::kG:
            precision += modes.scale_factor;
            break;
        case Token::kEs:
            break;
        case Token::kE:
        case Token::kD:
            if (modes.scale_factor <= 0) {
                precision += modes.scale_factor - 1;
            }
            break;
        default:
            return -1;
    }
    // A large negative scale factor leaves the rounding to libgfortran.
    if (precision < 0 && !own_rounding(modes.round)) {
        modes.round = Round::kNearest;
    }
    // Guard digits for that rounding.
    if (own_rounding(modes.round)) {
        precision += 2 * len + 4;
        if (precision < 0) {
            precision = 0;
        }
    }
    return precision;
}

// calculate_exp_4 and calculate_exp_8: 10**d in the kind's arithmetic.
template <typename T>
T calculate_exp(int d) {
    T r = 1;
    for (int i = 0; i < (d >= 0 ? d : -d); i++) {
        r *= 10;
    }
    if (d < 0) {
        r = static_cast<T>(1.0 / static_cast<double>(r));
    }
    return r;
}

// EN_PREC and determine_en_precision: the digits of an EN field, which has
// one to three before the decimal point.
template <typename T>
int determine_en_precision(const EditModes& modes, const FormatNode& f, T value, int len) {
    if (!std::isfinite(value)) {
        return -1;
    }
    std::array<char, 10> buffer{};
    (void)std::snprintf(buffer.data(), buffer.size(), "%+-#.*e", 0, static_cast<double>(value));
    int e = c_atoi(&buffer[4]);
    // A value that rounds up to the next power of ten has its exponent.
    if (buffer[1] == '1') {
        T tmp = calculate_exp<T>(-e) * value;
        tmp = T{1} - (tmp < 0 ? -tmp : tmp);
        if (tmp > 0) {
            e = e - 1;
        }
    }
    int nbefore = e % 3;
    if (nbefore < 0) {
        nbefore = 3 + nbefore;
    }
    int precision = f.d + nbefore;
    if (own_rounding(modes.round)) {
        precision += 2 * len + 4;
    }
    return precision;
}

// size_from_kind: the field width, or the widest F0 field, plus the NUL.
int size_from_kind(const FormatNode& f, int kind) {
    if (f.format == Token::kF && f.w == 0) {
        return kind == 4 ? 38 + 3 : 308 + 3;
    }
    return f.w + 1;
}

// The buffer snprintf prints the digits into, limited to the size that
// libgfortran gives it. Bytes past the printed ones read as zeros.
class DigitBuffer {
public:
    explicit DigitBuffer(int size)
        : size_(size > 0 ? static_cast<std::size_t>(size) : 0), bytes_(size_ + kSlack, '\0') {}

    // DTOA and FDTOA: "%+-#.*e" or "%+-#.*f", returning what snprintf
    // returns.
    int print(int precision, double value, bool fixed) {
        const int printed = fixed
                                ? std::snprintf(bytes_.data(), size_, "%+-#.*f", precision, value)
                                : std::snprintf(bytes_.data(), size_, "%+-#.*e", precision, value);
        if (printed > 0 && static_cast<std::size_t>(printed) + kSlack > bytes_.size()) {
            bytes_.resize(static_cast<std::size_t>(printed) + kSlack, '\0');
        }
        return printed;
    }

    char* data() { return bytes_.data(); }
    [[nodiscard]] std::size_t size() const { return size_; }

private:
    static constexpr std::size_t kSlack = 64;

    std::size_t size_;
    std::vector<char> bytes_;
};

// build_float_string: the field from the digits snprintf printed. It keeps
// libgfortran's pointer walk over the buffer, which rounding may extend one
// byte to the left.
std::string build_float_string(const EditModes& modes, IoStatus& status, const FormatNode& f,
                               DigitBuffer& digit_buffer, int nprinted, int precision,
                               bool sign_bit, bool zero_flag, int npad) {
    char* const buffer = digit_buffer.data();
    const Token ft = f.format;
    int w = f.w;
    const int d = f.d;
    const int p = modes.scale_factor;
    char rchar = '5';
    char expchar = 0;
    int nbefore = 0;
    int nzero = 0;
    int nafter = 0;
    int i = 0;

    SignMark sign = calculate_sign(modes, sign_bit);
    int ndigits = ft == Token::kF ? nprinted - 2 : precision + 1;
    int e = ft != Token::kF ? c_atoi(&buffer[ndigits + 3]) + 1 : 0;
    if (zero_flag) {
        e = 0;
    }
    char* digits = nullptr;
    if (ft != Token::kF) {
        buffer[2] = buffer[1];
        digits = &buffer[2];
    } else {
        digits = &buffer[1];
    }

    switch (ft) {
        case Token::kF:
            nbefore = ndigits - precision;
            if (w > 0 && nbefore > static_cast<int>(digit_buffer.size())) {
                return std::string(static_cast<std::size_t>(w), '*');
            }
            digits[nbefore] = '.';
            if (p > 0) {
                std::memmove(digits + nbefore, digits + nbefore + 1, static_cast<std::size_t>(p));
                digits[nbefore + p] = '.';
                nbefore += p;
                nafter = d;
                nzero = 0;
            } else if (p < 0) {
                if (nbefore + p >= 0) {
                    nzero = 0;
                    std::memmove(digits + nbefore + p + 1, digits + nbefore + p,
                                 static_cast<std::size_t>(-p));
                    nbefore += p;
                    digits[nbefore] = '.';
                    nafter = d;
                } else {
                    nzero = -(nbefore + p);
                    std::memmove(digits + 1, digits, static_cast<std::size_t>(nbefore));
                    nafter = d - nzero;
                    if (nafter == 0 && d > 0) {
                        std::memmove(digits + 1, digits, static_cast<std::size_t>(ndigits - 1));
                        digits[1] = '0';
                        nafter = 1;
                        nzero = d - 1;
                    } else if (nafter < 0) {
                        // Digits of 0...01 round towards infinity correctly.
                        for (i = 0; i < ndigits; i++) {
                            digits[i] = '0';
                        }
                        digits[ndigits - 1] = '1';
                        nafter = d;
                        nzero = 0;
                    }
                    nbefore = 0;
                }
            } else {
                nzero = 0;
                nafter = d;
            }
            while (digits[0] == '0' && nbefore > 0) {
                digits++;
                nbefore--;
                ndigits--;
            }
            expchar = 0;
            // Rounding here needs the fraction next to the integer part.
            if (own_rounding(modes.round)) {
                std::memmove(digits + nbefore, digits + nbefore + 1,
                             static_cast<std::size_t>(ndigits - nbefore));
            }
            break;
        case Token::kE:
        case Token::kD:
            if (d < 0 && p == 0) {
                status.raise(IoError::kFormat,
                             "Precision not greater than zero in format specifier 'E' or 'D'");
                return {};
            }
            if (p <= -d || p >= d + 2) {
                status.raise(IoError::kFormat,
                             "Scale factor out of range in format specifier 'E' or 'D'");
                return {};
            }
            if (!zero_flag) {
                e -= p;
            }
            if (p < 0) {
                nbefore = 0;
                nzero = -p;
                nafter = d + p;
            } else if (p > 0) {
                nbefore = p;
                nzero = 0;
                nafter = (d - p) + 1;
            } else {
                nbefore = 0;
                nzero = 0;
                nafter = d;
            }
            expchar = ft == Token::kE ? 'E' : 'D';
            break;
        case Token::kEn:
            // An exponent that is a multiple of three, with one to three
            // digits before the decimal point.
            if (!zero_flag) {
                e--;
            }
            if (e >= 0) {
                nbefore = e % 3;
            } else {
                nbefore = (-e) % 3;
                if (nbefore != 0) {
                    nbefore = 3 - nbefore;
                }
            }
            e -= nbefore;
            nbefore++;
            nzero = 0;
            nafter = d;
            expchar = 'E';
            break;
        case Token::kEs:
            if (!zero_flag) {
                e--;
            }
            nbefore = 1;
            nzero = 0;
            nafter = d;
            expchar = 'E';
            break;
        default:
            return {};
    }

    enum class Rounding : std::uint8_t { kSkip, kUpDown, kRound };
    Rounding rounding = Rounding::kSkip;
    if (!zero_flag) {
        switch (modes.round) {
            case Round::kUp:
                rounding = sign_bit ? Rounding::kSkip : Rounding::kUpDown;
                break;
            case Round::kDown:
                rounding = sign_bit ? Rounding::kUpDown : Rounding::kSkip;
                break;
            case Round::kNearest:
                // Compatible rounding, except that a tie, a 5 followed by
                // zeros only, rounds to even.
                rounding = Rounding::kRound;
                i = nafter + nbefore;
                if (digits[i] == '5') {
                    bool tie = true;
                    for (i++; i < ndigits; i++) {
                        if (digits[i] != '0') {
                            tie = false;
                            break;
                        }
                    }
                    if (tie && !is_odd_digit(digits[nafter + nbefore - 1])) {
                        rounding = Rounding::kSkip;
                    }
                }
                break;
            case Round::kCompatible:
                rounding = Rounding::kRound;
                break;
            default:
                break;
        }
    }
    if (rounding == Rounding::kUpDown) {
        rchar = '0';
        if (ft != Token::kF && ft != Token::kEn && w > 0 && d == 0 && p == 0) {
            nbefore = 1;
        }
        rounding = Rounding::kSkip;
        for (i = nbefore + nafter; i < ndigits; i++) {
            if (digits[i] != '0') {
                rounding = Rounding::kRound;
                break;
            }
        }
    }
    if (rounding == Rounding::kRound) {
        if (nbefore + nafter == 0) {
            ndigits = 0;
            if (digits[0] >= rchar) {
                nbefore = 1;
                digits--;
                digits[0] = '1';
                ndigits = 1;
            }
        } else if (nbefore + nafter < ndigits) {
            i = ndigits = nbefore + nafter;
            if (digits[i] >= rchar) {
                for (i--; i >= 0; i--) {
                    if (digits[i] != '9') {
                        digits[i]++;
                        break;
                    }
                    digits[i] = '0';
                }
                if (i < 0) {
                    // The carry overflowed into the byte before the digits.
                    digits--;
                    digits[0] = '1';
                    if (ft == Token::kF) {
                        if (nzero > 0) {
                            nzero--;
                            nafter++;
                        } else {
                            nbefore++;
                        }
                    } else if (ft == Token::kEn) {
                        nbefore++;
                        if (nbefore == 4) {
                            nbefore = 1;
                            e += 3;
                        }
                    } else {
                        e++;
                    }
                }
            }
        }
    }

    // The width of the exponent, letter included.
    const bool explicit_exponent =
        (ft == Token::kD || ft == Token::kE || ft == Token::kEn || ft == Token::kEs) &&
        f.pushed == Token::kNone;
    int edigits = 0;
    if (expchar != 0) {
        bool decided = false;
        if (explicit_exponent) {
            if (f.e == 0 && e == 0) {
                edigits = 3;
                decided = true;
            } else if (f.e > 0) {
                edigits = f.e + 2;
            }
        }
        if (!decided && !(modes.g0_no_blanks && e == 0)) {
            edigits = 1;
            for (i = std::abs(e); i >= 10; i /= 10) {
                edigits++;
            }
            if (f.e < 0) {
                if (e > 999 || e < -999) {
                    edigits = -1;
                } else {
                    edigits = 4;
                    if (e > 99 || e < -99) {
                        expchar = ' ';
                    }
                }
            } else if (f.e == 0) {
                if (e > 999 || e < -999) {
                    edigits = 6;
                } else if (e > 99 || e < -99) {
                    edigits = 5;
                } else if (e > 9 || e < -9) {
                    edigits = 4;
                } else {
                    edigits = 3;
                }
            } else {
                edigits = edigits > f.e ? -1 : f.e + 2;
            }
        }
    }

    // A value that rounded to zero takes the sign of zero.
    int hasdot = 0;
    for (i = 0; i < ndigits + hasdot; i++) {
        if (digits[i] == '.') {
            hasdot = 1;
        } else if (digits[i] != '0') {
            break;
        }
    }
    if (i == ndigits + hasdot) {
        zero_flag = true;
        sign = calculate_sign(modes, sign_bit);
    }

    if (w <= 0) {
        if (zero_flag) {
            w = d + (sign != SignMark::kNone ? 2 : 1) + (d == 0 ? 1 : 0);
        } else {
            w = nbefore + nzero + nafter + (sign != SignMark::kNone ? 2 : 1);
            w = w == 1 ? 2 : w;
        }
    }
    int nblanks = w - (nbefore + nzero + nafter + edigits + 1);
    if (sign != SignMark::kNone) {
        nblanks--;
    }
    bool leadzero = false;
    if (nbefore == 0 && nblanks > 0) {
        leadzero = true;
        nblanks--;
    }
    if (modes.g0_no_blanks) {
        w -= nblanks;
        nblanks = 0;
    }
    const int len = w + npad;
    if (nblanks < 0 || edigits == -1 || w == 1 || (w == 2 && sign != SignMark::kNone)) {
        return std::string(static_cast<std::size_t>(len > 0 ? len : 0), '*');
    }

    std::string out;
    out.reserve(static_cast<std::size_t>(len));
    if (nblanks > 0) {
        out.append(static_cast<std::size_t>(nblanks), ' ');
    }
    if (sign == SignMark::kPlus) {
        out += '+';
    } else if (sign == SignMark::kMinus) {
        out += '-';
    }
    if (leadzero) {
        out += '0';
    }
    if (nbefore > 0) {
        if (nbefore > ndigits) {
            const int copied = ndigits > 0 ? ndigits : 0;
            out.append(digits, static_cast<std::size_t>(copied));
            ndigits = 0;
            out.append(static_cast<std::size_t>(nbefore - copied), '0');
        } else {
            out.append(digits, static_cast<std::size_t>(nbefore));
            ndigits -= nbefore;
        }
        digits += nbefore;
    }
    out += modes.decimal == Decimal::kPoint ? '.' : ',';
    if (ft == Token::kF && !own_rounding(modes.round)) {
        digits++;
    }
    if (nzero > 0) {
        out.append(static_cast<std::size_t>(nzero), '0');
    }
    if (ndigits >= 0 && nafter > 0) {
        i = nafter > ndigits ? ndigits : nafter;
        if (i > 0) {
            out.append(digits, static_cast<std::size_t>(i));
        }
        out.append(static_cast<std::size_t>(nafter - i), '0');
    }
    if (expchar != 0) {
        std::array<char, 32> exponent{};
        const bool letter_always = explicit_exponent && ((f.e == 0 && e == 0) || f.e > 0);
        if (letter_always || !(modes.g0_no_blanks && e == 0)) {
            if (letter_always || expchar != ' ') {
                out += expchar;
                edigits--;
            }
            (void)std::snprintf(exponent.data(), exponent.size(), "%+0*d", edigits, e);
            out.append(exponent.data(), static_cast<std::size_t>(edigits));
        }
    }
    if (npad > 0 && !modes.g0_no_blanks) {
        out.append(static_cast<std::size_t>(npad), ' ');
    }
    return out;
}

// build_infnan_string: Inf, Infinity or NaN, right-justified, or asterisks
// where they do not fit.
std::string build_infnan_string(const EditModes& modes, const FormatNode& f, bool isnan_flag,
                                bool sign_bit) {
    const SignMark sign = calculate_sign(modes, sign_bit);
    const int mark = sign != SignMark::kNone ? 8 : 7;
    int nb = f.w;
    // A zero width gives the narrowest field, with room for a sign.
    if (nb == 0 || modes.g0_no_blanks) {
        nb = isnan_flag ? 3 : (sign != SignMark::kNone ? 4 : 3);
    }
    if (nb < 3) {
        return std::string(static_cast<std::size_t>(nb > 0 ? nb : 0), '*');
    }
    const auto width = static_cast<std::size_t>(nb);
    std::string field(width, ' ');
    if (isnan_flag) {
        field.replace(width - 3, 3, "NaN");
        return field;
    }
    if (sign_bit && nb == 3) {
        return std::string(width, '*');
    }
    const char fin = sign_bit ? '-' : '+';
    if (nb > mark) {
        field.replace(width - 8, 8, "Infinity");
    } else {
        field.replace(width - 3, 3, "Inf");
    }
    if (sign != SignMark::kNone) {
        if (nb < 9 && nb > 3) {
            field[width - 4] = fin;
        } else if (nb > 8) {
            field[width - 9] = fin;
        }
    }
    return field;
}

// FORMAT_FLOAT: chooses between F and E editing for G, prints the digits
// and builds the field.
template <typename T>
std::string format_float(EditModes& modes, IoStatus& status, const FormatNode& f, T value, int kind,
                         int comp_d, DigitBuffer& buffer, int precision) {
    const bool sign_bit = std::signbit(value);
    if (!std::isfinite(value)) {
        return build_infnan_string(modes, f, std::isnan(value), sign_bit);
    }
    const T m = sign_bit ? -value : value;
    const bool zero_flag = m == 0;
    const int e = f.e;
    const int d = f.d;
    const int w = f.w;
    FormatNode newf;
    int npad = 0;
    int nprinted = 0;

    if (f.format != Token::kG) {
        newf.format = f.format;
        newf.w = w;
        newf.d = d;
        newf.e = e;
        newf.pushed = Token::kNone;
        nprinted = buffer.print(precision, static_cast<double>(m), f.format == Token::kF);
        return build_float_string(modes, status, newf, buffer, nprinted, precision, sign_bit,
                                  zero_flag, npad);
    }

    // G: E editing outside 0.1 <= m < 10**d after rounding, where r is the
    // rounding of the mode, and F editing with blanks for the exponent
    // otherwise.
    const int save_scale_factor = modes.scale_factor;
    T r = static_cast<T>(0.5);
    switch (modes.round) {
        case Round::kZero:
            r = 0;
            break;
        case Round::kUp:
            r = sign_bit ? 0 : 1;
            break;
        case Round::kDown:
            r = sign_bit ? 1 : 0;
            break;
        default:
            break;
    }
    const T exp_d = calculate_exp<T>(d);
    const T r_sc = 1 - r / exp_d;
    T temp = static_cast<T>(0.1 * static_cast<double>(r_sc));
    if ((m > 0 && ((m < temp) || (r < 1 && r >= (exp_d - m)) || (r == 1 && 1 > (exp_d - m)))) ||
        d == 0) {
        newf.format = Token::kE;
        newf.w = w;
        newf.d = d - comp_d;
        newf.e = e;
        npad = 0;
        precision = determine_precision(modes, newf, kind);
        nprinted = buffer.print(precision, static_cast<double>(m), false);
    } else {
        int mid = 0;
        int low = 0;
        int high = d + 1;
        int lbound = 0;
        int ubound = d + 1;
        while (low <= high) {
            mid = (low + high) / 2;
            temp = calculate_exp<T>(mid - 1) * r_sc;
            if (m < temp) {
                ubound = mid;
                if (ubound == lbound + 1) {
                    break;
                }
                high = mid - 1;
            } else if (m > temp) {
                lbound = mid;
                if (ubound == lbound + 1) {
                    mid++;
                    break;
                }
                low = mid + 1;
            } else {
                mid++;
                break;
            }
        }
        npad = e <= 0 ? 4 : e + 2;
        npad = npad >= w ? w - 1 : npad;
        npad = modes.g0_no_blanks ? 0 : npad;
        newf.format = Token::kF;
        newf.w = w - npad;
        newf.d = m == 0 ? d - 1 : -(mid - d - 1);
        modes.scale_factor = 0;
        precision = determine_precision(modes, newf, kind);
        nprinted = buffer.print(precision, static_cast<double>(m), true);
    }
    newf.pushed = Token::kG;
    std::string field = build_float_string(modes, status, newf, buffer, nprinted, precision,
                                           sign_bit, zero_flag, npad);
    modes.scale_factor = save_scale_factor;
    return field;
}

template <typename T>
T load(const void* source) {
    T value{};
    std::memcpy(&value, source, sizeof value);
    return value;
}

// get_precision.
int get_precision(EditModes& modes, const FormatNode& f, RealValue value) {
    if (f.format != Token::kEn) {
        return determine_precision(modes, f, value.kind);
    }
    if (value.kind == 4) {
        return determine_en_precision(modes, f, load<float>(value.source), 4);
    }
    return determine_en_precision(modes, f, load<double>(value.source), 8);
}

// get_float_string, with select_buffer's sizing.
std::string float_string(EditModes& modes, IoStatus& status, const FormatNode& f, RealValue value,
                         int comp_d, int precision) {
    DigitBuffer buffer(size_from_kind(f, value.kind) + precision + 1 + 1);
    if (value.kind == 4) {
        return format_float(modes, status, f, load<float>(value.source), 4, comp_d, buffer,
                            precision);
    }
    return format_float(modes, status, f, load<double>(value.source), 8, comp_d, buffer, precision);
}

// set_fnode_default: G16.9E2 or G25.17E3, enough digits for a round trip.
FormatNode default_node(int kind) {
    FormatNode f;
    f.format = Token::kG;
    f.w = kind == 4 ? 16 : 25;
    f.d = kind == 4 ? 9 : 17;
    f.e = kind == 4 ? 2 : 3;
    return f;
}

}  // namespace

std::string float_field(const FormatNode& f, EditModes& modes, IoStatus& status, RealValue value) {
    const int precision = get_precision(modes, f, value);
    return float_string(modes, status, f, value, 0, precision);
}

std::string float_field_w0(const FormatNode& f, EditModes& modes, IoStatus& status,
                           RealValue value) {
    FormatNode ff = default_node(value.kind);
    ff.format = f.format;
    // G compensates for the extra digit of a positive scale factor when d
    // is omitted and E editing is used.
    int comp_d = 0;
    if (f.format == Token::kG) {
        if (f.d > 0) {
            ff.d = f.d;
        }
        comp_d = modes.scale_factor > 0 && f.d == 0 ? 1 : 0;
    } else if (f.d >= 0) {
        ff.d = f.d;
    }
    if (f.e >= 0) {
        ff.e = f.e;
    }
    modes.g0_no_blanks = true;
    const int precision = get_precision(modes, ff, value);
    std::string field = float_string(modes, status, ff, value, comp_d, precision);
    modes.g0_no_blanks = false;
    return field;
}

std::string float_field_list(EditModes& modes, IoStatus& status, RealValue value) {
    const int orig_scale = modes.scale_factor;
    modes.scale_factor = 1;
    const FormatNode f = default_node(value.kind);
    const int precision = get_precision(modes, f, value);
    std::string field = float_string(modes, status, f, value, 1, precision);
    modes.scale_factor = orig_scale;
    return field;
}

}  // namespace barracuda::fortran::detail
