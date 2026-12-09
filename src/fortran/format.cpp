#include "fortran/format.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace barracuda::fortran::detail {

namespace {

constexpr const char* kPosintRequired = "Positive integer required in format";
constexpr const char* kPeriodRequired = "Period required in format";
constexpr const char* kNonnegRequired = "Nonnegative width required in format";
constexpr const char* kUnexpectedElement = "Unexpected element '%c' in format\n";
constexpr const char* kUnexpectedEnd = "Unexpected end of format string";
constexpr const char* kBadString = "Unterminated character constant in format";
constexpr const char* kBadHollerith = "Hollerith constant extends past the end of the format";
constexpr const char* kReversionError = "Exhausted data descriptors in format";
constexpr const char* kZeroWidth = "Zero width in format descriptor";
constexpr const char* kExponentRequired = "Positive exponent width required in format string at %L";

// format_error shows at most this many characters of the format.
constexpr std::size_t kShownFormatWidth = 80;

// The node next_format returns after a reversion, so that a statement
// with no more items stops before the reverted descriptors.
FormatNode make_colon_node() {
    FormatNode colon;
    colon.format = Token::kColon;
    colon.repeat = 0;
    return colon;
}

const FormatNode kColonNode = make_colon_node();

int to_upper(unsigned char c) {
    return c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c;
}

bool is_digit(int c) {
    return c >= '0' && c <= '9';
}

}  // namespace

// format_lex and parse_format_list. The labels of libgfortran's parser are
// the steps here, and its locals the frame of one parenthesised list.
class FormatParser {
public:
    FormatParser(ParsedFormat& out, Mode mode)
        : out_(out), mode_(mode), len_(static_cast<int>(out.text_.size())) {}

    void run();

private:
    enum class Step : std::uint8_t {
        kFormatItem,
        kFormatItem1,
        kPDescriptor,
        kDataDesc,
        kBetweenDesc,
        kOptionalComma,
        kFinished
    };

    struct Frame {
        int head = kNoNode;
        int tail = kNoNode;
        Token t = Token::kNone;
        int repeat = 0;
        bool seen_data_desc = false;
        bool* seen_dd = nullptr;
    };

    int next_char(bool literal);
    void unget_char() {
        --pos_;
        ++len_;
    }
    void read_digits();
    Token lex();
    Token lex_after(char first);
    Token lex_string(int delim);
    FormatNode& node(int index) { return out_.nodes_[static_cast<std::size_t>(index)]; }
    int get_fnode(Frame& frame, Token t);
    int parse_list(bool* seen_dd);
    int parse_group(Frame& frame, int repeat);
    Step format_item_1(Frame& frame);
    Step p_descriptor(Frame& frame);
    Step data_desc(Frame& frame);
    Step real_desc(Frame& frame);
    Step exponent(int index);
    Step dt_desc(Frame& frame);
    Step integer_desc(Frame& frame);
    Step between_desc(Frame& frame);
    Step optional_comma();
    Step fail(const char* message) {
        error_ = message;
        return Step::kFinished;
    }

    ParsedFormat& out_;
    Mode mode_;
    std::size_t pos_ = 0;
    int len_;
    std::size_t string_ = 0;
    int value_ = 0;
    const char* error_ = nullptr;
    char error_element_ = 0;
    Token saved_token_ = Token::kNone;
};

ParsedFormat::ParsedFormat(std::string_view text, Mode mode) : text_(text) {
    FormatParser(*this, mode).run();
}

void FormatParser::run() {
    FormatNode root;
    root.format = Token::kLParen;
    root.repeat = 1;
    out_.nodes_.push_back(root);
    if (lex() == Token::kLParen) {
        bool seen_data_desc = false;
        const int child = parse_list(&seen_data_desc);
        node(0).child = child;
    } else {
        error_ = "Missing initial left parenthesis in format";
    }
    out_.remaining_ = len_;
    if (error_ == kUnexpectedElement) {
        out_.error_ = "Unexpected element '";
        out_.error_ += error_element_;
        out_.error_ += "' in format\n";
    } else if (error_ != nullptr) {
        out_.error_ = error_;
        out_.error_ += '\n';
    }
}

int FormatParser::next_char(bool literal) {
    int c = 0;
    do {
        if (len_ == 0) {
            return -1;
        }
        --len_;
        c = to_upper(static_cast<unsigned char>(out_.text_[pos_++]));
        error_element_ = static_cast<char>(c);
    } while ((c == ' ' || c == '\t') && !literal);
    return c;
}

void FormatParser::read_digits() {
    for (;;) {
        const int c = next_char(false);
        if (!is_digit(c)) {
            break;
        }
        // The C code lets a long number wrap.
        value_ =
            static_cast<int>(10U * static_cast<unsigned>(value_) + static_cast<unsigned>(c - '0'));
    }
    unget_char();
}

Token FormatParser::lex() {
    if (saved_token_ != Token::kNone) {
        const Token token = saved_token_;
        saved_token_ = Token::kNone;
        return token;
    }
    const int c = next_char(false);
    switch (c) {
        case '*':
            return Token::kStar;
        case '(':
            return Token::kLParen;
        case ')':
            return Token::kRParen;
        case '-':
        case '+': {
            const int digit = next_char(false);
            if (!is_digit(digit)) {
                return Token::kUnknown;
            }
            value_ = digit - '0';
            read_digits();
            if (c == '-') {
                value_ = static_cast<int>(0U - static_cast<unsigned>(value_));
            }
            return Token::kSignedInt;
        }
        case '.':
            return Token::kPeriod;
        case ',':
            return Token::kComma;
        case ':':
            return Token::kColon;
        case '/':
            return Token::kSlash;
        case '$':
            return Token::kDollar;
        case '\'':
        case '"':
            return lex_string(c);
        case -1:
            return Token::kEnd;
        default:
            if (is_digit(c)) {
                value_ = c - '0';
                read_digits();
                return value_ == 0 ? Token::kZero : Token::kPosInt;
            }
            return lex_after(static_cast<char>(c));
    }
}

// The letters, some of which start two-letter descriptors.
Token FormatParser::lex_after(char first) {
    struct Pair {
        char second;
        Token token;
    };
    auto pick = [this](Token single, std::initializer_list<Pair> pairs) {
        const int c = next_char(false);
        for (const Pair& pair : pairs) {
            if (c == pair.second) {
                return pair.token;
            }
        }
        unget_char();
        return single;
    };
    switch (first) {
        case 'T':
            return pick(Token::kT, {{'L', Token::kTl}, {'R', Token::kTr}});
        case 'X':
            return Token::kX;
        case 'S':
            return pick(Token::kS, {{'S', Token::kSs}, {'P', Token::kSp}});
        case 'B':
            return pick(Token::kB, {{'N', Token::kBn}, {'Z', Token::kBz}});
        case 'P':
            return Token::kP;
        case 'I':
            return Token::kI;
        case 'O':
            return Token::kO;
        case 'Z':
            return Token::kZ;
        case 'F':
            return Token::kF;
        case 'E':
            return pick(Token::kE, {{'N', Token::kEn}, {'S', Token::kEs}});
        case 'G':
            return Token::kG;
        case 'H':
            return Token::kH;
        case 'L':
            return Token::kL;
        case 'A':
            return Token::kA;
        case 'D':
            return pick(Token::kD, {{'P', Token::kDp}, {'C', Token::kDc}, {'T', Token::kDt}});
        case 'R':
            return pick(Token::kUnknown, {{'C', Token::kRc},
                                          {'D', Token::kRd},
                                          {'N', Token::kRn},
                                          {'P', Token::kRp},
                                          {'U', Token::kRu},
                                          {'Z', Token::kRz}});
        default:
            return Token::kUnknown;
    }
}

Token FormatParser::lex_string(int delim) {
    string_ = pos_;
    value_ = 0;
    for (;;) {
        int c = next_char(true);
        if (c == -1) {
            error_ = kBadString;
            return Token::kBadString;
        }
        if (c == delim) {
            c = next_char(true);
            if (c == -1) {
                error_ = kBadString;
                return Token::kBadString;
            }
            if (c != delim) {
                unget_char();
                return Token::kString;
            }
        }
        value_++;
    }
}

int FormatParser::get_fnode(Frame& frame, Token t) {
    const int index = static_cast<int>(out_.nodes_.size());
    FormatNode f;
    f.format = t;
    f.source = pos_;
    out_.nodes_.push_back(f);
    if (frame.head == kNoNode) {
        frame.head = index;
    } else {
        node(frame.tail).next = index;
    }
    frame.tail = index;
    return index;
}

int FormatParser::parse_list(bool* seen_dd) {  // NOLINT(misc-no-recursion)
    Frame frame;
    frame.seen_dd = seen_dd;
    Step step = Step::kFormatItem;
    while (step != Step::kFinished) {
        switch (step) {
            case Step::kFormatItem:
                frame.t = lex();
                step = Step::kFormatItem1;
                break;
            case Step::kFormatItem1:
                step = format_item_1(frame);
                break;
            case Step::kPDescriptor:
                step = p_descriptor(frame);
                break;
            case Step::kDataDesc:
                step = data_desc(frame);
                break;
            case Step::kBetweenDesc:
                step = between_desc(frame);
                break;
            case Step::kOptionalComma:
                step = optional_comma();
                break;
            case Step::kFinished:
                break;
        }
    }
    return frame.head;
}

// A parenthesised group: its flag of data descriptors replaces the
// enclosing list's, as in libgfortran.
int FormatParser::parse_group(Frame& frame, int repeat) {  // NOLINT(misc-no-recursion)
    const int index = get_fnode(frame, Token::kLParen);
    node(index).repeat = repeat;
    const int child = parse_list(&frame.seen_data_desc);
    node(index).child = child;
    *frame.seen_dd = frame.seen_data_desc;
    return index;
}

// NOLINTNEXTLINE(misc-no-recursion)
FormatParser::Step FormatParser::format_item_1(Frame& frame) {
    switch (frame.t) {
        case Token::kStar:
            frame.t = lex();
            if (frame.t != Token::kLParen) {
                return fail("Left parenthesis required after '*'");
            }
            parse_group(frame, -2);
            if (error_ != nullptr) {
                return Step::kFinished;
            }
            if (!frame.seen_data_desc) {
                return fail("'*' requires at least one associated data descriptor");
            }
            return Step::kBetweenDesc;
        case Token::kPosInt:
            frame.repeat = value_;
            frame.t = lex();
            switch (frame.t) {
                case Token::kLParen:
                    parse_group(frame, frame.repeat);
                    return error_ != nullptr ? Step::kFinished : Step::kBetweenDesc;
                case Token::kSlash:
                    node(get_fnode(frame, Token::kSlash)).repeat = frame.repeat;
                    return Step::kOptionalComma;
                case Token::kX: {
                    FormatNode& x = node(get_fnode(frame, Token::kX));
                    x.repeat = 1;
                    x.w = value_;
                    return Step::kBetweenDesc;
                }
                case Token::kP:
                    return Step::kPDescriptor;
                default:
                    return Step::kDataDesc;
            }
        case Token::kLParen:
            parse_group(frame, 1);
            return error_ != nullptr ? Step::kFinished : Step::kBetweenDesc;
        case Token::kSignedInt:
        case Token::kZero:
            frame.t = lex();
            if (frame.t != Token::kP) {
                return fail("Expected P edit descriptor in format");
            }
            return Step::kPDescriptor;
        case Token::kP:
            return fail("P descriptor requires leading scale factor");
        case Token::kX: {
            FormatNode& x = node(get_fnode(frame, Token::kX));
            x.repeat = 1;
            x.w = 1;
            return Step::kBetweenDesc;
        }
        case Token::kString: {
            FormatNode& s = node(get_fnode(frame, Token::kString));
            s.string = string_;
            s.w = value_;
            s.repeat = 1;
            return Step::kOptionalComma;
        }
        case Token::kRc:
        case Token::kRd:
        case Token::kRn:
        case Token::kRp:
        case Token::kRu:
        case Token::kRz:
        case Token::kDc:
        case Token::kDp:
        case Token::kS:
        case Token::kSs:
        case Token::kSp:
        case Token::kBn:
        case Token::kBz:
        case Token::kDollar:
            node(get_fnode(frame, frame.t)).repeat = 1;
            return Step::kBetweenDesc;
        case Token::kColon:
            node(get_fnode(frame, Token::kColon)).repeat = 1;
            return Step::kOptionalComma;
        case Token::kSlash: {
            FormatNode& slash = node(get_fnode(frame, Token::kSlash));
            slash.repeat = 1;
            slash.w = 1;
            return Step::kOptionalComma;
        }
        case Token::kT:
        case Token::kTl:
        case Token::kTr: {
            if (lex() != Token::kPosInt) {
                return fail(kPosintRequired);
            }
            FormatNode& tab = node(get_fnode(frame, frame.t));
            tab.w = value_;
            tab.repeat = 1;
            return Step::kBetweenDesc;
        }
        case Token::kI:
        case Token::kB:
        case Token::kO:
        case Token::kZ:
        case Token::kE:
        case Token::kEn:
        case Token::kEs:
        case Token::kD:
        case Token::kDt:
        case Token::kL:
        case Token::kA:
        case Token::kF:
        case Token::kG:
            frame.repeat = 1;
            *frame.seen_dd = true;
            return Step::kDataDesc;
        case Token::kH: {
            const int index = get_fnode(frame, Token::kString);
            if (len_ < 1) {
                return fail(kBadHollerith);
            }
            FormatNode& h = node(index);
            h.string = pos_;
            h.w = 1;
            h.repeat = 1;
            ++pos_;
            --len_;
            return Step::kBetweenDesc;
        }
        case Token::kEnd:
            return fail(kUnexpectedEnd);
        case Token::kBadString:
        case Token::kRParen:
            return Step::kFinished;
        default:
            return fail(kUnexpectedElement);
    }
}

FormatParser::Step FormatParser::p_descriptor(Frame& frame) {
    FormatNode& p = node(get_fnode(frame, Token::kP));
    p.w = value_;
    p.repeat = 1;
    frame.t = lex();
    switch (frame.t) {
        case Token::kF:
        case Token::kEn:
        case Token::kEs:
        case Token::kD:
        case Token::kG:
        case Token::kE:
            frame.repeat = 1;
            return Step::kDataDesc;
        case Token::kComma:
        case Token::kRParen:
        case Token::kSlash:
        case Token::kPosInt:
            saved_token_ = frame.t;
            return Step::kOptionalComma;
        default:
            return fail("Comma required after P descriptor");
    }
}

FormatParser::Step FormatParser::data_desc(Frame& frame) {
    switch (frame.t) {
        case Token::kL: {
            *frame.seen_dd = true;
            const Token t = lex();
            if (t != Token::kPosInt) {
                // L0 is accepted silently, and a missing width is 1.
                if (t != Token::kZero) {
                    saved_token_ = t;
                }
                value_ = 1;
            }
            FormatNode& l = node(get_fnode(frame, Token::kL));
            l.w = value_;
            l.repeat = frame.repeat;
            return Step::kBetweenDesc;
        }
        case Token::kA: {
            *frame.seen_dd = true;
            const Token t = lex();
            if (t == Token::kZero) {
                return fail(kZeroWidth);
            }
            if (t != Token::kPosInt) {
                saved_token_ = t;
                value_ = -1;
            }
            FormatNode& a = node(get_fnode(frame, Token::kA));
            a.repeat = frame.repeat;
            a.w = value_;
            return Step::kBetweenDesc;
        }
        case Token::kD:
        case Token::kE:
        case Token::kF:
        case Token::kG:
        case Token::kEn:
        case Token::kEs:
            return real_desc(frame);
        case Token::kDt:
            return dt_desc(frame);
        case Token::kH: {
            if (frame.repeat > len_) {
                return fail(kBadHollerith);
            }
            FormatNode& h = node(get_fnode(frame, Token::kString));
            h.string = pos_;
            h.w = frame.repeat;
            h.repeat = 1;
            pos_ += static_cast<std::size_t>(value_);
            len_ -= frame.repeat;
            return Step::kBetweenDesc;
        }
        case Token::kI:
        case Token::kB:
        case Token::kO:
        case Token::kZ:
            return integer_desc(frame);
        default:
            return fail(kUnexpectedElement);
    }
}

FormatParser::Step FormatParser::real_desc(Frame& frame) {
    *frame.seen_dd = true;
    const Token t = frame.t;
    const int index = get_fnode(frame, t);
    node(index).repeat = frame.repeat;
    Token u = lex();
    if (u == Token::kZero) {
        // Zero widths are accepted for output only.
        if (mode_ == Mode::kReading) {
            return fail(kZeroWidth);
        }
        node(index).w = 0;
        u = lex();
        if (u != Token::kPeriod) {
            saved_token_ = u;
            return Step::kBetweenDesc;
        }
        u = lex();
        if (u != Token::kZero && u != Token::kPosInt) {
            return fail(kNonnegRequired);
        }
        node(index).d = value_;
        if (t == Token::kD) {
            return Step::kBetweenDesc;
        }
        return exponent(index);
    }
    if (u == Token::kPosInt) {
        node(index).w = value_;
        frame.t = lex();
        if (frame.t != Token::kPeriod) {
            return fail(kPeriodRequired);
        }
        frame.t = lex();
        if (frame.t != Token::kZero && frame.t != Token::kPosInt) {
            return fail(kNonnegRequired);
        }
        node(index).d = value_;
        node(index).e = -1;
        if (t == Token::kD || t == Token::kF) {
            *frame.seen_dd = true;
            return Step::kBetweenDesc;
        }
        return exponent(index);
    }
    // Any other token is dropped, leaving a zero width.
    return Step::kBetweenDesc;
}

FormatParser::Step FormatParser::exponent(int index) {
    Token u = lex();
    if (u != Token::kE) {
        saved_token_ = u;
        return Step::kBetweenDesc;
    }
    u = lex();
    if (u != Token::kPosInt && u != Token::kZero) {
        return fail(kExponentRequired);
    }
    node(index).e = value_;
    return Step::kBetweenDesc;
}

// User-defined derived type I/O: parsed for the structure of the format,
// with its arguments dropped.
FormatParser::Step FormatParser::dt_desc(Frame& frame) {
    *frame.seen_dd = true;
    node(get_fnode(frame, Token::kDt)).repeat = frame.repeat;
    Token t = lex();
    if (t == Token::kString) {
        t = lex();
    }
    if (t == Token::kLParen) {
        for (;;) {
            if (lex() != Token::kPosInt) {
                return fail(kPosintRequired);
            }
            t = lex();
            if (t == Token::kComma) {
                continue;
            }
            if (t == Token::kRParen) {
                return Step::kBetweenDesc;
            }
            return fail(kUnexpectedElement);
        }
    }
    saved_token_ = t;
    return Step::kBetweenDesc;
}

FormatParser::Step FormatParser::integer_desc(Frame& frame) {
    *frame.seen_dd = true;
    const int index = get_fnode(frame, frame.t);
    node(index).repeat = frame.repeat;
    Token t = lex();
    if (mode_ == Mode::kReading) {
        if (t != Token::kPosInt) {
            return fail(kPosintRequired);
        }
    } else if (t != Token::kZero && t != Token::kPosInt) {
        return fail(kNonnegRequired);
    }
    node(index).w = value_;
    node(index).d = -1;
    t = lex();
    if (t != Token::kPeriod) {
        saved_token_ = t;
    } else {
        t = lex();
        if (t != Token::kZero && t != Token::kPosInt) {
            return fail(kNonnegRequired);
        }
        node(index).d = value_;
    }
    if (node(index).w != 0 && node(index).d > node(index).w) {
        return fail("Minimum digits exceeds field width");
    }
    return Step::kBetweenDesc;
}

FormatParser::Step FormatParser::between_desc(Frame& frame) {
    frame.t = lex();
    switch (frame.t) {
        case Token::kComma:
            return Step::kFormatItem;
        case Token::kRParen:
            return Step::kFinished;
        case Token::kSlash:
        case Token::kColon:
            node(get_fnode(frame, frame.t)).repeat = 1;
            return Step::kOptionalComma;
        case Token::kEnd:
            return fail(kUnexpectedEnd);
        default:
            return Step::kFormatItem1;
    }
}

FormatParser::Step FormatParser::optional_comma() {
    const Token t = lex();
    switch (t) {
        case Token::kComma:
            break;
        case Token::kRParen:
            return Step::kFinished;
        default:
            saved_token_ = t;
            break;
    }
    return Step::kFormatItem;
}

std::size_t FormatCache::hash(std::string_view text) {
    unsigned h = 0;
    for (const char c : text) {
        h ^= static_cast<unsigned char>(c);
    }
    return h & (kSize - 1);
}

std::shared_ptr<const ParsedFormat> FormatCache::find(std::string_view text) const {
    const auto& slot = slots_[hash(text)];
    if (slot != nullptr && slot->text() == text) {
        return slot;
    }
    return nullptr;
}

void FormatCache::save(std::shared_ptr<const ParsedFormat> format) {
    const std::size_t index = hash(format->text());
    slots_[index] = std::move(format);
}

FormatCursor::FormatCursor(std::shared_ptr<const ParsedFormat> format)
    : format_(std::move(format)),
      count_(format_->node_count(), 0),
      current_(format_->node_count(), kNoNode) {}

const FormatNode* FormatCursor::next0(int index) {  // NOLINT(misc-no-recursion)
    if (index == kNoNode) {
        return nullptr;
    }
    const FormatNode& f = format_->node(index);
    const auto i = static_cast<std::size_t>(index);
    if (f.format != Token::kLParen) {
        if (++count_[i] <= f.repeat) {
            return &f;
        }
        count_[i] = 0;
        return nullptr;
    }
    auto scan = [&]() -> const FormatNode* {  // NOLINT(misc-no-recursion)
        if (current_[i] == kNoNode) {
            current_[i] = f.child;
        }
        for (; current_[i] != kNoNode; current_[i] = format_->node(current_[i]).next) {
            const FormatNode* r = next0(current_[i]);
            if (r != nullptr) {
                return r;
            }
        }
        return nullptr;
    };
    if (f.repeat == -2) {
        for (;;) {
            const FormatNode* r = scan();
            if (r != nullptr) {
                return r;
            }
        }
    }
    for (; count_[i] < f.repeat; count_[i]++) {
        const FormatNode* r = scan();
        if (r != nullptr) {
            return r;
        }
    }
    count_[i] = 0;
    return nullptr;
}

void FormatCursor::revert() {
    reversion_flag = true;
    int last_group = kNoNode;
    for (int f = format_->node(0).child; f != kNoNode; f = format_->node(f).next) {
        if (format_->node(f).format == Token::kLParen) {
            last_group = f;
        }
    }
    current_[0] = last_group;
    count_[0] = 0;
}

const FormatNode* FormatCursor::next(IoStatus& status) {
    const FormatNode* f = saved_format_;
    if (f != nullptr) {
        saved_format_ = nullptr;
    } else {
        f = next0(0);
        if (f == nullptr) {
            if (!reversion_ok_) {
                return nullptr;
            }
            reversion_ok_ = false;
            revert();
            f = next0(0);
            if (f == nullptr) {
                error(status, nullptr, kReversionError);
                return nullptr;
            }
            saved_format_ = f;
            return &kColonNode;
        }
    }
    if (!reversion_ok_ && is_data_descriptor(f->format)) {
        reversion_ok_ = true;
    }
    return f;
}

void FormatCursor::error(IoStatus& status, const FormatNode* f, std::string_view message) const {
    const std::size_t format_len = format_->text().size();
    const std::size_t source = f != nullptr ? f->source : 0;
    const std::size_t tail =
        reversion_ok_ ? format_len - source : static_cast<std::size_t>(format_->remaining());
    std::string buffer(message);
    buffer += '\n';
    raise(status, format_len - tail, std::move(buffer));
}

void FormatCursor::parse_error(IoStatus& status) const {
    const std::size_t format_len = format_->text().size();
    raise(status, format_len - static_cast<std::size_t>(format_->remaining()), format_->error());
}

void FormatCursor::raise(IoStatus& status, std::size_t offset, std::string message) const {
    const std::string& text = format_->text();
    // The message is a C string in libgfortran.
    message.resize(std::min(message.find('\0'), message.size()));
    message.append(text, 0, std::min(text.size(), kShownFormatWidth));
    message += '\n';
    if (offset > 1) {
        message.append(offset - 1, ' ');
    }
    message += '^';
    message.resize(std::min(message.find('\0'), message.size()));
    status.raise(IoError::kFormat, message);
}

}  // namespace barracuda::fortran::detail
