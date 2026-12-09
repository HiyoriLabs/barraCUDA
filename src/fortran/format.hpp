#pragma once

// Format specifications, after libgfortran's io/format.c: the lexer and
// parser that turn a format string into a tree of edit descriptors, the
// per-unit cache of parsed formats, and the cursor that walks the tree
// during one statement, including format reversion.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"

namespace barracuda::fortran::detail {

// format_token, in libgfortran's order.
enum class Token : std::uint8_t {
    kNone,
    kUnknown,
    kSignedInt,
    kZero,
    kPosInt,
    kPeriod,
    kComma,
    kColon,
    kSlash,
    kDollar,
    kT,
    kTr,
    kTl,
    kLParen,
    kRParen,
    kX,
    kS,
    kSs,
    kSp,
    kString,
    kBadString,
    kP,
    kI,
    kB,
    kBn,
    kBz,
    kO,
    kZ,
    kF,
    kE,
    kEn,
    kEs,
    kG,
    kL,
    kA,
    kD,
    kH,
    kEnd,
    kDc,
    kDp,
    kStar,
    kRc,
    kRd,
    kRn,
    kRp,
    kRu,
    kRz,
    kDt,
};

// The edit descriptors that take a data item.
constexpr bool is_data_descriptor(Token token) {
    switch (token) {
        case Token::kI:
        case Token::kB:
        case Token::kO:
        case Token::kZ:
        case Token::kF:
        case Token::kE:
        case Token::kEn:
        case Token::kEs:
        case Token::kG:
        case Token::kL:
        case Token::kA:
        case Token::kD:
        case Token::kDt:
            return true;
        default:
            return false;
    }
}

constexpr int kNoNode = -1;

// fnode. libgfortran keeps the numbers in a union, so one name stands for
// several: w is also the length of a literal, n of A, L, T, TL, TR and X,
// and k of P; d is also m of I, B, O and Z.
struct FormatNode {
    Token format = Token::kNone;
    // FMT_NONE, or the descriptor a G0 edit stands for.
    Token pushed = Token::kNone;
    // -1 until set, and -2 for an unlimited *(...) group.
    int repeat = -1;
    int w = 0;
    int d = 0;
    int e = 0;
    // The offset of a literal's first character in the format text.
    std::size_t string = 0;
    // The parser's position when the node was made, for error messages.
    std::size_t source = 0;
    int child = kNoNode;
    int next = kNoNode;
};

// A parsed format: the copy of its text and the tree of nodes, rooted at
// node 0. A parse error is kept with the partial tree, as libgfortran
// caches both.
class ParsedFormat {
public:
    ParsedFormat(std::string_view text, Mode mode);

    [[nodiscard]] const std::string& text() const { return text_; }
    [[nodiscard]] const FormatNode& node(int index) const {
        return nodes_[static_cast<std::size_t>(index)];
    }
    [[nodiscard]] std::size_t node_count() const { return nodes_.size(); }
    // The parse error, or empty. An "Unexpected element" message already
    // names the character.
    [[nodiscard]] const std::string& error() const { return error_; }
    // The unparsed length when parsing stopped, which places the caret
    // under an error.
    [[nodiscard]] int remaining() const { return remaining_; }

private:
    friend class FormatParser;

    std::string text_;
    std::vector<FormatNode> nodes_;
    std::string error_;
    int remaining_ = 0;
};

// The 16 parsed formats a unit keeps, hashed by their text. A hit returns
// the earlier parse whatever its mode or error.
class FormatCache {
public:
    std::shared_ptr<const ParsedFormat> find(std::string_view text) const;
    void save(std::shared_ptr<const ParsedFormat> format);

private:
    static std::size_t hash(std::string_view text);

    static constexpr std::size_t kSize = 16;
    std::array<std::shared_ptr<const ParsedFormat>, kSize> slots_{};
};

// The traversal state of one statement over a parsed format.
class FormatCursor {
public:
    explicit FormatCursor(std::shared_ptr<const ParsedFormat> format);

    // next_format: the next node, reverting to the last top-level group
    // when the format is exhausted after a data descriptor. Null when no
    // node is left, after raising an error if reversion found none.
    const FormatNode* next(IoStatus& status);
    // unget_format: next returns f again.
    void unget(const FormatNode* f) { saved_format_ = f; }
    // format_error: raises a FORMAT error that shows the format with a
    // caret under the node f, or under the parser's position if f is null.
    void error(IoStatus& status, const FormatNode* f, std::string_view message) const;
    // The same for the parse error, raised after a fresh parse.
    void parse_error(IoStatus& status) const;
    // The format text, where the literals are.
    [[nodiscard]] const std::string& text() const { return format_->text(); }

    // Set by reversion, which starts a new record before the next item.
    bool reversion_flag = false;

private:
    const FormatNode* next0(int index);
    void revert();
    void raise(IoStatus& status, std::size_t offset, std::string message) const;

    std::shared_ptr<const ParsedFormat> format_;
    std::vector<int> count_;
    std::vector<int> current_;
    const FormatNode* saved_format_ = nullptr;
    bool reversion_ok_ = false;
};

}  // namespace barracuda::fortran::detail
