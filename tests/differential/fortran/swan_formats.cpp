// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "swan_formats.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <istream>
#include <map>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace barracuda::differential::io {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kNone = std::string::npos;

// gfortran reads 72 columns of a fixed-form line, and pads a shorter line
// with blanks, which a literal continued on the next line keeps. Columns 1
// to 5 hold the label and column 6 marks a continuation line.
constexpr std::size_t kFixedLineLength = 72;
constexpr std::size_t kContinuationColumn = 5;

// One statement, with its comments removed and its continuation lines
// joined. line is where it starts.
struct Statement {
    int line = 0;
    std::string label;
    std::string text;
};

bool is_quote(char c) {
    return c == '\'' || c == '"';
}

bool is_digit(char c) {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

std::string trim(std::string_view text) {
    const std::size_t first = text.find_first_not_of(" \t");
    if (first == kNone) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(" \t");
    return std::string(text.substr(first, last - first + 1));
}

std::string upper(std::string_view text) {
    std::string result(text);
    std::transform(result.begin(), result.end(), result.begin(), [](char c) {
        return static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    });
    return result;
}

std::size_t skip_blanks(std::string_view text, std::size_t at) {
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t')) {
        ++at;
    }
    return at;
}

// Removes the '!' comment from a line that starts inside a literal opened
// by quote, or outside any if quote is 0, and returns the quote of the
// literal still open at the end of the line. A doubled quote closes the
// literal and opens it again.
char strip_comment(std::string& line, char quote) {
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quote != 0) {
            if (c == quote) {
                quote = 0;
            }
        } else if (is_quote(c)) {
            quote = c;
        } else if (c == '!') {
            line.resize(i);
            break;
        }
    }
    return quote;
}

// The text with what is inside its literals blanked, so that only code is
// left for the patterns below, at the same offsets.
std::string without_literals(std::string_view text) {
    std::string result(text);
    char quote = 0;
    for (char& c : result) {
        if (quote != 0) {
            if (c == quote) {
                quote = 0;
            } else {
                c = ' ';
            }
        } else if (is_quote(c)) {
            quote = c;
        }
    }
    return result;
}

// Adds the statements of a line of text that ';' separates. The first one
// takes the label.
void add_statements(std::vector<Statement>& statements, int line, const std::string& label,
                    std::string_view text) {
    const std::string code = without_literals(text);
    std::size_t start = 0;
    bool first = true;
    while (start <= text.size()) {
        std::size_t end = code.find(';', start);
        if (end == kNone) {
            end = text.size();
        }
        std::string part = trim(text.substr(start, end - start));
        if (!part.empty()) {
            statements.push_back({line, first ? label : std::string(), std::move(part)});
        }
        first = false;
        start = end + 1;
    }
}

std::vector<Statement> fixed_form_statements(std::istream& in) {
    std::vector<Statement> statements;
    int start = 0;
    std::string label;
    std::string text;
    bool open = false;
    char quote = 0;
    std::string line;
    for (int number = 1; std::getline(in, line); ++number) {
        if (line.size() > kFixedLineLength) {
            line.resize(kFixedLineLength);
        }
        const std::size_t first = line.find_first_not_of(' ');
        const bool comment = first == kNone || line[0] == 'C' || line[0] == 'c' || line[0] == '*' ||
                             (line[first] == '!' && first != kContinuationColumn);
        if (comment) {
            continue;
        }
        line.resize(kFixedLineLength, ' ');
        const bool continuation =
            line[kContinuationColumn] != ' ' && line[kContinuationColumn] != '0';
        if (!continuation) {
            if (open) {
                add_statements(statements, start, label, text);
            }
            open = true;
            start = number;
            label = trim(std::string_view(line).substr(0, kContinuationColumn));
            text.clear();
            quote = 0;
        }
        std::string body = line.substr(kContinuationColumn + 1);
        quote = strip_comment(body, quote);
        text += body;
    }
    if (open) {
        add_statements(statements, start, label, text);
    }
    return statements;
}

std::vector<Statement> free_form_statements(std::istream& in) {
    std::vector<Statement> statements;
    int start = 0;
    std::string label;
    std::string text;
    bool continued = false;
    char quote = 0;
    std::string line;
    for (int number = 1; std::getline(in, line); ++number) {
        std::size_t first = line.find_first_not_of(" \t");
        if (first == kNone || line[first] == '!') {
            continue;
        }
        if (!continued) {
            if (line[first] == '#') {
                continue;
            }
            start = number;
            label.clear();
            text.clear();
            quote = 0;
            std::size_t end = first;
            while (end < line.size() && is_digit(line[end])) {
                ++end;
            }
            if (end > first && end < line.size() && (line[end] == ' ' || line[end] == '\t')) {
                label = line.substr(first, end - first);
                first = skip_blanks(line, end);
            }
        } else if (line[first] == '&') {
            ++first;
        } else if (quote != 0) {
            // A literal continued without '&' goes on from the first column.
            first = 0;
        }
        std::string body = line.substr(first);
        quote = strip_comment(body, quote);
        const std::size_t last = body.find_last_not_of(" \t");
        continued = last != kNone && body[last] == '&';
        if (continued) {
            text += body.substr(0, last);
            continue;
        }
        text += body;
        add_statements(statements, start, label, text);
    }
    return statements;
}

// The offset just past the parenthesis that closes the one at open, in
// code without literals, or the end of code if none does.
std::size_t past_parenthesis(std::string_view code, std::size_t open) {
    int depth = 0;
    for (std::size_t i = open; i < code.size(); ++i) {
        if (code[i] == '(') {
            ++depth;
        } else if (code[i] == ')' && --depth == 0) {
            return i + 1;
        }
    }
    return code.size();
}

// The items of a list in text, split at the commas of code, its copy
// without literals, outside parentheses.
std::vector<std::string> split_items(std::string_view text, std::string_view code) {
    std::vector<std::string> items;
    int depth = 0;
    std::size_t start = 0;
    for (std::size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '(') {
            ++depth;
        } else if (code[i] == ')') {
            --depth;
        } else if (code[i] == ',' && depth == 0) {
            items.push_back(trim(text.substr(start, i - start)));
            start = i + 1;
        }
    }
    items.push_back(trim(text.substr(start)));
    return items;
}

// The value of the literal text starts with and the offset past it, or
// nothing if text does not start with a whole literal.
std::optional<std::pair<std::string, std::size_t>> literal(std::string_view text) {
    if (text.empty() || !is_quote(text[0])) {
        return std::nullopt;
    }
    const char quote = text[0];
    std::string value;
    std::size_t i = 1;
    while (i < text.size()) {
        if (text[i] != quote) {
            value += text[i++];
        } else if (i + 1 < text.size() && text[i + 1] == quote) {
            value += quote;
            i += 2;
        } else {
            return std::pair{value, i + 1};
        }
    }
    return std::nullopt;
}

// A statement that starts a program unit, which has its own labels.
// Interface bodies do not count, as they hold no statements with labels.
const std::regex kProgramUnit(R"((^|[^A-Z0-9_])(SUBROUTINE|FUNCTION|PROGRAM)\s+[A-Z])");
const std::regex kInterface(R"(^(ABSTRACT\s+)?INTERFACE\b)");
const std::regex kEndInterface(R"(^END\s*INTERFACE\b)");
const std::regex kSpecifier(R"(^([A-Z]+)\s*=\s*[^=].*$)");
const std::regex kName(R"(^[A-Z][A-Z0-9_]*$)");

class Scanner {
public:
    explicit Scanner(SwanSources& sources) : sources_(sources) {}

    void scan(const fs::path& path) {
        std::ifstream in(path);
        file_ = path.filename().string();
        const std::vector<Statement> statements =
            path.extension() == ".f90" ? free_form_statements(in) : fixed_form_statements(in);
        for (const Statement& statement : statements) {
            visit(statement);
        }
        end_program_unit();
        ++sources_.files;
    }

private:
    // A statement's use of the FORMAT statement with label.
    struct Reference {
        std::string label;
        bool read = false;
        std::string where;
    };

    void visit(const Statement& statement) {
        const std::string where = file_ + ":" + std::to_string(statement.line);
        const std::string code = without_literals(upper(statement.text));
        // The regular expressions only run on the few statements that can
        // match them, as they are slow.
        const auto mentions = [&](std::string_view word) { return code.find(word) != kNone; };
        const bool interface = mentions("INTERFACE");
        if (interface && std::regex_search(code, kInterface)) {
            ++interfaces_;
        } else if (interface && std::regex_search(code, kEndInterface)) {
            --interfaces_;
        } else if (interfaces_ == 0 && !code.starts_with("END") &&
                   (mentions("SUBROUTINE") || mentions("FUNCTION") || mentions("PROGRAM")) &&
                   std::regex_search(code, kProgramUnit)) {
            end_program_unit();
        }

        // A data transfer statement can follow a logical IF.
        std::size_t at = 0;
        if (code.starts_with("IF")) {
            const std::size_t open = skip_blanks(code, 2);
            if (open < code.size() && code[open] == '(') {
                at = skip_blanks(code, past_parenthesis(code, open));
            }
        }
        const auto keyword = [&](std::string_view word) {
            return code.compare(at, word.size(), word) == 0 ? skip_blanks(code, at + word.size())
                                                            : kNone;
        };
        const auto opens = [&](std::size_t next) {
            return next < code.size() && code[next] == '(';
        };

        if (const std::size_t next = keyword("FORMAT"); opens(next) && !statement.label.empty()) {
            const std::string label = std::to_string(std::stoi(statement.label));
            if (!labels_.emplace(label, sources_.formats.size()).second) {
                sources_.problems.push_back(where + ": a second FORMAT labelled " + label);
            }
            sources_.formats.push_back({.where = where,
                                        .text = trim(std::string_view(statement.text).substr(next)),
                                        .read = false,
                                        .written = false});
            return;
        }
        for (const bool read : {true, false}) {
            const std::size_t next = keyword(read ? "READ" : "WRITE");
            if (opens(next)) {
                const std::size_t end = past_parenthesis(code, next) - 1;
                control_list(
                    where, read,
                    split_items(std::string_view(statement.text).substr(next + 1, end - next - 1),
                                std::string_view(code).substr(next + 1, end - next - 1)));
                return;
            }
        }
        // PRINT f, and READ f without a control list.
        for (const bool read : {true, false}) {
            const std::string_view word = read ? "READ" : "PRINT";
            const std::size_t next = at + word.size();
            if (code.compare(at, word.size(), word) == 0 && next < code.size() &&
                std::string_view(" *'\"0123456789").find(code[next]) != kNone) {
                const std::size_t from = skip_blanks(code, next);
                format_specifier(where, read,
                                 split_items(std::string_view(statement.text).substr(from),
                                             std::string_view(code).substr(from))
                                     .front());
                return;
            }
        }
    }

    // FMT= or the second item, if positional, holds the format.
    void control_list(const std::string& where, bool read, const std::vector<std::string>& items) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            const std::string item = upper(items[i]);
            std::smatch match;
            if (std::regex_match(item, match, kSpecifier)) {
                if (match[1] == "FMT") {
                    const std::size_t value = skip_blanks(item, item.find('=') + 1);
                    format_specifier(where, read, items[i].substr(value));
                }
            } else if (i == 1) {
                format_specifier(where, read, items[i]);
            }
        }
    }

    void format_specifier(const std::string& where, bool read, const std::string& format) {
        if (format == "*") {
            return;
        }
        if (!format.empty() && std::all_of(format.begin(), format.end(), is_digit)) {
            references_.push_back({std::to_string(std::stoi(format)), read, where});
            return;
        }
        if (const auto value = literal(format);
            value && trim(format.substr(value->second)).empty()) {
            sources_.formats.push_back(
                {.where = where, .text = value->first, .read = read, .written = !read});
            return;
        }
        if (std::regex_match(upper(format), kName)) {
            sources_.format_variables.insert(upper(format));
            return;
        }
        sources_.problems.push_back(where + ": the format " + format);
    }

    // Matches the program unit's references with its FORMAT statements. A
    // FORMAT statement that no statement uses counts as written.
    void end_program_unit() {
        for (const Reference& reference : references_) {
            const auto found = labels_.find(reference.label);
            if (found == labels_.end()) {
                sources_.problems.push_back(reference.where + ": no FORMAT statement labelled " +
                                            reference.label);
                continue;
            }
            SwanFormat& format = sources_.formats[found->second];
            (reference.read ? format.read : format.written) = true;
        }
        for (const auto& [label, index] : labels_) {
            SwanFormat& format = sources_.formats[index];
            format.written = format.written || !format.read;
        }
        labels_.clear();
        references_.clear();
    }

    SwanSources& sources_;
    std::string file_;
    std::map<std::string, std::size_t> labels_;
    std::vector<Reference> references_;
    int interfaces_ = 0;
};

}  // namespace

SwanSources scan_swan_sources(const std::string& directory) {
    std::vector<fs::path> paths;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        const fs::path& path = entry.path();
        if (path.extension() == ".f" || path.extension() == ".f90") {
            paths.push_back(path);
        }
    }
    std::sort(paths.begin(), paths.end());
    SwanSources sources;
    Scanner scanner(sources);
    for (const fs::path& path : paths) {
        scanner.scan(path);
    }
    return sources;
}

}  // namespace barracuda::differential::io
