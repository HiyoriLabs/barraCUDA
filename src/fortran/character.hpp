#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CHARACTER*N: exactly N bytes, padded with blanks on assignment and
// truncated when too long, as Fortran assigns strings. A default-constructed
// value is N NUL bytes, like a module variable in static storage.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace barracuda::fortran {

// Fortran's comparison of two strings, as A .EQ. B: the shorter operand
// counts as padded with blanks.
inline bool equal(std::string_view a, std::string_view b) {
    const std::size_t n = std::max(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const char ca = i < a.size() ? a[i] : ' ';
        const char cb = i < b.size() ? b[i] : ' ';
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
class Character {
public:
    Character() = default;
    Character(std::string_view text) { assign(text); }  // NOLINT(google-explicit-constructor)
    // A string literal, so a member can start as Fortran's DATA value.
    template <std::size_t M>
    Character(const char (&text)[M])  // NOLINT(google-explicit-constructor)
        : Character(std::string_view(text, M - 1)) {}

    Character& operator=(std::string_view text) {
        assign(text);
        return *this;
    }
    template <std::size_t M>
    Character& operator=(const char (&text)[M]) {
        assign(std::string_view(text, M - 1));
        return *this;
    }
    template <std::size_t M>
    Character& operator=(const Character<M>& other) {
        assign(other.view());
        return *this;
    }

    [[nodiscard]] static constexpr std::size_t len() { return N; }
    [[nodiscard]] std::string_view view() const { return {data_.data(), N}; }
    [[nodiscard]] std::string str() const { return std::string(view()); }

    // TRIM(S) and LEN_TRIM(S).
    [[nodiscard]] std::string_view trimmed() const {
        return view().substr(0, static_cast<std::size_t>(len_trim()));
    }
    [[nodiscard]] int len_trim() const {
        std::size_t n = N;
        while (n > 0 && data_[n - 1] == ' ') {
            --n;
        }
        return static_cast<int>(n);
    }

    // S(i:i) and S(i:j), 1-based.
    char& operator()(int i) {
        assert(i >= 1 && static_cast<std::size_t>(i) <= N);
        return data_[static_cast<std::size_t>(i - 1)];
    }
    [[nodiscard]] char operator()(int i) const {
        assert(i >= 1 && static_cast<std::size_t>(i) <= N);
        return data_[static_cast<std::size_t>(i - 1)];
    }
    [[nodiscard]] std::string_view substr(int i, int j) const {
        assert(i >= 1 && j <= static_cast<int>(N));
        if (j < i) {
            return {};
        }
        return view().substr(static_cast<std::size_t>(i - 1), static_cast<std::size_t>(j - i + 1));
    }

    // S and S(i:j) as a writable record, for an internal WRITE or a READ.
    [[nodiscard]] std::span<char> span() { return {data_.data(), N}; }
    [[nodiscard]] std::span<char> span(int i, int j) {
        assert(i >= 1 && j <= static_cast<int>(N));
        if (j < i) {
            return {};
        }
        return span().subspan(static_cast<std::size_t>(i - 1), static_cast<std::size_t>(j - i + 1));
    }

    // Fortran comparison: the shorter operand counts as padded with blanks.
    friend bool operator==(const Character& a, std::string_view b) { return equal(a.view(), b); }
    template <std::size_t M>
    friend bool operator==(const Character& a, const Character<M>& b) {
        return equal(a.view(), b.view());
    }

    [[nodiscard]] char* data() { return data_.data(); }
    [[nodiscard]] const char* data() const { return data_.data(); }

private:
    void assign(std::string_view text) {
        const std::size_t n = std::min(N, text.size());
        std::copy_n(text.begin(), n, data_.begin());
        std::fill(data_.begin() + static_cast<std::ptrdiff_t>(n), data_.end(), ' ');
    }

    std::array<char, N> data_{};
};

// INDEX(STRING, SUBSTRING): the 1-based start of the first occurrence, or 0.
inline int index(std::string_view string, std::string_view substring) {
    const std::size_t at = string.find(substring);
    return at == std::string_view::npos ? 0 : static_cast<int>(at) + 1;
}

// TRIM(S) of a dummy argument or a substring.
inline std::string_view trim(std::string_view string) {
    std::size_t n = string.size();
    while (n > 0 && string[n - 1] == ' ') {
        --n;
    }
    return string.substr(0, n);
}

}  // namespace barracuda::fortran
