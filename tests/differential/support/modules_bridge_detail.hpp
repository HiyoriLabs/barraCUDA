#pragma once

// Helpers for the generated modules_bridge.cpp: gfortran's array descriptor,
// and bitwise copies and comparisons of each kind of module variable.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::differential::detail {

// gfortran's array descriptor (libgfortran.h, GCC 8 and later).
struct DescriptorDim {
    std::ptrdiff_t stride;
    std::ptrdiff_t lower_bound;
    std::ptrdiff_t upper_bound;
};

struct DescriptorType {
    std::size_t elem_len;
    int version;
    signed char rank;
    signed char type;
    short attribute;
};

template <std::size_t Rank>
struct Descriptor {
    void* base_addr;
    std::size_t offset;
    DescriptorType dtype;
    std::ptrdiff_t span;
    std::array<DescriptorDim, Rank> dim;
};

// gfortran's type codes for the descriptor.
inline constexpr signed char kBtInteger = 1;
inline constexpr signed char kBtReal = 3;

template <std::size_t N>
void copy_bytes(const char* from, fortran::Character<N>& to) {
    std::memcpy(to.data(), from, N);
}
template <std::size_t N>
void copy_bytes(const fortran::Character<N>& from, char* to) {
    std::memcpy(to, from.data(), N);
}
template <std::size_t N, fortran::Index... E>
void copy_bytes(const char* from, fortran::Fixed<fortran::Character<N>, E...>& to) {
    static_assert(sizeof(fortran::Character<N>) == N);
    std::memcpy(static_cast<void*>(to.data()), from, N * (E * ...));
}
template <std::size_t N, fortran::Index... E>
void copy_bytes(const fortran::Fixed<fortran::Character<N>, E...>& from, char* to) {
    std::memcpy(to, static_cast<const void*>(from.data()), N * (E * ...));
}

template <typename F, typename T, fortran::Index... E>
void copy_elements(const F* from, fortran::Fixed<T, E...>& to) {
    for (fortran::Index i = 0; i < (E * ...); ++i) {
        if constexpr (std::is_same_v<T, bool>) {
            to.data()[i] = from[i] != 0;
        } else {
            to.data()[i] = from[i];
        }
    }
}
template <typename T, typename F, fortran::Index... E>
void copy_elements(const fortran::Fixed<T, E...>& from, F* to) {
    for (fortran::Index i = 0; i < (E * ...); ++i) {
        if constexpr (std::is_same_v<T, bool>) {
            to[i] = from.data()[i] ? 1 : 0;
        } else {
            to[i] = from.data()[i];
        }
    }
}

template <typename T, std::size_t Rank>
void load_allocatable(const Descriptor<Rank>& d, fortran::Array<T, Rank>& a) {
    if (d.base_addr == nullptr) {
        a.deallocate();
        return;
    }
    std::array<fortran::Bounds, Rank> bounds;
    for (std::size_t k = 0; k < Rank; ++k) {
        bounds[k] = {d.dim[k].lower_bound, d.dim[k].upper_bound};
    }
    a.allocate(bounds);
    const auto* base = static_cast<const T*>(d.base_addr);
    // Walk the elements in column-major order, as Array stores them.
    std::array<std::ptrdiff_t, Rank> index{};
    for (std::size_t k = 0; k < Rank; ++k) {
        index[k] = d.dim[k].lower_bound;
    }
    for (fortran::Index n = 0; n < a.size(); ++n) {
        std::ptrdiff_t at = static_cast<std::ptrdiff_t>(d.offset);
        for (std::size_t k = 0; k < Rank; ++k) {
            at += index[k] * d.dim[k].stride;
        }
        a.data()[n] = base[at];
        for (std::size_t k = 0; k < Rank; ++k) {
            if (++index[k] <= d.dim[k].upper_bound) {
                break;
            }
            index[k] = d.dim[k].lower_bound;
        }
    }
}

template <typename T, std::size_t Rank>
void store_allocatable(const fortran::Array<T, Rank>& a, Descriptor<Rank>& d) {
    std::free(d.base_addr);  // NOLINT(cppcoreguidelines-no-malloc): gfortran allocates with malloc
    d.base_addr = nullptr;
    if (!a.allocated()) {
        return;
    }
    const auto bytes = static_cast<std::size_t>(a.size()) * sizeof(T);
    d.base_addr = std::malloc(bytes == 0 ? 1 : bytes);  // NOLINT(cppcoreguidelines-no-malloc)
    // An empty Array's data() may be null, which memcpy forbids even for no bytes.
    if (bytes > 0) {
        std::memcpy(d.base_addr, a.data(), bytes);
    }
    std::ptrdiff_t stride = 1;
    std::ptrdiff_t offset = 0;
    for (std::size_t k = 0; k < Rank; ++k) {
        d.dim[k] = {stride, a.lbound(k), a.ubound(k)};
        offset -= a.lbound(k) * stride;
        stride *= a.ubound(k) - a.lbound(k) + 1;
    }
    d.offset = static_cast<std::size_t>(offset);
    d.dtype = {sizeof(T), 0, static_cast<signed char>(Rank),
               std::is_integral_v<T> ? kBtInteger : kBtReal, 0};
    d.span = static_cast<std::ptrdiff_t>(sizeof(T));
}

template <typename T>
std::string show(T value) {
    std::ostringstream s;
    if constexpr (std::is_same_v<T, float>) {
        s.precision(9);
        s << value << " (0x" << std::hex << std::bit_cast<std::uint32_t>(value) << ")";
    } else if constexpr (std::is_same_v<T, double>) {
        s.precision(17);
        s << value << " (0x" << std::hex << std::bit_cast<std::uint64_t>(value) << ")";
    } else {
        s << value;
    }
    return s.str();
}

template <typename T>
bool same_bits(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename T>
void compare_scalar(const char* label, const T& a, const T& b, std::vector<std::string>& out) {
    if (!same_bits(a, b)) {
        out.push_back(std::string(label) + ": " + show(a) + " vs " + show(b));
    }
}

template <std::size_t N>
void compare_bytes(const char* label, const fortran::Character<N>& a,
                   const fortran::Character<N>& b, std::vector<std::string>& out) {
    if (a.view() != b.view()) {
        out.push_back(std::string(label) + ": '" + a.str() + "' vs '" + b.str() + "'");
    }
}
template <std::size_t N, fortran::Index... E>
void compare_bytes(const char* label, const fortran::Fixed<fortran::Character<N>, E...>& a,
                   const fortran::Fixed<fortran::Character<N>, E...>& b,
                   std::vector<std::string>& out) {
    for (fortran::Index i = 0; i < (E * ...); ++i) {
        if (a.data()[i].view() != b.data()[i].view()) {
            out.push_back(std::string(label) + "[" + std::to_string(i) + "]: '" +
                          a.data()[i].str() + "' vs '" + b.data()[i].str() + "'");
            return;
        }
    }
}

template <typename T>
void compare_range(const char* label, const T* a, const T* b, fortran::Index n,
                   std::vector<std::string>& out) {
    fortran::Index count = 0;
    std::string first;
    for (fortran::Index i = 0; i < n; ++i) {
        if (!same_bits(a[i], b[i])) {
            if (count++ == 0) {
                first = "element " + std::to_string(i) + " (from 0): " + show(a[i]) + " vs " +
                        show(b[i]);
            }
        }
    }
    if (count > 0) {
        out.push_back(std::string(label) + ": " + std::to_string(count) + " of " +
                      std::to_string(n) + " elements differ; first at " + first);
    }
}

template <typename T, fortran::Index... E>
void compare_elements(const char* label, const fortran::Fixed<T, E...>& a,
                      const fortran::Fixed<T, E...>& b, std::vector<std::string>& out) {
    compare_range(label, a.data(), b.data(), (E * ...), out);
}

template <typename T, std::size_t Rank>
void compare_allocatable(const char* label, const fortran::Array<T, Rank>& a,
                         const fortran::Array<T, Rank>& b, std::vector<std::string>& out) {
    if (a.allocated() != b.allocated()) {
        out.push_back(std::string(label) + ": allocated " + (a.allocated() ? "yes" : "no") +
                      " vs " + (b.allocated() ? "yes" : "no"));
        return;
    }
    if (!a.allocated()) {
        return;
    }
    for (std::size_t k = 0; k < Rank; ++k) {
        if (a.lbound(k) != b.lbound(k) || a.ubound(k) != b.ubound(k)) {
            out.push_back(std::string(label) + ": bounds of dimension " + std::to_string(k + 1) +
                          " differ");
            return;
        }
    }
    compare_range(label, a.data(), b.data(), a.size(), out);
}

}  // namespace barracuda::differential::detail
