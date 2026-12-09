#pragma once

// XERFFT (fftpack51.ftn90): FFTPACK's error handler. It writes which
// argument of routine srname was invalid, as info numbers it, to standard
// output, and stops the program.
//
// On a device, where the transforms also run, XERFFT traps instead: no
// device run writes. The transforms call it with string literals, which the
// device's overload takes as C strings, of which device code must make no
// std::string_view (fortran/io.hpp).

#include <string_view>

#include "fortran/io.hpp"

namespace barracuda::swan {

[[noreturn]] void xerfft(fortran::Io& io, std::string_view srname, int info);

#ifdef __CUDA_ARCH__
// A device shortcut, in every device image: the error stops the run with a
// trap, without XERFFT's message, as a device's other errors do.
[[noreturn]] __device__ inline void xerfft(fortran::Io& /*io*/, const char* /*srname*/,
                                           int /*info*/) {
    __trap();
    __builtin_unreachable();
}
#endif

}  // namespace barracuda::swan
