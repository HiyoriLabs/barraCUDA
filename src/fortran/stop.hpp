#pragma once

// The STOP statement, as libgfortran's runtime/stop.c executes it. A ported
// routine throws fortran::Stop where SWAN executes STOP, and the program's
// entry point catches it and returns report_stop's exit status:
//
//     STOP                          throw fortran::Stop();
//     STOP 2                        throw fortran::Stop(2);
//     STOP 'Too many warnings'      throw fortran::Stop("Too many warnings");
//
//     } catch (const fortran::Stop& stop) {
//         return fortran::report_stop(stop);
//     }

#include <exception>
#include <optional>
#include <string>
#include <string_view>

namespace barracuda::fortran {

class Stop : public std::exception {
public:
    // STOP
    Stop();
    // STOP n
    explicit Stop(int code);
    // STOP 'text'
    explicit Stop(std::string_view text);

    // "STOP", "STOP n" or "STOP text".
    [[nodiscard]] const char* what() const noexcept override { return what_.c_str(); }
    // n of STOP n.
    [[nodiscard]] const std::optional<int>& code() const noexcept { return code_; }
    // The text of STOP 'text', blanks included.
    [[nodiscard]] const std::optional<std::string>& text() const noexcept { return text_; }
    // The process exit status: n for STOP n, which the system truncates to
    // its low 8 bits as gfortran's exit(n) does, and 0 otherwise.
    [[nodiscard]] int status() const noexcept { return code_.value_or(0); }

private:
    std::optional<int> code_;
    std::optional<std::string> text_;
    std::string what_;
};

// The floating-point exceptions a STOP reports, as libgfortran's
// get_fpu_except_flags numbers them.
inline constexpr unsigned kFpInvalid = 0x01U;
inline constexpr unsigned kFpDenormal = 0x02U;
inline constexpr unsigned kFpDivideByZero = 0x04U;
inline constexpr unsigned kFpOverflow = 0x08U;
inline constexpr unsigned kFpUnderflow = 0x10U;
inline constexpr unsigned kFpInexact = 0x20U;

// The exceptions signalling now: on x86 the flags of the x87 status word and
// of MXCSR, denormal operand included, as libgfortran reads them.
[[nodiscard]] unsigned signalling_fp_exceptions();

// What a program gfortran 13 compiled with its default -ffpe-summary writes
// on standard error for this STOP while these exceptions are signalling: a
// note naming each of them except inexact, then "STOP n" or "STOP text".
// A plain STOP writes only the note.
[[nodiscard]] std::string stop_message(const Stop& stop, unsigned signalling);

// Writes stop_message for the exceptions signalling now on standard error and
// returns the exit status. Call it before the program's Io is destroyed, as
// gfortran writes the message before exit() flushes and closes its units.
[[nodiscard]] int report_stop(const Stop& stop);

}  // namespace barracuda::fortran
