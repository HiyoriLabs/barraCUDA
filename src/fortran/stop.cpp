#include "fortran/stop.hpp"

#include <array>
#include <cfenv>
#include <string>
#include <string_view>
#include <utility>

#include "fortran/io_error.hpp"

namespace barracuda::fortran {

namespace {

// gfortran's default -ffpe-summary: every exception but inexact.
constexpr unsigned kFpeSummary =
    kFpInvalid | kFpDenormal | kFpDivideByZero | kFpOverflow | kFpUnderflow;

}  // namespace

Stop::Stop() : what_("STOP") {}

Stop::Stop(int code) : code_(code), what_("STOP " + std::to_string(code)) {}

Stop::Stop(std::string_view text) : text_(std::string(text)), what_("STOP " + std::string(text)) {}

unsigned signalling_fp_exceptions() {
    constexpr unsigned kAll =
        kFpInvalid | kFpDenormal | kFpDivideByZero | kFpOverflow | kFpUnderflow | kFpInexact;
#if defined(__x86_64__) && defined(__GLIBC__)
    // fegetenv stores the x87 status word and MXCSR, whose low six bits are
    // the flags libgfortran's get_fpu_except_flags combines, denormal operand
    // included, which fetestexcept leaves out.
    std::fenv_t env{};
    (void)std::fegetenv(&env);
    return (static_cast<unsigned>(env.__status_word) | env.__mxcsr) & kAll;
#else
    const int raised = std::fetestexcept(FE_ALL_EXCEPT);
    constexpr std::array<std::pair<int, unsigned>, 5> kFlags = {{{FE_INVALID, kFpInvalid},
                                                                 {FE_DIVBYZERO, kFpDivideByZero},
                                                                 {FE_OVERFLOW, kFpOverflow},
                                                                 {FE_UNDERFLOW, kFpUnderflow},
                                                                 {FE_INEXACT, kFpInexact}}};
    unsigned flags = 0;
    for (const auto& [fe, flag] : kFlags) {
        if ((raised & fe) != 0) {
            flags |= flag;
        }
    }
    return flags & kAll;
#endif
}

std::string stop_message(const Stop& stop, unsigned signalling) {
    // report_exception's order.
    constexpr std::array<std::pair<unsigned, std::string_view>, 5> kNames = {{
        {kFpInvalid, " IEEE_INVALID_FLAG"},
        {kFpDivideByZero, " IEEE_DIVIDE_BY_ZERO"},
        {kFpOverflow, " IEEE_OVERFLOW_FLAG"},
        {kFpUnderflow, " IEEE_UNDERFLOW_FLAG"},
        {kFpDenormal, " IEEE_DENORMAL"},
    }};
    std::string message;
    if ((signalling & kFpeSummary) != 0) {
        message = "Note: The following floating-point exceptions are signalling:";
        for (const auto& [flag, name] : kNames) {
            if ((signalling & flag) != 0) {
                message += name;
            }
        }
        message += '\n';
    }
    if (stop.code().has_value()) {
        message += "STOP " + std::to_string(stop.code().value()) + '\n';
    } else if (stop.text().has_value()) {
        message += "STOP " + stop.text().value() + '\n';
    }
    return message;
}

int report_stop(const Stop& stop) {
    detail::write_stderr(stop_message(stop, signalling_fp_exceptions()));
    return stop.status();
}

}  // namespace barracuda::fortran
