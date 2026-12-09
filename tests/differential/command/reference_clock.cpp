#include "reference_clock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <optional>

namespace barracuda::differential::command {
namespace {

std::optional<swan::LocalTime> reference_time;

// libgfortran's fstrcpy: text into the Fortran string to, cut or padded
// with blanks to its length.
void copy_padded(char* to, int length, const char* text, int text_length) {
    const int copied = std::min(length, text_length);
    std::copy_n(text, copied, to);
    std::fill_n(to + copied, length - copied, ' ');
}

}  // namespace

void set_reference_time(const swan::LocalTime& time) {
    reference_time = time;
}

}  // namespace barracuda::differential::command

// The arguments of libgfortran's date_and_time: DATE, TIME, ZONE and VALUES,
// absent when null, and the lengths of the first three.
extern "C" void
__real__gfortran_date_and_time(  // NOLINT(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
    char* date, char* time, char* zone, void* values, int date_length, int time_length,
    int zone_length);

extern "C" void
__wrap__gfortran_date_and_time(  // NOLINT(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
    char* date, char* time, char* zone, void* values, int date_length, int time_length,
    int zone_length) {
    __real__gfortran_date_and_time(date, time, zone, values, date_length, time_length, zone_length);
    const auto& now = barracuda::differential::command::reference_time;
    if (!now) {
        return;
    }
    using barracuda::differential::command::copy_padded;
    // date_and_time.c's DATE_LEN and TIME_LEN, and its formats.
    constexpr int date_length_c = 8;
    constexpr int time_length_c = 10;
    if (date != nullptr) {
        std::array<char, date_length_c + 1> text{};
        (void)std::snprintf(text.data(), text.size(), "%04d%02d%02d", now->year, now->month,
                            now->day);
        copy_padded(date, date_length, text.data(), date_length_c);
    }
    if (time != nullptr) {
        std::array<char, time_length_c + 1> text{};
        (void)std::snprintf(text.data(), text.size(), "%02d%02d%02d.%03d", now->hour, now->minute,
                            now->second, now->millisecond);
        copy_padded(time, time_length, text.data(), time_length_c);
    }
}
