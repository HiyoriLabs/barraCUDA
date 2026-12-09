#include "app/system_clock.hpp"

#include <ctime>

namespace barracuda::app {

swan::LocalTime SystemClock::now() const {
    // As libgfortran's date_and_time: CLOCK_REALTIME, broken down by
    // localtime_r, with its microseconds truncated to milliseconds.
    timespec since_epoch{};
    (void)clock_gettime(CLOCK_REALTIME, &since_epoch);
    const std::time_t seconds = since_epoch.tv_sec;
    std::tm local{};
    (void)localtime_r(&seconds, &local);
    const long microseconds = since_epoch.tv_nsec / 1000;
    return {.year = 1900 + local.tm_year,
            .month = 1 + local.tm_mon,
            .day = local.tm_mday,
            .hour = local.tm_hour,
            .minute = local.tm_min,
            .second = local.tm_sec,
            .millisecond = static_cast<int>(microseconds / 1000)};
}

}  // namespace barracuda::app
