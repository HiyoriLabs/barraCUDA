// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "app/system_clock.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <ctime>
#include <optional>
#include <string>
#include <tuple>

namespace barracuda::app {
namespace {

// Puts the process in the time zone TZ names, and back in its own afterwards.
class ScopedZone {
public:
    explicit ScopedZone(const char* zone) {
        if (const char* old = std::getenv("TZ")) {
            old_ = old;
        }
        ::setenv("TZ", zone, 1);
        ::tzset();
    }
    ScopedZone(const ScopedZone&) = delete;
    ScopedZone(ScopedZone&&) = delete;
    ScopedZone& operator=(const ScopedZone&) = delete;
    ScopedZone& operator=(ScopedZone&&) = delete;
    ~ScopedZone() {
        if (old_) {
            ::setenv("TZ", old_->c_str(), 1);
        } else {
            ::unsetenv("TZ");
        }
        ::tzset();
    }

private:
    std::optional<std::string> old_;
};

// CLOCK_REALTIME in seconds since the epoch and milliseconds.
std::tuple<std::time_t, long> realtime() {
    timespec since_epoch{};
    (void)clock_gettime(CLOCK_REALTIME, &since_epoch);
    return {since_epoch.tv_sec, since_epoch.tv_nsec / 1000000};
}

// The clock reads the local time, not UTC's, to the millisecond: as a time it
// lies between the realtime clock's readings just before and just after it.
TEST(SystemClock, ReadsTheLocalTimeToTheMillisecond) {
    // 14 hours east of UTC, so the local hour, and often the date, are not
    // UTC's.
    const ScopedZone zone("XXX-14");
    const auto before = realtime();
    const swan::LocalTime now = SystemClock().now();
    const auto after = realtime();

    std::tm fields{};
    fields.tm_year = now.year - 1900;
    fields.tm_mon = now.month - 1;
    fields.tm_mday = now.day;
    fields.tm_hour = now.hour;
    fields.tm_min = now.minute;
    fields.tm_sec = now.second;
    constexpr std::time_t kZoneOffset = std::time_t{14} * 3600;
    const std::tuple<std::time_t, long> read = {timegm(&fields) - kZoneOffset, now.millisecond};
    EXPECT_LE(before, read);
    EXPECT_LE(read, after);
}

}  // namespace
}  // namespace barracuda::app
