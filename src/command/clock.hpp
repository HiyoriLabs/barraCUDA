#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The wall clock SWAN reads with DATE_AND_TIME (in OCDTIM): the plan's Clock
// port. The program will read the system's local time; tests set a time.

namespace barracuda::swan {

// A local date and time, as DATE_AND_TIME's VALUES give it, less the zone.
struct LocalTime {
    int year = 0;
    int month = 0;
    int day = 0;
    int hour = 0;
    int minute = 0;
    int second = 0;
    int millisecond = 0;
};

class Clock {
public:
    Clock() = default;
    Clock(const Clock&) = default;
    Clock(Clock&&) = default;
    Clock& operator=(const Clock&) = default;
    Clock& operator=(Clock&&) = default;
    virtual ~Clock() = default;

    [[nodiscard]] virtual LocalTime now() const = 0;
};

}  // namespace barracuda::swan
