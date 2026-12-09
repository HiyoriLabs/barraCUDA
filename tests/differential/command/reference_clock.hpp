#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The time SWAN's DATE_AND_TIME gives, which OCDTIM reads. The test binary
// links with --wrap=_gfortran_date_and_time, so SWAN's calls come here first.
// Each call goes on to libgfortran; once a test has set a time, its DATE and
// TIME arguments then get that time, as libgfortran prints one.

#include "command/clock.hpp"

namespace barracuda::differential::command {

// Makes DATE_AND_TIME give time from now on, in this process.
void set_reference_time(const swan::LocalTime& time);

// The port's clock that always reads one time.
class FixedClock final : public swan::Clock {
public:
    explicit FixedClock(const swan::LocalTime& time) : time_(time) {}

    [[nodiscard]] swan::LocalTime now() const override { return time_; }

private:
    swan::LocalTime time_;
};

}  // namespace barracuda::differential::command
