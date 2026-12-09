#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The system's wall clock, which bcuda gives SWAN: the local time to the
// millisecond, read as gfortran's DATE_AND_TIME reads it.

#include "command/clock.hpp"

namespace barracuda::app {

class SystemClock final : public swan::Clock {
public:
    [[nodiscard]] swan::LocalTime now() const override;
};

}  // namespace barracuda::app
