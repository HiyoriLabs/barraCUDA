// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/unsupported.hpp"

namespace barracuda::backend::cuda {

namespace {

// The options the diagnostic image's cases don't verify, by name, or empty:
// those that unsupported() refused when the image gained ADDDIS. A change
// that lets the normal image run one of them leaves it here, until a case
// verifies it with the diagnostic image, which may also need the image's own
// copies of the device state that the option reads.
std::string unverified_option(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    // Only the normal image runs the exact quadruplets (physics/swintfxnl.hpp).
    if (c3.iquad >= 51 && c3.iquad <= 53) {
        return "the exact quadruplets (QUAD 51 to 53)";
    }
    return {};
}

}  // namespace

std::string diagnostic_unsupported(const model::Modules& m) {
    const std::string option = unverified_option(m);
    if (option.empty()) {
        return {};
    }
    if (m.swcomm3.ladds) {
        return option + " with ADDDIS output";
    }
    if (!sweep_output(m).empty()) {
        return option + " in a computation whose sweeps write";
    }
    return option + " in the diagnostic device image";
}

}  // namespace barracuda::backend::cuda
