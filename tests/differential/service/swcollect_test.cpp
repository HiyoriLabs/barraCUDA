// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOLLECT against the reference in a serial run: a field of MCGRD values
// and a full field of MXC*MYC values, with and without the trace. The values
// beyond the field stay as they were.

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/swcollect.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swcollect_(float* fieldgl, const float* field, const int* full);

namespace barracuda::swan {
namespace {

std::string compare(const std::string& name, bool full, bool ltrace) {
    std::mt19937 rng(4180);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> value(-1.F, 1.F);
    std::vector<float> field(40);
    for (float& f : field) {
        f = value(rng);
    }
    const std::vector<float> before(48, 7.F);
    std::vector<float> port = before;
    std::vector<float> ref = before;
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;

    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.swcomm3.mxc = 8;
        m.swcomm3.myc = 5;
        m.swcomm3.mcgrd = 31;
        m.ocpcomm4.ltrace = ltrace;
        m.ocpcomm4.itrace = 2;
    };
    c.reference = [&] {
        differential::store(m);
        const int full_ref = full ? 1 : 0;
        swcollect_(ref.data(), field.data(), &full_ref);
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swcollect(port_after, io, port.data(), field.data(), full);
    };
    c.differences = [&] {
        return differential::mismatches<float>(port, ref) +
               differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

TEST(Swcollect, Serial) {
    EXPECT_EQ(compare("points", false, false), "");
    EXPECT_EQ(compare("full", true, false), "");
    EXPECT_EQ(compare("traced", false, true), "");
}

}  // namespace
}  // namespace barracuda::swan
