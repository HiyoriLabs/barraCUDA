// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINITMPI against the reference: the module state after it, from the
// initial state and from drawn values of every variable it sets and of
// variables beside them that it leaves.

#include <gtest/gtest.h>

#include <memory>
#include <random>

#include "corpus.hpp"
#include "lists.hpp"
#include "model/modules.hpp"
#include "program/swinitmpi.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swinitmpi_();

namespace barracuda::swan {
namespace {

using differential::program::join;
using differential::program::Rng;

void expect_same(const model::Modules& before) {
    differential::store(before);
    swinitmpi_();
    auto reference = std::make_unique<model::Modules>();
    differential::load(*reference);

    auto port = std::make_unique<model::Modules>(before);
    swinitmpi(*port);
    EXPECT_EQ(join(differential::differences(*port, *reference)), "");
}

TEST(SwinitmpiDifferential, SetsTheInitialState) {
    expect_same(*std::make_unique<model::Modules>());
}

TEST(SwinitmpiDifferential, SetsDrawnState) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> integer(-3, 5);
    std::bernoulli_distribution coin(0.5);
    for (int trial = 0; trial < 20; ++trial) {
        SCOPED_TRACE(trial);
        auto m = std::make_unique<model::Modules>();
        model::Ocpcomm4& o4 = m->ocpcomm4;
        o4.leverr = integer(rng);
        o4.maxerr = integer(rng);
        o4.itrace = integer(rng);
        o4.itest = integer(rng);
        o4.ltrace = coin(rng);
        model::MParall& par = m->m_parall;
        par.inode = integer(rng);
        par.nproc = integer(rng);
        par.parll = coin(rng);
        par.iammaster = coin(rng);
        par.swint = integer(rng);
        expect_same(*m);
    }
}

}  // namespace
}  // namespace barracuda::swan
