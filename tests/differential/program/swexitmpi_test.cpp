// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWEXITMPI against the reference: the serial build's does nothing, so the
// module state after it is the state before, after an error of any level
// and on any node.

#include <gtest/gtest.h>

#include <memory>

#include "corpus.hpp"
#include "model/modules.hpp"
#include "program/swexitmpi.hpp"
#include "program/swinitmpi.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swexitmpi_();

namespace barracuda::swan {
namespace {

using differential::program::join;

TEST(SwexitmpiDifferential, LeavesTheState) {
    for (int leverr = 0; leverr <= 4; ++leverr) {
        for (const int inode : {1, 2}) {
            SCOPED_TRACE(leverr);
            SCOPED_TRACE(inode);
            auto before = std::make_unique<model::Modules>();
            swinitmpi(*before);
            before->ocpcomm4.leverr = leverr;
            before->m_parall.inode = inode;
            before->m_parall.iammaster = inode == model::MParall::master;
            differential::store(*before);
            swexitmpi_();
            auto reference = std::make_unique<model::Modules>();
            differential::load(*reference);

            auto port = std::make_unique<model::Modules>(*before);
            swexitmpi();
            EXPECT_EQ(join(differential::differences(*port, *reference)), "");
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
