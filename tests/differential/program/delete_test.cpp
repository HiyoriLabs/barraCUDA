// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DELETE against the reference on each of its five lists: with the flag
// false, even over nodes and allocated arrays left in the list; with one
// node and with several; with every pointer array allocated, none, or a
// draw of them; and with OPS heads of every PSTYPE, whose XQ and YQ
// DELETEOPS frees only for 'R'. The port frees its copy of the state stored
// in the reference, and the two must agree after the call.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "lists.hpp"
#include "model/modules.hpp"
#include "program/delete.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void probe_delete_fops();
void probe_delete_forq();
void probe_delete_fbndfil();
void probe_delete_fbs();
void probe_delete_fbgp();
}

namespace barracuda::swan {
namespace {

using differential::program::Rng;

std::string join(const std::vector<std::string>& lines) {
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

// Deletes every list of before in the reference and in the port, expects the
// same state after, and returns the reference's.
std::unique_ptr<model::Modules> expect_same(const model::Modules& before) {
    differential::store(before);
    probe_delete_fops();
    probe_delete_forq();
    probe_delete_fbndfil();
    probe_delete_fbs();
    probe_delete_fbgp();
    auto reference = std::make_unique<model::Modules>();
    differential::load(*reference);
    differential::program::load_q(*reference);

    auto port = std::make_unique<model::Modules>(before);
    delete_list(port->outp_data.fops, port->outp_data.lops);
    delete_list(port->outp_data.forq, port->outp_data.lorq);
    delete_list(port->m_bndspec.fbndfil, port->m_bndspec.lbfils);
    delete_list(port->m_bndspec.fbs, port->m_bndspec.lbs);
    delete_list(port->m_bndspec.fbgp, port->m_bndspec.lbgp);
    EXPECT_EQ(join(differential::differences(*port, *reference)), "");
    return reference;
}

TEST(DeleteDifferential, LeavesListsWhoseFlagIsFalse) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const int nodes : {1, 3}) {
        auto m = std::make_unique<model::Modules>();
        differential::program::fill_lists(*m, rng, nodes, 'R', false, true);
        differential::program::set_flags(*m, false);
        SCOPED_TRACE(nodes);
        expect_same(*m);
    }
}

TEST(DeleteDifferential, FreesOneNode) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const bool allocate : {true, false}) {
        auto m = std::make_unique<model::Modules>();
        differential::program::fill_lists(*m, rng, 1, 'R', false, allocate);
        differential::program::set_flags(*m, true);
        SCOPED_TRACE(allocate);
        expect_same(*m);
    }
}

TEST(DeleteDifferential, FreesSeveralNodes) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int draw = 0; draw < 12; ++draw) {
        auto m = std::make_unique<model::Modules>();
        const int nodes = 2 + (draw % 4);
        differential::program::fill_lists(*m, rng, nodes, 'P', draw % 3 == 0, draw % 3 == 1);
        differential::program::set_flags(*m, true);
        SCOPED_TRACE(draw);
        expect_same(*m);
    }
}

TEST(DeleteDifferential, FreesXqAndYqOnlyOfRayHeads) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const char pstype : differential::program::kPstypes) {
        for (const int nodes : {1, 3}) {
            auto m = std::make_unique<model::Modules>();
            differential::program::fill_lists(*m, rng, nodes, pstype, false, true);
            differential::program::set_flags(*m, true);
            SCOPED_TRACE(std::string("PSTYPE '") + pstype + "', " + std::to_string(nodes) +
                         " nodes");
            const auto after = expect_same(*m);
            EXPECT_EQ(after->outp_data.fops.front().xq.allocated(), pstype != 'R');
            EXPECT_EQ(after->outp_data.fops.front().yq.allocated(), pstype != 'R');
        }
    }
}

TEST(DeleteDifferential, FreesEachFlaggedListAlone) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int flag = 0; flag < 5; ++flag) {
        auto m = std::make_unique<model::Modules>();
        differential::program::fill_lists(*m, rng, 3, 'R', true, false);
        differential::program::set_flags(*m, false);
        const std::array<bool*, 5> flags = {&m->outp_data.lops, &m->outp_data.lorq,
                                            &m->m_bndspec.lbfils, &m->m_bndspec.lbs,
                                            &m->m_bndspec.lbgp};
        *flags.at(static_cast<std::size_t>(flag)) = true;
        SCOPED_TRACE(flag);
        expect_same(*m);
    }
}

}  // namespace
}  // namespace barracuda::swan
