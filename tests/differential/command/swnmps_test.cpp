// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWNMPS against the reference, called on a command that NWLINE has started:
// names of FRAME and HOTFILE sets, which give their grid's size and
// direction, and of other sets; the first of two sets with the same name; an
// unknown name, with no set at all and with some; a name too long, cut to
// one that exists; a name not quoted, which is a keyword; the default
// BOTTGRID; and with trace and test output.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "command/nwline.hpp"
#include "command/swnmps.hpp"
#include "scenario.hpp"
#include "session.hpp"

extern "C" void swnmps_(char* psname, char* pstype, int* mip, int* ierr, std::size_t psname_len,
                        std::size_t pstype_len);

extern "C" void nwline_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::Outputs;
using differential::command::reference_state;

constexpr int kCalls = 10;

void add_set(model::Modules& m, std::string_view type, std::string_view name, int mip,
             std::pair<int, int> grid, float alpha) {
    model::Opsdat set;
    set.pstype = type;
    set.psname = name;
    set.mip = mip;
    set.opi(1) = grid.first;
    set.opi(2) = grid.second;
    set.opr(1) = 1.5F;
    set.opr(5) = alpha;
    auto& data = m.outp_data;
    if (!data.lops) {
        data.fops.assign(1, set);
        data.lops = true;
    } else {
        data.fops.push_back(set);
    }
}

// The sets of output locations the tests name.
void sets(model::Modules& m) {
    add_set(m, "F", "FR1", 0, {11, 21}, 30.5F);
    add_set(m, "H", "HOT1", 4, {7, 9}, -12.25F);
    add_set(m, "C", "CURVE1", 17, {3, 4}, 45.0F);
    add_set(m, "P", "PTS", 3, {0, 0}, 1.0F);
    add_set(m, "F", "BOTTGRID", 0, {101, 51}, 0.0F);
    add_set(m, "P", "TOOLONGN", 2, {0, 0}, 0.0F);
    add_set(m, "N", "NEST", 12, {2, 6}, 90.0F);
    add_set(m, "C", "PTS", 99, {5, 5}, 5.0F);
}

class Swnmps : public differential::command::SessionTest {
protected:
    // Calls SWNMPS kCalls times, recording its arguments, ALPQ and the item.
    void expect_finds(std::string input, std::string_view what,
                      std::function<void(model::Modules&)> setup) {
        expect_same({.input = std::move(input),
                     .setup = std::move(setup),
                     .swan =
                         [](Outputs& out) {
                             nwline_();
                             for (int call = 0; call < kCalls; ++call) {
                                 std::string psname = "????????";
                                 std::string pstype = "?";
                                 int mip = -1;
                                 int ierr = -1;
                                 swnmps_(psname.data(), pstype.data(), &mip, &ierr, psname.size(),
                                         pstype.size());
                                 record(out, psname, pstype, mip, ierr, reference_state());
                             }
                         },
                     .port =
                         [](model::Modules& m, fortran::Io& io, Outputs& out) {
                             nwline(m, io);
                             for (int call = 0; call < kCalls; ++call) {
                                 std::string psname = "????????";
                                 fortran::Character<1> pstype = "?";
                                 int mip = -1;
                                 int ierr = -1;
                                 swnmps(m, io, std::span<char>(psname), pstype, mip, ierr);
                                 record(out, psname, pstype.view(), mip, ierr, m);
                             }
                         }},
                    what);
    }

private:
    static void record(Outputs& out, std::string_view psname, std::string_view pstype, int mip,
                       int ierr, const model::Modules& m) {
        out.add("PSNAME", psname);
        out.add("PSTYPE", pstype);
        out.add("MIP", mip);
        out.add("IERR", ierr);
        out.add("ALPQ", m.swcomm1.alpq);
        add_item(out, m);
    }
};

TEST_F(Swnmps, Names) {
    expect_finds("'FR1' 'HOT1' 'CURVE1' 'PTS' 'NEST' BOTTGRID 'FR1'\n",
                 "every type, a name twice, and the default after the command", sets);
    expect_finds("'NOTTHERE' 'FR1' 'NINECHARS' 'TOOLONGNAME' 'MUCHTOOLONGNAME' 'fr1'\n",
                 "unknown, too long by one and by more, and lower-case names", sets);
}

TEST_F(Swnmps, NoSets) {
    expect_finds("'FR1' 'BOTTGRID'\n", "no set at all", {});
    expect_finds("", "no set at all, and an empty file", {});
}

TEST_F(Swnmps, TraceAndTest) {
    const auto traced = [](model::Modules& m) {
        sets(m);
        m.ocpcomm4.itrace = 3;
        m.ocpcomm4.ltrace = true;
        m.ocpcomm4.itest = 100;
    };
    expect_finds("'FR1' 'NOTTHERE' 'PTS' 'TOOLONGNAME'\n", "with trace and test output", traced);
}

}  // namespace
}  // namespace barracuda::swan
