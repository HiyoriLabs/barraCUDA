// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWEXCHG against the reference. Without PARLL it returns at once. With
// PARLL, the serial build sends and receives nothing, so the values that
// SWEXCHG collects in its work array for the neighbours end up in the
// points it would receive from them, a later neighbour's values over an
// earlier's. The test exchanges a field over overlaps of different lengths
// with up to four neighbours, and checks that an error level that stops
// SWAN makes it return after the first neighbour.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fortran/io.hpp"
#include "service/swexchg.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swexchg_(float* field, const int* kgrpnt);

namespace barracuda::swan {
namespace {

constexpr int mxc = 12;
constexpr int myc = 8;

enum class Side : std::uint8_t { left, right, bottom, top };

// The point numbers of a subdomain of mxc by myc points with a corner of
// land.
std::vector<int> points(int& mcgrd) {
    std::vector<int> kgrpnt(static_cast<std::size_t>(mxc) * myc);
    mcgrd = 1;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const bool land = ix + iy <= 4;
            kgrpnt.at((ix - 1) + (mxc * (iy - 1))) = land ? 1 : ++mcgrd;
        }
    }
    return kgrpnt;
}

// IBLKAD for neighbours on the given sides, each sending the row or column
// next to its halo and receiving the halo.
std::vector<int> blocks(const std::vector<Side>& sides) {
    const auto nneigh = static_cast<int>(sides.size());
    std::vector<int> iblkad((std::size_t{3} * sides.size()) + 1);
    iblkad[0] = nneigh;
    for (int inb = 1; inb <= nneigh; ++inb) {
        const Side side = sides.at(inb - 1);
        const bool column = side == Side::left || side == Side::right;
        const int novlu = column ? myc : mxc;
        const std::size_t entry = std::size_t{3} * static_cast<std::size_t>(inb);
        iblkad.at(entry - 2) = 10 + inb;
        iblkad.at(entry - 1) = static_cast<int>(side);
        iblkad.at(entry) = static_cast<int>(iblkad.size()) + 1;
        const auto index = [](int ix, int iy) { return ix + (mxc * (iy - 1)); };
        std::vector<int> send;
        std::vector<int> receive;
        for (int k = 1; k <= novlu; ++k) {
            switch (side) {
                case Side::left:
                    send.push_back(index(2, k));
                    receive.push_back(index(1, k));
                    break;
                case Side::right:
                    send.push_back(index(mxc - 1, k));
                    receive.push_back(index(mxc, k));
                    break;
                case Side::bottom:
                    send.push_back(index(k, 2));
                    receive.push_back(index(k, 1));
                    break;
                case Side::top:
                    send.push_back(index(k, myc - 1));
                    receive.push_back(index(k, myc));
                    break;
            }
        }
        iblkad.push_back(novlu);
        iblkad.insert(iblkad.end(), send.begin(), send.end());
        iblkad.insert(iblkad.end(), receive.begin(), receive.end());
    }
    return iblkad;
}

TEST(Swexchg, MatchesReference) {
    struct Case {
        bool parll;
        std::vector<Side> sides;
        int leverr;
        int maxerr;
    };
    const std::vector<Case> cases = {
        {false, {Side::left, Side::top}, 0, 0},
        {true, {}, 0, 0},
        {true, {Side::right}, 0, 0},
        {true, {Side::top, Side::left}, 0, 0},
        {true, {Side::left, Side::top}, 0, 0},
        {true, {Side::bottom, Side::right, Side::left, Side::top}, 2, 0},
        {true, {Side::top, Side::bottom, Side::right}, 4, 0},
        {true, {Side::top, Side::bottom, Side::right}, 4, -1},
    };
    for (const Case& c : cases) {
        int mcgrd = 0;
        const std::vector<int> kgrpnt = points(mcgrd);
        model::Modules m{};
        m.swcomm3.mxc = mxc;
        m.swcomm3.myc = myc;
        m.swcomm3.mcgrd = mcgrd;
        m.m_parall.parll = c.parll;
        m.m_parall.swreal = 7;
        m.ocpcomm4.leverr = c.leverr;
        m.ocpcomm4.maxerr = c.maxerr;
        const std::vector<int> iblkad = blocks(c.sides);
        m.m_parall.iblkad.allocate({static_cast<int>(iblkad.size())});
        for (std::size_t i = 0; i < iblkad.size(); ++i) {
            m.m_parall.iblkad(static_cast<int>(i) + 1) = iblkad[i];
        }
        differential::store(m);
        fortran::Io io;

        std::vector<float> field(mcgrd);
        for (int i = 0; i < mcgrd; ++i) {
            field[i] = 0.5F + (0.25F * static_cast<float>(i));
        }
        std::vector<float> field_ref = field;
        swexchg(m, io, field.data(), kgrpnt.data());
        swexchg_(field_ref.data(), kgrpnt.data());
        EXPECT_EQ(differential::mismatches<float>(field, field_ref), "")
            << "parll " << c.parll << " neighbours " << c.sides.size() << " leverr " << c.leverr;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
