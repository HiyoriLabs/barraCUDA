// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SVALQI against the reference: regular input grids, rotated or not, in two
// dimensions and one, at points inside, on the edges of, just outside and
// far outside the grid, with exception values in the input; and curvilinear
// input grids, unstaggered and staggered, at every computational grid point
// of a subdomain; and, by the port alone, a staggered field of its usual
// size, which SWAN reads past its end.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" float svalqi_(const float* xp, const float* yp, const int* igrid, const float* arrinp,
                         const int* zero, const int* ixc, const int* iyc);

namespace barracuda::swan {
namespace {

constexpr float kException = -99.F;

// Input values of an mxg by myg grid, with room for the elements SWAN reads
// past the end on staggered grids. About one in ten is the exception value.
// The room holds 0, which the port takes there, where SWAN's value would be
// undefined without it.
std::vector<float> input_values(std::mt19937& rng, int mxg, int myg) {
    std::uniform_real_distribution<float> value(-5.F, 40.F);
    std::bernoulli_distribution exception(0.1);
    std::vector<float> arrinp((static_cast<std::size_t>(mxg) * static_cast<std::size_t>(myg + 2)) +
                              2);
    for (float& a : arrinp) {
        a = exception(rng) ? kException : value(rng);
    }
    std::fill(arrinp.begin() + (static_cast<std::ptrdiff_t>(mxg) * myg), arrinp.end(), 0.F);
    return arrinp;
}

// Compares SVALQI at each (xp, yp, ixc, iyc) for both ZERO values and checks
// that both sides leave the module state alike.
void compare(const model::Modules& m0, int igrid, const std::vector<float>& arrinp,
             const std::vector<std::array<float, 2>>& points,
             const std::vector<std::array<int, 2>>& indices) {
    model::Modules m = m0;
    differential::store(m);
    fortran::Io io;
    std::vector<float> port;
    std::vector<float> ref;
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (const int zero : {0, 1}) {
            const float xp = points[i][0];
            const float yp = points[i][1];
            const int ixc = indices[i][0];
            const int iyc = indices[i][1];
            port.push_back(svalqi(m, io, xp, yp, igrid, arrinp.data(), zero, ixc, iyc));
            ref.push_back(svalqi_(&xp, &yp, &igrid, arrinp.data(), &zero, &ixc, &iyc));
        }
    }
    EXPECT_EQ(differential::mismatches<float>(port, ref), "") << "igrid " << igrid;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
}

TEST(Svalqi, RegularInputGrid) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (const int igrid : {1, 7}) {
        for (const int myg : {1, 2, 5}) {
            for (const float alpha : {0.F, 0.5F, 2.3F, -1.2F}) {
                constexpr int mxg = 6;
                model::Modules m{};
                m.swcomm2.igtype(igrid) = 1;
                m.swcomm2.mxg(igrid) = mxg;
                m.swcomm2.myg(igrid) = myg;
                m.swcomm2.xpg(igrid) = 1250.F;
                m.swcomm2.ypg(igrid) = -730.F;
                m.swcomm2.dxg(igrid) = 200.F;
                m.swcomm2.dyg(igrid) = 150.F;
                m.swcomm2.cospg(igrid) = math::cos(alpha);
                m.swcomm2.sinpg(igrid) = math::sin(alpha);
                m.swcomm2.excfld(igrid) = kException;
                const std::vector<float> arrinp = input_values(rng, mxg, myg);

                // Points at grid coordinates (u, v): the nodes and the
                // edges exactly, then random ones from well outside to well
                // inside.
                std::vector<std::array<float, 2>> points;
                std::vector<std::array<int, 2>> indices;
                const auto add = [&](float u, float v) {
                    const float du = u * m.swcomm2.dxg(igrid);
                    const float dv = v * m.swcomm2.dyg(igrid);
                    points.push_back({m.swcomm2.xpg(igrid) + (du * m.swcomm2.cospg(igrid)) -
                                          (dv * m.swcomm2.sinpg(igrid)),
                                      m.swcomm2.ypg(igrid) + (du * m.swcomm2.sinpg(igrid)) +
                                          (dv * m.swcomm2.cospg(igrid))});
                    indices.push_back({3, 2});
                };
                for (int j = 0; j < myg; ++j) {
                    for (int i = 0; i < mxg; ++i) {
                        add(static_cast<float>(i), static_cast<float>(j));
                    }
                }
                for (const float edge : {-0.1F, -0.09F, -0.11F, static_cast<float>(mxg) - 0.9F,
                                         static_cast<float>(mxg) - 0.89F}) {
                    add(edge, 0.5F);
                    add(1.5F, edge);
                }
                for (int k = 0; k < 300; ++k) {
                    add((unit(rng) * static_cast<float>(mxg + 2)) - 1.5F,
                        (unit(rng) * static_cast<float>(myg + 2)) - 1.5F);
                }
                compare(m, igrid, arrinp, points, indices);
            }
        }
    }
}

TEST(Svalqi, CurvilinearInputGrid) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::array<float, 2>> staggers = {
        {0.F, 0.F},  {0.009F, -0.009F}, {0.01F, 0.F},  {0.5F, 0.5F},
        {0.5F, 0.F}, {0.F, 0.5F},       {0.25F, -0.3F}};
    for (const auto& [stagx, stagy] : staggers) {
        for (const int mxf : {1, 3}) {
            constexpr int igrid = 2;
            constexpr int mxg = 7;
            constexpr int myg = 6;
            model::Modules m{};
            m.swcomm2.igtype(igrid) = 2;
            m.swcomm2.mxg(igrid) = mxg;
            m.swcomm2.myg(igrid) = myg;
            m.swcomm2.stagx(igrid) = stagx;
            m.swcomm2.stagy(igrid) = stagy;
            m.swcomm2.excfld(igrid) = kException;
            m.m_parall.mxf = mxf;
            m.m_parall.myf = 4 - mxf;
            const std::vector<float> arrinp = input_values(rng, mxg, myg);

            std::vector<std::array<float, 2>> points;
            std::vector<std::array<int, 2>> indices;
            for (int iyc = 1; iyc <= myg + 1 - m.m_parall.myf; ++iyc) {
                for (int ixc = 1; ixc <= mxg + 1 - mxf; ++ixc) {
                    points.push_back(
                        {17.F * static_cast<float>(ixc), -3.F * static_cast<float>(iyc)});
                    indices.push_back({ixc, iyc});
                }
            }
            compare(m, igrid, arrinp, points, indices);
        }
    }
}

// A staggered field of its usual size, a value at each mesh's centre. SWAN
// takes the mesh after a point's, so next to the last column it reads the
// next row's first elements, as gfortran addresses them, and next to the far
// corner it reads past the field's end, where its value is undefined and the
// port takes 0. With no reference value there, this tests the port alone.
TEST(Svalqi, StaggeredFieldReadPastItsEnd) {
    constexpr int igrid = 2;
    constexpr int mxg = 7;
    constexpr int myg = 6;
    model::Modules m{};
    m.swcomm2.igtype(igrid) = 2;
    m.swcomm2.mxg(igrid) = mxg;
    m.swcomm2.myg(igrid) = myg;
    m.swcomm2.stagx(igrid) = 0.5F;
    m.swcomm2.stagy(igrid) = 0.5F;
    m.swcomm2.excfld(igrid) = kException;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    // Element n holds n.
    std::vector<float> arrinp(static_cast<std::size_t>(mxg * myg));
    for (std::size_t k = 0; k < arrinp.size(); ++k) {
        arrinp[k] = static_cast<float>(k + 1);
    }
    fortran::Io io;
    // At (6, 2), elements 21 and 28, and 22 and 29 from the next rows.
    EXPECT_EQ(svalqi(m, io, 0.F, 0.F, igrid, arrinp.data(), 0, mxg - 1, 2),
              (21.F + 28.F + 22.F + 29.F) / 4.F);
    // At (6, 5), element 42, the last; 49, 43 and 50 are past the end.
    EXPECT_EQ(svalqi(m, io, 0.F, 0.F, igrid, arrinp.data(), 0, mxg - 1, myg - 1), 42.F / 4.F);
}

}  // namespace
}  // namespace barracuda::swan
