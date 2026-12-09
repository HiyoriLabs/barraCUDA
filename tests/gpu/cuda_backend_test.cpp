// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend's average of De Wit's biphase over the grid
// (ComputeBackend::smooth_biphase), SWBIPM on the host, against the CPU
// backend's, through the port. Each computation starts both backends on the
// same state; then the host's copies that the CUDA backend leaves behind go
// stale, as its sweeps leave them: the column of the biphase, of which SWBIPM
// sets only the elements of wet points within the subdomain, BPHTMP and the
// spectra at the boundary. The CUDA backend must average what the device
// holds, and after fetch the host must hold what the CPU backend computed, in
// two computations in a row, with and without a smoothing length LPAR. The
// waves at the boundary peak at a frequency whose wave length gives SWBIPM's
// average over a peak wave length a radius of one point, where the stale
// spectra, which have no peak, would give three.

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "backend/cuda/cuda_backend.hpp"
#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::backend::cuda {
namespace {

constexpr int kMxc = 7;
constexpr int kMyc = 5;
constexpr int kMdc = 8;
constexpr int kMsc = 6;
// What the stale copies on the host hold.
constexpr float kStale = -3.F;
// The grid spacing, the depth at the boundary, and the frequency at which the
// boundary's spectra peak. With LPAR 2 SWBIPM averages over 1 point each side
// of each point for this peak's wave length at this depth, about 77 m, and
// over 3 for that of the lowest frequency, about 161 m, which it takes where
// the spectra have no peak: MLX is FLOOR(CEILING(LW/DX/SQRT(2))/2).
constexpr float kDx = 40.F;
constexpr float kBoundaryDepth = 10.F;
constexpr int kPeak = 4;

// A computation's module state and SWCOMP's arrays: a basin of kMxc by kMyc
// points, one of them land, with a sea at every point that peaks at kPeak at
// the boundary at ix = 1, De Wit's biphase in BPHTMP, and the significant
// wave height of the waves coming in through that boundary in COMPDA's
// JHSIBC.
struct Basin {
    std::unique_ptr<model::Modules> m = std::make_unique<model::Modules>();
    fortran::Array<float, 2> compda;
    std::vector<float> spcdir = std::vector<float>(static_cast<std::size_t>(kMdc) * 6);
    std::vector<float> xcgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<float> ycgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<int> wwint = std::vector<int>(24);
    std::vector<float> wwawg = std::vector<float>(8);
    std::vector<float> wwswg = std::vector<float>(8);
    std::vector<int> islmin, nflim, nrscal;
    std::vector<std::vector<float>> convergence;

    [[nodiscard]] int mcgrd() const { return m->swcomm3.mcgrd; }

    [[nodiscard]] swan::Computation computation() {
        auto& g = m->m_genarr;
        const auto at = [&](std::size_t k) { return convergence.at(k).data(); };
        return {.ac2 = g.ac2.data(),
                .compda = compda.data(),
                .spcdir = spcdir.data(),
                .spcsig = g.spcsig.data(),
                .kgrpnt = g.kgrpnt.data(),
                .xcgrid = xcgrid.data(),
                .ycgrid = ycgrid.data(),
                .wwint = wwint.data(),
                .wwawg = wwawg.data(),
                .wwswg = wwswg.data(),
                .islmin = islmin.data(),
                .nflim = nflim.data(),
                .nrscal = nrscal.data(),
                .convergence = {.hsacc0 = at(0),
                                .hsacc1 = at(1),
                                .hsacc2 = at(2),
                                .sacc0 = at(3),
                                .sacc1 = at(4),
                                .sacc2 = at(5),
                                .hsdifc = at(6),
                                .tmdifc = at(7)},
                .i1grd = 1,
                .i2grd = mcgrd(),
                .i1myc = 1,
                .i2myc = kMyc};
    }

    // SWBIPM's HSIBC, as SWCOMP gives it: the bits of the JHSIBC column.
    [[nodiscard]] std::vector<int> hsibc() const {
        std::vector<int> bits;
        for (int ip = 1; ip <= mcgrd(); ++ip) {
            bits.push_back(std::bit_cast<int>(compda(ip, m->swcomm3.jhsibc)));
        }
        return bits;
    }
};

std::unique_ptr<Basin> basin(float lpar) {
    auto b = std::make_unique<Basin>();
    model::Modules& m = *b->m;
    auto& c3 = m.swcomm3;
    c3.mxc = kMxc;
    c3.myc = kMyc;
    c3.mdc = kMdc;
    c3.msc = kMsc;
    c3.grav = 9.81F;
    c3.pi = 3.14159265F;
    c3.pi2 = 2.F * c3.pi;
    c3.depmin = 0.05F;
    c3.dx = kDx;
    c3.dy = kDx;
    c3.cospc = 1.F;
    c3.sinpc = 0.F;
    // DCTA's triads, so that the start of an iteration clears the biphase.
    c3.itriad = 5;
    c3.ibiph = 3;
    c3.ptriad(9) = lpar;
    // COMPDA's columns as SWINIT lays them out, with the columns of the
    // quantities that no output asks for all 1.
    c3.mcmvar = 29;
    for (int model::Swcomm3::* const column :
         {&model::Swcomm3::jdsxb, &model::Swcomm3::jdsxs, &model::Swcomm3::jdsxw,
          &model::Swcomm3::jdsxm, &model::Swcomm3::jdsxv, &model::Swcomm3::jdsxi,
          &model::Swcomm3::jdsxt, &model::Swcomm3::jdsxl, &model::Swcomm3::jgenr,
          &model::Swcomm3::jgsxw, &model::Swcomm3::jreds, &model::Swcomm3::jrsxq,
          &model::Swcomm3::jrsxt, &model::Swcomm3::jrsxb, &model::Swcomm3::jrsxc,
          &model::Swcomm3::jtran, &model::Swcomm3::jtsxg, &model::Swcomm3::jtsxt,
          &model::Swcomm3::jtsxs, &model::Swcomm3::jrads}) {
        c3.*column = 1;
    }
    c3.jdiss = 2;
    c3.jqb = 4;
    c3.jdp2 = 8;
    c3.jleak = 21;
    c3.jhsibc = 25;
    c3.jursel = 27;
    c3.jbiph = 29;
    m.swcomm2.optg = 1;
    // A subdomain with a halo in the east, which SWBIPM leaves as it is.
    auto& par = m.m_parall;
    par.iammaster = true;
    par.lmxf = true;
    par.lmyf = true;
    par.lmyl = true;
    par.lmxl = false;

    auto& g = m.m_genarr;
    g.kgrpnt.allocate({kMxc, kMyc});
    int mcgrd = 1;
    for (int iy = 1; iy <= kMyc; ++iy) {
        for (int ix = 1; ix <= kMxc; ++ix) {
            g.kgrpnt(ix, iy) = (ix == kMxc && iy == 1) ? 1 : ++mcgrd;
        }
    }
    c3.mcgrd = mcgrd;
    g.spcsig.allocate({kMsc});
    float sigma = c3.pi2 * 0.06F;
    for (int is = 1; is <= kMsc; ++is) {
        g.spcsig(is) = sigma;
        sigma = sigma * 1.25F;
    }

    std::mt19937 rng(2051);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same basin every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    g.ac2.allocate({kMdc, kMsc, mcgrd});
    for (int iy = 1; iy <= kMyc; ++iy) {
        for (int ix = 1; ix <= kMxc; ++ix) {
            const int ip = g.kgrpnt(ix, iy);
            if (ip <= 1) {
                continue;
            }
            for (int is = 1; is <= kMsc; ++is) {
                const float scale = ix == 1 ? 0.001F : 0.01F;
                const float peak = ix == 1 && is == kPeak ? 0.05F : 0.F;
                for (int id = 1; id <= kMdc; ++id) {
                    g.ac2(id, is, ip) = scale * unit(rng) + peak;
                }
            }
        }
    }
    m.m_snl3.bphtmp.allocate({mcgrd});
    for (int ip = 2; ip <= mcgrd; ++ip) {
        m.m_snl3.bphtmp(ip) = 3.F * unit(rng) - 1.5F;
    }

    b->compda.allocate({mcgrd, c3.mcmvar});
    for (int iy = 1; iy <= kMyc; ++iy) {
        for (int ix = 1; ix <= kMxc; ++ix) {
            const int ip = g.kgrpnt(ix, iy);
            if (ip > 1) {
                b->compda(ip, c3.jdp2) = (ix == 1) ? kBoundaryDepth : 2.F + 12.F * unit(rng);
                b->compda(ip, c3.jhsibc) = (ix == 1) ? 0.5F + unit(rng) : 0.F;
            }
        }
    }
    for (int ip = 1; ip <= mcgrd; ++ip) {
        b->compda(ip, c3.jbiph) = 7.F;
    }
    const auto points = static_cast<std::size_t>(mcgrd);
    b->islmin.resize(points);
    b->nflim.resize(points);
    b->nrscal.resize(points);
    b->convergence.assign(8, std::vector<float>(points));
    return b;
}

// Where the n values at a and b first differ, or empty.
std::string difference(const float* a, const float* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return "element " + std::to_string(i) + ": " + std::to_string(a[i]) + " and " +
                   std::to_string(b[i]);
        }
    }
    return {};
}

TEST(CudaBackend, SmoothsDeWitsBiphaseAsTheCpuBackendDoes) {
    for (const float lpar : {0.F, 2.F}) {
        const auto cpu = basin(lpar);
        const auto gpu = basin(lpar);
        CudaBackend device(0);
        cpu::CpuBackend serial;
        fortran::Io io;
        for (int computation = 1; computation <= 2; ++computation) {
            serial.start(*cpu->m, cpu->computation());
            serial.start_iteration(*cpu->m);
            serial.smooth_biphase(*cpu->m, io, cpu->hsibc().data());
            serial.fetch();

            model::Modules& m = *gpu->m;
            const auto& c3 = m.swcomm3;
            device.start(m, gpu->computation());
            for (int ip = 1; ip <= gpu->mcgrd(); ++ip) {
                gpu->compda(ip, c3.jbiph) = kStale;
                m.m_snl3.bphtmp(ip) = kStale;
                if (gpu->compda(ip, c3.jhsibc) > 0.F) {
                    for (int is = 1; is <= kMsc; ++is) {
                        for (int id = 1; id <= kMdc; ++id) {
                            m.m_genarr.ac2(id, is, ip) = kStale;
                        }
                    }
                }
            }
            device.start_iteration(m);
            device.smooth_biphase(m, io, gpu->hsibc().data());
            const auto where = testing::Message()
                               << "LPAR " << lpar << ", computation " << computation;
            // SWBIPM read the device's spectra, which the host then holds, to
            // average over a peak wave length, and otherwise none.
            const auto& ac2 = m.m_genarr.ac2;
            if (lpar != 0.F) {
                EXPECT_EQ(difference(ac2.data(), cpu->m->m_genarr.ac2.data(),
                                     static_cast<std::size_t>(ac2.size())),
                          "")
                    << "AC2 after SWBIPM, " << where;
            } else {
                EXPECT_EQ(ac2(1, 1, m.m_genarr.kgrpnt(1, 1)), kStale)
                    << "AC2 after SWBIPM, " << where;
            }
            m.m_snl3.bphtmp.fill(kStale);
            device.fetch();

            EXPECT_EQ(difference(gpu->compda.data(), cpu->compda.data(),
                                 static_cast<std::size_t>(gpu->compda.size())),
                      "")
                << "COMPDA, " << where;
            EXPECT_EQ(difference(m.m_snl3.bphtmp.data(), cpu->m->m_snl3.bphtmp.data(),
                                 static_cast<std::size_t>(m.m_snl3.bphtmp.size())),
                      "")
                << "BPHTMP, " << where;
            EXPECT_EQ(difference(m.m_genarr.ac2.data(), cpu->m->m_genarr.ac2.data(),
                                 static_cast<std::size_t>(m.m_genarr.ac2.size())),
                      "")
                << "AC2, " << where;
        }
        // SWBIPM set the biphase at the wet points of the subdomain, and left
        // the others as the start of the iteration did.
        const auto& c3 = cpu->m->swcomm3;
        EXPECT_NE(cpu->compda(cpu->m->m_genarr.kgrpnt(2, 2), c3.jbiph), 0.F);
        EXPECT_EQ(cpu->compda(1, c3.jbiph), 0.F);
        EXPECT_EQ(cpu->compda(cpu->m->m_genarr.kgrpnt(kMxc, 2), c3.jbiph), 0.F);
    }
}

// Stale spectra at the boundary, which have no peak, would make SWBIPM
// average over three points each side rather than one: so the test above
// tells whether the CUDA backend averaged the device's spectra.
TEST(CudaBackend, AveragesOverARadiusThatStaleSpectraWouldChange) {
    const auto fresh = basin(2.F);
    const auto stale = basin(2.F);
    model::Modules& m = *stale->m;
    for (int iy = 1; iy <= kMyc; ++iy) {
        const int ip = m.m_genarr.kgrpnt(1, iy);
        for (int is = 1; is <= kMsc; ++is) {
            for (int id = 1; id <= kMdc; ++id) {
                m.m_genarr.ac2(id, is, ip) = kStale;
            }
        }
    }
    fortran::Io io;
    for (Basin* b : {fresh.get(), stale.get()}) {
        cpu::CpuBackend serial;
        serial.start(*b->m, b->computation());
        serial.start_iteration(*b->m);
        serial.smooth_biphase(*b->m, io, b->hsibc().data());
        serial.fetch();
    }
    const int jbiph = m.swcomm3.jbiph;
    EXPECT_NE(difference(&fresh->compda(1, jbiph), &stale->compda(1, jbiph),
                         static_cast<std::size_t>(stale->mcgrd())),
              "");
}

}  // namespace
}  // namespace barracuda::backend::cuda
