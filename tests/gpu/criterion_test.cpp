// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend's stopping criteria against the CPU backend's, which runs
// SWSTPC's and SACCUR's loops as SWAN does, on a grid with exception points.
// Each of them has the dummy grid point's index, 1, so SWAN's loops take that
// index once for each exception point in every phase. Below DEPMIN -1 the
// dummy point's depth, -1, is wet, and in SWSTPC each occurrence then changes
// what the next one reads. Two evaluations of each criterion, with the dummy
// point wet and dry, its spectrum empty, as a sweep leaves it, or not, and
// with one exception point, two in one warp, and many in different blocks.
// The ACCUR of each evaluation, and every array the criteria write, must
// have the same bits on both backends.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "backend/cuda/cuda_backend.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda {
namespace {

constexpr int mdc = 6;
constexpr int msc = 5;
constexpr int mxc = 20;
constexpr int myc = 14;
constexpr int mcgrd = (mxc * myc) + 1;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

std::size_t extent(int n) {
    return static_cast<std::size_t>(n);
}

// SWCOMP's arrays that a backend computes on, and those that start() takes
// besides, which the criteria don't read.
struct Arrays {
    explicit Arrays(int mcmvar)
        : compda(extent(mcgrd) * extent(mcmvar)),
          convergence(8, std::vector<float>(extent(mcgrd))) {
        // SWCOMP's start (swcomp.cpp).
        for (float& h : convergence[1]) {
            h = 99999.F;
        }
    }

    std::vector<float> ac2 = std::vector<float>(nbins * extent(mcgrd));
    std::vector<float> compda;
    std::vector<std::vector<float>> convergence;
    std::vector<float> spcdir = std::vector<float>(extent(mdc) * 6);
    std::vector<float> xcgrid = std::vector<float>(extent(mxc) * extent(myc));
    std::vector<float> ycgrid = std::vector<float>(extent(mxc) * extent(myc));
    std::array<int, 24> wwint{};
    std::array<float, 8> wwawg{};
    std::array<float, 8> wwswg{};
    std::vector<int> islmin = std::vector<int>(extent(mcgrd));
    std::vector<int> nflim = std::vector<int>(extent(mcgrd));
    std::vector<int> nrscal = std::vector<int>(extent(mcgrd));

    swan::Computation computation(float* spectra, const int* kgrpnt, const float* spcsig) {
        return {.ac2 = spectra,
                .compda = compda.data(),
                .spcdir = spcdir.data(),
                .spcsig = spcsig,
                .kgrpnt = kgrpnt,
                .xcgrid = xcgrid.data(),
                .ycgrid = ycgrid.data(),
                .wwint = wwint.data(),
                .wwawg = wwawg.data(),
                .wwswg = wwswg.data(),
                .islmin = islmin.data(),
                .nflim = nflim.data(),
                .nrscal = nrscal.data(),
                .convergence = {.hsacc0 = convergence[0].data(),
                                .hsacc1 = convergence[1].data(),
                                .hsacc2 = convergence[2].data(),
                                .sacc0 = convergence[3].data(),
                                .sacc1 = convergence[4].data(),
                                .sacc2 = convergence[5].data(),
                                .hsdifc = convergence[6].data(),
                                .tmdifc = convergence[7].data()},
                .i1myc = 1,
                .i2myc = myc};
    }
};

// Where the CUDA backend's values first differ from the CPU backend's, or
// nothing.
std::string difference(const std::string& name, const std::vector<float>& cuda,
                       const std::vector<float>& cpu) {
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(cuda[i]) != std::bit_cast<std::uint32_t>(cpu[i])) {
            return name + "[" + std::to_string(i) + "]: cuda " + std::to_string(cuda[i]) +
                   ", cpu " + std::to_string(cpu[i]);
        }
    }
    return "";
}

struct Case {
    const char* name;
    std::vector<std::pair<int, int>> exceptions;
};

TEST(DeviceCriterion, ExceptionPointsCountAsInSwansLoops) {
    // Points (ix, iy) run in blocks of 128 threads, ix after iy, 14 to an ix.
    const std::vector<Case> cases = {
        {"one exception point", {{5, 7}}},
        {"two in one warp", {{5, 7}, {5, 8}}},
        {"nine in three blocks",
         {{1, 1}, {5, 7}, {5, 8}, {9, 3}, {10, 1}, {12, 10}, {17, 13}, {19, 2}, {20, 14}}},
    };
    backend::cuda::CudaBackend cuda;
    backend::cpu::CpuBackend cpu;
    for (const Case& layout : cases) {
        for (const auto criterion :
             {swan::StoppingCriterion::kStopc, swan::StoppingCriterion::kAccur}) {
            for (const float depmin : {-2.F, 0.05F}) {
                for (const bool empty : {true, false}) {
                    SCOPED_TRACE(
                        std::string(layout.name) +
                        (criterion == swan::StoppingCriterion::kStopc ? ", STOPC" : ", ACCUR") +
                        ", DEPMIN " + std::to_string(depmin) +
                        (empty ? ", empty dummy spectrum" : ", dummy spectrum"));
                    // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp): the same samples every run
                    std::mt19937 rng(4151);
                    std::uniform_real_distribution<float> unit(0.F, 1.F);
                    std::uniform_real_distribution<float> noise(-1.F, 1.F);

                    const auto m = std::make_unique<model::Modules>();
                    auto& c3 = m->swcomm3;
                    c3.mdc = mdc;
                    c3.msc = msc;
                    c3.mcgrd = mcgrd;
                    c3.mxc = mxc;
                    c3.myc = myc;
                    // SWINIT's columns of COMPDA.
                    c3.jdhs = 6;
                    c3.jdp2 = 8;
                    c3.jdtm = 20;
                    c3.jhs = 26;
                    c3.mcmvar = 29;
                    c3.depmin = depmin;
                    c3.frintf = 0.1906204F;
                    c3.ddir = 1.0471976F;
                    c3.pi2 = 6.2831855F;
                    // A negative DABS, so that SWSTPC's curvature decides.
                    c3.pnums(1) = 0.01F;
                    c3.pnums(2) = -2.F;
                    c3.pnums(3) = 1000.F;
                    c3.pnums(15) = 0.005F;
                    c3.pnums(16) = 1000.F;
                    m->m_parall.lmxf = true;
                    m->m_parall.lmxl = true;
                    m->m_parall.lmyf = true;
                    m->m_parall.lmyl = true;
                    m->m_parall.mxf = 1;
                    m->m_parall.myf = 1;
                    auto& g = m->m_genarr;
                    g.kgrpnt.allocate({mxc, myc});
                    g.ac2.allocate({mdc, msc, mcgrd});
                    g.spcsig.allocate({msc});
                    for (int is = 1; is <= msc; ++is) {
                        g.spcsig(is) = 0.3F * std::pow(1.21F, static_cast<float>(is - 1));
                    }
                    for (int iy = 1; iy <= myc; ++iy) {
                        for (int ix = 1; ix <= mxc; ++ix) {
                            g.kgrpnt(ix, iy) = ((iy - 1) * mxc) + ix + 1;
                        }
                    }
                    for (const auto& [ix, iy] : layout.exceptions) {
                        g.kgrpnt(ix, iy) = 1;
                    }

                    Arrays on_cpu(c3.mcmvar);
                    Arrays on_cuda(c3.mcmvar);
                    // The depths: SWRBC's -1 at the dummy point, and a few dry
                    // points.
                    for (Arrays* a : {&on_cpu, &on_cuda}) {
                        for (int i = 1; i <= mcgrd; ++i) {
                            a->compda[extent((c3.jdp2 - 1) * mcgrd) + extent(i - 1)] =
                                i == 1 ? -1.F : (i % 23 == 0 ? -3.F : 10.F);
                        }
                    }
                    // Each point's spectrum, and how much it changes from one
                    // evaluation to the next.
                    std::vector<float> base(nbins * extent(mcgrd));
                    for (float& e : base) {
                        e = 0.1F + unit(rng);
                    }
                    std::vector<float> variation(extent(mcgrd));
                    for (float& v : variation) {
                        v = std::pow(10.F, -4.F + (3.F * unit(rng)));
                    }

                    for (int evaluation = 1; evaluation <= 2; ++evaluation) {
                        SCOPED_TRACE("evaluation " + std::to_string(evaluation));
                        const float scale = std::ldexp(1.F, -evaluation);
                        for (std::size_t i = 0; i < extent(mcgrd); ++i) {
                            const float change = 1.F + (variation[i] * scale * noise(rng));
                            for (std::size_t b = 0; b < nbins; ++b) {
                                const std::size_t at = (i * nbins) + b;
                                const float value = i == 0 && empty ? 0.F : base[at] * change;
                                g.ac2.data()[at] = value;
                                on_cuda.ac2[at] = value;
                            }
                        }
                        // SWCOMP's state between iterations, which start()
                        // takes again with this iteration's spectra.
                        cpu.start(
                            *m, on_cpu.computation(g.ac2.data(), g.kgrpnt.data(), g.spcsig.data()));
                        cuda.start(*m, on_cuda.computation(on_cuda.ac2.data(), g.kgrpnt.data(),
                                                           g.spcsig.data()));
                        fortran::Io io;
                        const float on_cpu_accur = cpu.stopping_criterion(*m, io, criterion);
                        const float on_cuda_accur = cuda.stopping_criterion(*m, io, criterion);
                        cuda.fetch();

                        EXPECT_EQ(std::bit_cast<std::uint32_t>(on_cuda_accur),
                                  std::bit_cast<std::uint32_t>(on_cpu_accur))
                            << "ACCUR: cuda " << on_cuda_accur << ", cpu " << on_cpu_accur;
                        const std::array<const char*, 8> names = {"HSACC0", "HSACC1", "HSACC2",
                                                                  "SACC0",  "SACC1",  "SACC2",
                                                                  "HSDIFC", "TMDIFC"};
                        for (std::size_t k = 0; k < names.size(); ++k) {
                            EXPECT_EQ(difference(names.at(k), on_cuda.convergence[k],
                                                 on_cpu.convergence[k]),
                                      "");
                        }
                        EXPECT_EQ(difference("COMPDA", on_cuda.compda, on_cpu.compda), "");
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda
