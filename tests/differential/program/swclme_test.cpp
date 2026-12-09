// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCLME against the reference: every array it frees, and the arrays beside
// them that it keeps, allocated, unallocated or drawn, with zero-size arrays
// among them; the five lists empty, full or drawn, under flags set, clear or
// drawn; and the state the reference's SWINIT and SWREAD leave after reading
// each corpus case, in a child process. The port cleans its copy of the
// state stored in the reference, and the two must agree after the call.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "corpus.hpp"
#include "fortran/array.hpp"
#include "fortran/io_probe.hpp"
#include "lists.hpp"
#include "model/modules.hpp"
#include "program/swclme.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void swclme_();
void swinitmpi_();
void swinit_(int* inerr);
void swread_(char* comput, std::size_t comput_len);
// tests/differential/command/swread_scrub.f90.
void swread_scrub();
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;
using differential::program::join;
using differential::program::kReport;
using differential::program::kUnread;
using differential::program::Rng;

bool coin(Rng& rng) {
    return std::bernoulli_distribution(0.5)(rng);
}

int integer(Rng& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

// Allocates a with drawn bounds, extents 0 to 3, and drawn elements, or
// leaves it unallocated.
template <typename T, std::size_t Rank>
void draw(fortran::Array<T, Rank>& a, Rng& rng, bool allocate) {
    a.deallocate();
    if (!allocate) {
        return;
    }
    std::array<fortran::Bounds, Rank> bounds;
    for (fortran::Bounds& b : bounds) {
        const int lower = integer(rng, -2, 2);
        b = fortran::Bounds(lower, lower + integer(rng, 0, 3) - 1);
    }
    a.allocate(bounds);
    for (fortran::Index i = 0; i < a.size(); ++i) {
        if constexpr (std::is_same_v<T, int>) {
            a.data()[i] = integer(rng, -1000, 1000);
        } else {
            a.data()[i] = std::uniform_real_distribution<float>(-100.F, 100.F)(rng);
        }
    }
}

// Calls f on each array SWCLME frees, in its order, and then on arrays of the
// same modules that it keeps.
template <typename F>
void each_array(model::Modules& m, F&& f) {
    f(m.m_wcap.sigpow);
    f(m.m_snl4.af11);
    f(m.m_snl4.cnl4_1);
    f(m.m_snl4.cnl4_2);
    f(m.m_snl4.lambda);
    f(m.m_genarr.kgrpnt);
    f(m.m_genarr.kgrbnd);
    f(m.m_genarr.xytst);
    f(m.m_genarr.ac2);
    f(m.m_genarr.xcgrid);
    f(m.m_genarr.ycgrid);
    f(m.m_genarr.spcsig);
    f(m.m_genarr.spcdir);
    f(m.m_genarr.depth);
    f(m.m_genarr.fric);
    f(m.m_genarr.uxb);
    f(m.m_genarr.uyb);
    f(m.m_genarr.wxi);
    f(m.m_genarr.wyi);
    f(m.m_genarr.wlevl);
    f(m.m_genarr.astdf);
    f(m.m_parall.iblkad);
    f(m.m_parall.xgrdgl);
    f(m.m_parall.ygrdgl);
    f(m.m_parall.kgrpgl);
    f(m.m_parall.kgrbgl);
    f(m.m_diffr.difparam);
    f(m.m_diffr.difpardx);
    f(m.m_diffr.difpardy);
    f(m.m_genarr.mudlf);
    f(m.m_genarr.aicef);
    f(m.m_genarr.hicef);
    f(m.m_genarr.nplaf);
    f(m.m_genarr.layh);
    f(m.m_genarr.vegdil);
    f(m.m_genarr.vegnsl);
    f(m.m_genarr.vegdrl);
    f(m.m_genarr.turbf);
    f(m.m_genarr.hssf);
    f(m.m_genarr.tssf);
    f(m.m_genarr.dssf);
    f(m.m_snl3.bphtmp);
    f(m.m_snl3.qtri1);
    f(m.m_snl3.qtri2);
    f(m.swangriddata.xcugrd);
    f(m.swangriddata.ycugrd);
    f(m.swangriddata.xcugrdgl);
    f(m.swangriddata.ycugrdgl);
    f(m.swangriddata.ivertg);
    f(m.swangriddata.vmark);
    f(m.swancompdata.vlist);
    f(m.swancompdata.blist);
    f(m.swancompdata.bvertg);
    f(m.swancompdata.bmark);
    f(m.swancompdata.flist);
    f(m.swancompdata.fptr);
    f(m.swancompdata.nfront);
    f(m.swanbraggscat.fb);
    f(m.swanbraggscat.fbdxy);
    f(m.swanqcm.kx);
    f(m.swanqcm.ky);
    f(m.swanqcm.xpsc);
    f(m.swanqcm.xpd);
    f(m.swanqcm.ypd);
    f(m.swanqcm.kxd);
    f(m.swanqcm.kyd);
    f(m.swanqcm.disbk0);
    f(m.swanqcm.disbk1);
    f(m.swaniem.iwt);
    f(m.swaniem.itt);
    f(m.swaniem.iss);
    f(m.swaniem.freq);
    f(m.swaniem.e0);
    f(m.swaniem.ebig);
    // Kept.
    f(m.m_parall.iweig);
    f(m.swanbraggscat.botspc);
    f(m.swanbraggscat.dpmean);
    f(m.swangriddata.kvertc);
    f(m.swangriddata.kvertf);
}

// The five list flags, in SWCLME's order.
std::array<bool*, 5> flags(model::Modules& m) {
    return {&m.outp_data.lops, &m.outp_data.lorq, &m.m_bndspec.lbfils, &m.m_bndspec.lbs,
            &m.m_bndspec.lbgp};
}

// Cleans before in the reference and in the port and expects the same state
// after.
void expect_same(const model::Modules& before) {
    differential::store(before);
    swclme_();
    auto reference = std::make_unique<model::Modules>();
    differential::load(*reference);
    differential::program::load_q(*reference);

    auto port = std::make_unique<model::Modules>(before);
    swclme(*port);
    EXPECT_EQ(join(differential::differences(*port, *reference)), "");
}

TEST(SwclmeDifferential, FreesEveryArrayAndList) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    auto m = std::make_unique<model::Modules>();
    each_array(*m, [&](auto& a) { draw(a, rng, true); });
    differential::program::fill_lists(*m, rng, 3, 'R', false, true);
    differential::program::set_flags(*m, true);
    expect_same(*m);
}

TEST(SwclmeDifferential, LeavesWhatIsNotThere) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    auto m = std::make_unique<model::Modules>();
    each_array(*m, [&](auto& a) { draw(a, rng, false); });
    differential::program::fill_lists(*m, rng, 1, ' ', false, false);
    differential::program::set_flags(*m, false);
    expect_same(*m);
}

TEST(SwclmeDifferential, KeepsTheListsOfClearFlags) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    auto m = std::make_unique<model::Modules>();
    each_array(*m, [&](auto& a) { draw(a, rng, true); });
    differential::program::fill_lists(*m, rng, 3, 'R', false, true);
    differential::program::set_flags(*m, false);
    expect_same(*m);
}

TEST(SwclmeDifferential, CleansDrawnState) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 40; ++trial) {
        auto m = std::make_unique<model::Modules>();
        each_array(*m, [&](auto& a) { draw(a, rng, coin(rng)); });
        const char pstype = differential::program::kPstypes[static_cast<std::size_t>(trial) %
                                                            differential::program::kPstypes.size()];
        differential::program::fill_lists(*m, rng, integer(rng, 1, 3), pstype, true, false);
        for (bool* flag : flags(*m)) {
            *flag = coin(rng);
        }
        SCOPED_TRACE(trial);
        expect_same(*m);
    }
}

// The reference reads a corpus case with SWINIT and SWREAD, as SWMAIN does
// up to the COMPUTE command, in a child process. There the reference and the
// port clean that state. A case they don't read up to COMPUTE without an
// error is skipped.
class SwclmeCorpus : public ::testing::TestWithParam<std::string> {};

TEST_P(SwclmeCorpus, CleansAfterReadingTheCase) {
    const fs::path dir =
        fs::current_path() / "swclme_test" / differential::program::test_name(GetParam());
    differential::program::stage_case(GetParam(), dir);
    const differential::io::Exit exit = differential::io::run_child([&] {
        fs::current_path(dir);
        differential::store(*std::make_unique<model::Modules>());
        swinitmpi_();
        int inerr = 0;
        swinit_(&inerr);
        std::array<char, 4> comput = {' ', ' ', ' ', ' '};
        swread_(comput.data(), comput.size());
        if (inerr != 0 || std::string(comput.data(), comput.size()) != "COMP") {
            std::cout << kReport << kUnread;
            return;
        }
        // The list nodes' components that SWREAD leaves undefined, such as
        // an obstacle's TRCF1D, as the port takes them, before they load.
        swread_scrub();
        auto before = std::make_unique<model::Modules>();
        differential::load(*before);
        swclme_();
        auto reference = std::make_unique<model::Modules>();
        differential::load(*reference);

        swclme(*before);
        std::cout << kReport << join(differential::differences(*before, *reference));
    });
    EXPECT_EQ(exit.status, 0) << exit.err;
    // SWREAD reports on the screen too.
    const std::size_t report = exit.out.find(kReport);
    ASSERT_NE(report, std::string::npos) << exit.out;
    if (exit.out.substr(report + kReport.size()) == kUnread) {
        fs::remove_all(dir);
        GTEST_SKIP() << "the reference does not read the case up to COMPUTE without an error";
    }
    EXPECT_EQ(exit.out.substr(report + kReport.size()), "");
    if (!HasFailure()) {
        fs::remove_all(dir);
    }
}

INSTANTIATE_TEST_SUITE_P(Corpus, SwclmeCorpus,
                         ::testing::ValuesIn(differential::program::corpus_cases()),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             return differential::program::test_name(param.param);
                         });

}  // namespace
}  // namespace barracuda::swan
