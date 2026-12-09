// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOURCE against the reference: the source terms of one grid point in one
// sweep, through each process SOURCE dispatches to, compared bit for bit in
// every argument SOURCE may change, in the module state, and in what SOURCE
// and its callees write to the PRINT unit, which with tracing also shows the
// order of the calls. The samples draw:
// - the processes: bottom friction (IBOT 1 to 5), mud, vegetation (IVEG 1
//   and 2), turbulence (ITURBV 1 and 2), sea ice (IICE 3 to 6, and 1 and 2,
//   which only scale the wind), surf breaking (ISURF 1 to 8), wind input
//   (IWIND 1 to 5 and 8, with and without the linear growth PWIND(31)),
//   whitecapping (IWCAP 1 to 5, 7 and 8, with each swell dissipation of
//   IWCAP 8 and none, which is an error), triads (ITRIAD 1, 11, 2, 3 and 5,
//   collinear or not), quadruplets (IQUAD 1 to 4 and 8, with the Ursell
//   number below, at or above PTRIAD(3)) and Bragg scattering (IBRAG 1 to
//   4), each also off. IWCAP 6 is left out: SWAN leaves its WCAP undefined;
// - the study's configuration (GEN3 WESTH, IQUAD 2, collinear ITRIAD 5,
//   ISURF 1 and IBOT 1) in a tenth of the samples;
// - the iteration, the time step, the sweep and the point, so that the
//   terms SOURCE works out for the full circle (SWIND0_NRL, SWIND_DBYB,
//   SWSNL3, SWSNL4, SWSNL8 and SWBRAGG3) are computed where SOURCE computes
//   them and come from memory elsewhere;
// - JONSWAP-like seas at depths of 0.5 to 200 m, winds of 0 to 30 m/s, ice,
//   currents (which hold the triads back in the first iteration), the
//   sweeps SWPSEL makes, reflecting obstacles, regular and unstructured
//   grids (OPTG 5 keeps the matrices), ITEST 0 and 1, tracing and the test
//   point output.
// The coefficients DISSC0 to REDC1 hold what an earlier call left: values
// in the slots of source_slots, which the port sets to zero, as SWAN does,
// and zero in the others, which the port leaves alone. SWAN must leave
// those zero too, so that source_slots names every slot a process adds to.
// The XNL quadruplets (IQUAD 51 to 53) run at points where SOURCE does not
// call SWINTFXNL, with the test output of ITEST 30 and 100. There SOURCE
// prints IQERR, which SWAN leaves unset unless SWINTFXNL sets it, so it is
// zero, as -finit-local-zero makes it in the reference. They also run where
// SOURCE calls SWINTFXNL, after XNL_INIT has made the interaction grid of
// the points, all at one depth, so that XNL_MAIN reads no grid file.
// Two values are unset in SWAN, and zero both in the reference, which is
// built with -finit-local-zero, and in the port. SWIND4 reads XIS, which
// SWCOMP sets only through FAC4WW, for quadruplets: without them it is
// zero, and SWIND4's high-frequency tail NaN, which MIN(TAUW, 0.999*TAUTOT)
// then drops. With IWIND 8, CALC_LFACTOR may return before it sets
// SWIND_DBYB's ZE, which then stores zero in ZELEN(KCGRD(1)).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/physics_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "solver/init_constants.hpp"
#include "solver/source.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" {
void source_(const int* iter, const int* ix, const int* iy, const int* swpdir, const float* kwave,
             const float* spcsig, const float* ecos, const float* esin, const float* ac2,
             const float* dep2, float* imatda, float* imatra, const float* abrbot,
             const float* kmespc, const float* smespc, const float* ubot, float* ufric,
             const float* ux2, const float* uy2, const int* idcmin, const int* idcmax,
             const int* iddlow, const int* iddtop, const int* idwmin, const int* idwmax,
             const int* isstop, float* plwnds, float* plwndd, float* plwcap, float* plbtfr,
             float* plswel, float* plwbrk, float* plnl4s, float* plnl4d, float* plvegt,
             float* plturb, float* plmud, float* plice, float* plbrag, float* pltri,
             const float* hs, const float* etot, const float* qbloc, const float* thetaw,
             const float* hm, float* fpm, const float* wind10, float* etotw, int* groww,
             float* alimw, const float* smebrk, const float* kteta, float* snlc1, float* dal1,
             float* dal2, float* dal3, float* ue, float* sa1, float* sa2, float* da1c, float* da1p,
             float* da1m, float* da2c, float* da2p, float* da2m, float* sfnl, float* dsnl,
             float* memnl4, int* wwint, float* wwawg, float* wwswg, const float* cgo, float* ustar,
             float* zelen, const float* spcdir, const int* anywnd, const float* dmw, float* fbd,
             float* membrg, const float* cas, const float* qtl1, const float* qtl2, float* memsina,
             float* memsinb, float* dissc0, float* dissc1, float* genc0, float* genc1, float* redc0,
             float* redc1, float* xis, float* frcoef, const int* it, const float* npla2,
             const float* turbv2, const float* mudl2, const float* aice2, const float* hice2,
             const float* ursell, const int* anybin, const float* reflso, float* tauwv,
             const float* biphas, const float* urmstop);
void fac4ww_(float* xis, float* snlc1, float* dal1, float* dal2, float* dal3, const float* spcsig,
             int* wwint, float* wwawg, float* wwswg);
void fac3ww_(const float* dep, const float* spcsig);
}

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

constexpr int kMdc = 24;
constexpr int kMsc = 30;
constexpr int kMcgrd = 4;
constexpr int kNptst = 3;
constexpr int kMxc = 3;
constexpr int kMyc = 3;
constexpr int kUnit = 87;
constexpr int kSamples = 600;
constexpr int kXnlSamples = 30;
constexpr std::size_t kDirections = kMdc;
constexpr std::size_t kBins = std::size_t{kMdc} * std::size_t{kMsc};
constexpr std::size_t kPoints = kMcgrd;
constexpr std::size_t kMicmax = model::Swcomm3::micmax;

int pick(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

template <std::size_t N>
int pick(std::mt19937& rng, const std::array<int, N>& values) {
    return values.at(static_cast<std::size_t>(pick(rng, 0, static_cast<int>(N) - 1)));
}

bool chance(std::mt19937& rng, float probability) {
    return uniform(rng, 0.F, 1.F) < probability;
}

// SWINIT's constants and SSFILL's spectral grid with SIGPOW; MCGRD grid
// points, point 1 being SWAN's dummy point; the five points of the stencil;
// NPTST test points; an MXC by MYC grid; and the PRINT, test and screen
// output on one unit. ITRACE has STRACE trace every call, whatever either
// side's routines counted in earlier tests, and MAXERR keeps MSGERR from
// opening the error file.
test::SpectralGrid setup(model::Modules& m) {
    const test::SpectralGrid grid = test::spectral_grid(m, kMdc, kMsc, 0.05F, 0.6F);
    auto& c3 = m.swcomm3;
    c3.mcgrd = kMcgrd;
    c3.icmax = 5;
    c3.mxc = kMxc;
    c3.myc = kMyc;
    c3.depmin = 0.05F;
    m.swcomm4.nptst = kNptst;
    auto& o4 = m.ocpcomm4;
    o4.printf = kUnit;
    o4.prtest = kUnit;
    o4.screen = kUnit;
    o4.itrace = 1000000;
    o4.maxerr = 4;
    auto& sigpow = m.m_wcap.sigpow;
    sigpow.allocate({kMsc, 6});
    m.m_genarr.spcsig.allocate({kMsc});
    for (int is = 1; is <= kMsc; ++is) {
        const float sigma = grid.sigma(is);
        m.m_genarr.spcsig(is) = sigma;
        sigpow(is, 1) = sigma;
        sigpow(is, 2) = sigma * sigma;
        for (int j = 3; j <= 6; ++j) {
            sigpow(is, j) = sigma * sigpow(is, j - 1);
        }
    }
    return grid;
}

// The processes of a sample: every tenth has the study's configuration, and
// the others draw each process, so that several often run together.
void draw_processes(model::Modules& m, int sample, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    if (sample % 10 == 0) {
        c3.ibot = 1;
        c3.isurf = 1;
        c3.iwind = 5;
        c3.iwcap = 7;
        c3.itriad = 5;
        m.m_snl3.tcoll = true;
        c3.iquad = 2;
    } else {
        c3.ibot = pick(rng, 0, 5);
        c3.imud = pick(rng, 0, 1);
        c3.iveg = pick(rng, 0, 2);
        c3.iturbv = pick(rng, 0, 2);
        c3.iice = pick(rng, 0, 6);
        c3.isurf = pick(rng, 0, 8);
        c3.iwind = pick(rng, std::array{0, 1, 2, 3, 4, 5, 8});
        c3.iwcap = pick(rng, std::array{0, 1, 2, 3, 4, 5, 7, 8});
        c3.itriad = pick(rng, std::array{0, 1, 11, 2, 3, 5});
        m.m_snl3.tcoll = c3.itriad != 5 || chance(rng, 0.5F);
        c3.iquad = pick(rng, std::array{0, 1, 2, 3, 4, 8});
        c3.ibrag = pick(rng, 0, 4);
        if (c3.iwind >= 3 && chance(rng, 0.5F)) {
            c3.pwind(31) = 0.0015F * log_uniform(rng, 0.5F, 2.F);
        }
        const int swell = pick(rng, 0, 3);
        c3.zieger = swell == 1;
        c3.rogers = swell == 2;
        c3.ardhuin = swell == 3;
    }
    c3.igen = c3.iwind == 1 || c3.iwind == 2 ? c3.iwind : 3;
}

// The iteration, time step, sweep and grid point of a sample.
struct Point {
    int iter = 1;
    int it = 1;
    int swpdir = 1;
    int ix = 1;
    int iy = 1;

    // Whether SOURCE works out the terms for the full circle here.
    [[nodiscard]] bool full_circle() const {
        return swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
               (swpdir == 4 && ix == kMxc && iy == 1);
    }
};

// A point of a sweep, in about three samples of five one where SOURCE works
// out the full circle.
Point draw_point(std::mt19937& rng) {
    Point p;
    p.iter = pick(rng, 1, 3);
    p.it = pick(rng, 1, 2);
    p.swpdir = pick(rng, 1, 4);
    p.ix = pick(rng, 1, kMxc);
    p.iy = pick(rng, 1, kMyc);
    if (chance(rng, 0.3F)) {
        if (p.swpdir == 2) {
            p.ix = 1;
        } else if (p.swpdir == 3) {
            p.iy = 1;
        } else if (p.swpdir == 4) {
            p.ix = kMxc;
            p.iy = 1;
        }
    }
    return p;
}

// A point at which SOURCE leaves SWINTFXNL out: away from the first column
// in the second sweep, away from the first row or on a one-dimensional grid
// in the third, and away from the corner or on a one-dimensional grid in
// the fourth.
Point xnl_point(model::Modules& m, std::mt19937& rng) {
    Point p;
    p.iter = pick(rng, 1, 3);
    p.it = pick(rng, 1, 2);
    p.swpdir = pick(rng, 2, 4);
    p.ix = pick(rng, 1, kMxc);
    p.iy = pick(rng, 1, kMyc);
    const bool oned = chance(rng, 0.5F);
    if (p.swpdir == 2) {
        p.ix = pick(rng, 2, kMxc);
    } else if (oned) {
        m.swcomm3.oned = true;
        p.ix = p.swpdir == 4 ? kMxc : p.ix;
        p.iy = 1;
    } else if (p.swpdir == 3) {
        p.iy = pick(rng, 2, kMyc);
    } else {
        p.ix = pick(rng, 1, kMxc - 1);
    }
    return p;
}

// SOURCE's arguments that it only reads, but for the point.
struct Inputs {
    std::vector<float> kwave;
    std::vector<float> ac2;
    std::vector<float> dep2;
    float abrbot = 0.F;
    float kmespc = 0.F;
    float smespc = 0.F;
    std::vector<float> ubot;
    std::vector<float> ux2;
    std::vector<float> uy2;
    test::Directions dirs;
    int idwmin = 1;
    int idwmax = 1;
    int isstop = 1;
    float hs = 0.F;
    float etot = 0.F;
    float qbloc = 0.F;
    float thetaw = 0.F;
    float hm = 0.F;
    float wind10 = 0.F;
    float smebrk = 0.F;
    float kteta = 1.F;
    std::vector<float> cgo;
    test::Logicals anywnd{kDirections};
    std::vector<float> dmw;
    std::vector<float> cas;
    std::vector<float> qtl1;
    std::vector<float> qtl2;
    std::vector<float> npla2;
    std::vector<float> turbv2;
    std::vector<float> mudl2;
    std::vector<float> aice2;
    std::vector<float> hice2;
    std::vector<float> ursell;
    test::Logicals anybin{kBins};
    std::vector<float> reflso;
    std::vector<float> biphas;
    std::vector<float> urmstop;
    // The peak frequency of the sea at the point.
    float fp = 0.F;
};

// SOURCE's float array arguments that it or its callees may change, in
// SOURCE's order.
constexpr auto kArrays = std::to_array<std::string_view>(
    {"IMATDA",  "IMATRA", "PLWNDS", "PLWNDD", "PLWCAP", "PLBTFR", "PLSWEL", "PLWBRK", "PLNL4S",
     "PLNL4D",  "PLVEGT", "PLTURB", "PLMUD",  "PLICE",  "PLBRAG", "PLTRI",  "ALIMW",  "UE",
     "SA1",     "SA2",    "DA1C",   "DA1P",   "DA1M",   "DA2C",   "DA2P",   "DA2M",   "SFNL",
     "DSNL",    "MEMNL4", "WWAWG",  "WWSWG",  "USTAR",  "ZELEN",  "FBD",    "MEMBRG", "MEMSINA",
     "MEMSINB", "DISSC0", "DISSC1", "GENC0",  "GENC1",  "REDC0",  "REDC1",  "FRCOEF", "TAUWV"});

// The work arrays of the quadruplets, over (MSC4MI:MSC4MA,MDC4MI:MDC4MA).
constexpr auto kWork = std::to_array<std::string_view>(
    {"UE", "SA1", "SA2", "DA1C", "DA1P", "DA1M", "DA2C", "DA2P", "DA2M", "SFNL", "DSNL"});

// What SOURCE may change on one side: the arrays above, WWINT, whose
// direction range RANGE4 sets, and the scalars that SWIND0, SWIND4, WNDPAR
// and FAC4WW set.
struct Outputs {
    std::array<std::vector<float>, kArrays.size()> arrays;
    std::vector<int> wwint = std::vector<int>(24);
    float ufric = 0.F;
    float fpm = 0.F;
    float etotw = -1.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    float xis = 0.F;

    std::vector<float>& operator[](std::string_view name) {
        const auto found = std::find(kArrays.begin(), kArrays.end(), name);
        return arrays.at(static_cast<std::size_t>(std::distance(kArrays.begin(), found)));
    }
    float* data(std::string_view name) { return (*this)[name].data(); }
    [[nodiscard]] std::vector<float> scalars() const {
        return {ufric, fpm, etotw, snlc1, dal1, dal2, dal3, xis};
    }
};

// One sample: the point, SOURCE's inputs, what it may change as the port
// sees it before the call, and GROWW of both sides.
struct Case {
    Point point;
    Inputs in;
    Outputs out;
    physics_test::Logicals groww{kBins};
};

// SOURCE's coefficients: each array's name, its number of slots and its mask
// in SourceSlots.
struct Coefficients {
    std::string_view name;
    int slots;
    unsigned SourceSlots::* mask;
};
constexpr auto kCoefficients = std::to_array<Coefficients>({
    {"DISSC0", model::Swcomm3::mdisp, &SourceSlots::dissc0},
    {"DISSC1", model::Swcomm3::mdisp, &SourceSlots::dissc1},
    {"GENC0", model::Swcomm3::mgenr, &SourceSlots::genc0},
    {"GENC1", model::Swcomm3::mgenr, &SourceSlots::genc1},
    {"REDC0", model::Swcomm3::mreds, &SourceSlots::redc0},
    {"REDC1", model::Swcomm3::mreds, &SourceSlots::redc1},
});

bool in_slots(const SourceSlots& slots, const Coefficients& a, int k) {
    return ((slots.*a.mask >> (k - 1)) & 1U) != 0U;
}

// Slot k of a coefficients' array.
std::span<float> slot_of(std::vector<float>& a, int k) {
    return std::span(a).subspan(kBins * static_cast<std::size_t>(k - 1), kBins);
}

// The depths, the point's at KCGRD(1); the wave numbers, group velocities
// and mud damping rates at the stencil; a JONSWAP-like sea at each grid
// point, in some samples without energy in the lowest frequencies at the
// point; and the integral parameters SWOMPU passes on from the point's sea.
void draw_sea(model::Modules& m, fortran::Io& io, const test::SpectralGrid& grid, std::mt19937& rng,
              Inputs& in) {
    const auto& c3 = m.swcomm3;
    const int kc = c3.kcgrd(1);
    const float depth = log_uniform(rng, 0.5F, 200.F);
    in.dep2.resize(kPoints);
    for (int ip = 1; ip <= kMcgrd; ++ip) {
        in.dep2[static_cast<std::size_t>(ip - 1)] =
            ip == kc ? depth : depth * uniform(rng, 0.5F, 1.5F);
    }
    std::vector<float> stencil(kMicmax);
    for (std::size_t ic = 0; ic < kMicmax; ++ic) {
        stencil[ic] = depth * (1.F + 0.5F * static_cast<float>(ic));
    }
    test::Dispersion waves = test::dispersion(m, io, grid, stencil);
    in.kwave = std::move(waves.kwave);
    in.cgo = std::move(waves.cgo);
    in.dmw.resize(in.kwave.size());
    for (float& rate : in.dmw) {
        rate = math::pow(10.F, -6.F + 4.F * uniform(rng, 0.F, 1.F));
    }

    in.ac2.clear();
    for (int ip = 1; ip <= kMcgrd; ++ip) {
        const float height = uniform(rng, 0.F, 1.F);
        const float hs = std::min(0.05F + 6.F * height * height,
                                  0.6F * in.dep2[static_cast<std::size_t>(ip - 1)]);
        const float fp = 0.06F + 0.24F * uniform(rng, 0.F, 1.F);
        const float dir = c3.pi2 * uniform(rng, 0.F, 1.F);
        const std::vector<float> sea =
            test::jonswap(m, grid, hs, fp, dir, 1.F + 9.F * uniform(rng, 0.F, 1.F), rng);
        in.ac2.insert(in.ac2.end(), sea.begin(), sea.end());
        if (ip == kc) {
            in.fp = fp;
        }
    }
    const std::size_t here = kBins * static_cast<std::size_t>(kc - 1);
    if (chance(rng, 0.2F)) {
        const auto empty = static_cast<std::size_t>(pick(rng, 1, 2));
        std::fill_n(in.ac2.begin() + static_cast<std::ptrdiff_t>(here), kDirections * empty, 0.F);
    }
    auto& ac2 = m.m_genarr.ac2;
    ac2.allocate({kMdc, kMsc, kMcgrd});
    std::copy(in.ac2.begin(), in.ac2.end(), ac2.data());

    double etot = 0.;
    double first = 0.;
    double wavenumber = 0.;
    for (int is = 1; is <= kMsc; ++is) {
        const auto sigma = static_cast<double>(grid.sigma(is));
        const auto k = static_cast<double>(in.kwave[static_cast<std::size_t>(is - 1)]);
        for (int id = 1; id <= kMdc; ++id) {
            const std::size_t i = here + static_cast<std::size_t>(id - 1) +
                                  kDirections * static_cast<std::size_t>(is - 1);
            const double e = static_cast<double>(in.ac2[i]) * sigma * sigma *
                             static_cast<double>(c3.frintf) * static_cast<double>(c3.ddir);
            etot += e;
            first += e * sigma;
            wavenumber += e * k;
        }
    }
    in.etot = static_cast<float>(etot);
    in.hs = 4.F * math::sqrt(in.etot);
    in.smebrk = static_cast<float>(first / etot);
    in.smespc = in.smebrk;
    in.kmespc = static_cast<float>(wavenumber / etot);
}

// IDWMIN and IDWMAX as WINDP1 sets them, after it moves the wind direction
// THETAW into the interval about the mean direction: the directions within
// 90 degrees of the wind, IDWMAX past MDC when they wrap around.
std::array<int, 2> wind_range(const model::Modules& m, const test::SpectralGrid& grid,
                              float& thetaw) {
    const auto& c3 = m.swcomm3;
    const float pi = c3.pi;
    const float first = grid.dir(1, 1);
    const float last = grid.dir(kMdc, 1);
    const float sdmean = 0.5F * (first + last);
    if (thetaw < sdmean - pi) {
        thetaw = thetaw + 2.F * pi;
    }
    if (thetaw > sdmean + pi) {
        thetaw = thetaw - 2.F * pi;
    }
    int idwmin = 0;
    if (thetaw - 0.5F * pi <= first) {
        idwmin = thetaw + 1.5F * pi >= last
                     ? 1
                     : fortran::nint((thetaw + 1.5F * pi - first) / c3.ddir) + 1;
    } else {
        idwmin = fortran::nint((thetaw - 0.5F * pi - first) / c3.ddir) + 1;
    }
    int idwmax = 0;
    if (thetaw + 0.5F * pi >= last) {
        idwmax = thetaw - 1.5F * pi <= first
                     ? kMdc
                     : fortran::nint((thetaw - 1.5F * pi - first) / c3.ddir) + 1;
    } else {
        idwmax = fortran::nint((thetaw + 0.5F * pi - first) / c3.ddir) + 1;
    }
    if (idwmin > idwmax) {
        idwmax = kMdc + idwmax;
    }
    return {idwmin, idwmax};
}

// The wind: calm, or 1 to 30 m/s from any direction, with its sector, its
// friction velocity and FPM as WINDP1 and WINDP3 leave them; the
// coefficients of each wind formulation about SWAN's defaults; the friction
// velocity, roughness length and wave stress of an earlier iteration for
// SWIND4; and the linear growth and wind input of an earlier sweep for
// IWIND 8, the linear growth zero without PWIND(31), as SWCOMP sets it.
void draw_wind(model::Modules& m, const test::SpectralGrid& grid, std::mt19937& rng, Case& c) {
    auto& c3 = m.swcomm3;
    Inputs& in = c.in;
    Outputs& out = c.out;
    in.wind10 = chance(rng, 0.05F) ? 0.F : uniform(rng, 1.F, 30.F);
    in.thetaw = c3.pi * uniform(rng, -1.F, 1.F);
    const std::array<int, 2> range = wind_range(m, grid, in.thetaw);
    in.idwmin = range[0];
    in.idwmax = range[1];
    for (int iddum = in.idwmin; iddum <= in.idwmax; ++iddum) {
        in.anywnd.set(static_cast<std::size_t>((iddum - 1) % kMdc), true);
    }
    out.ufric = test::friction_velocity(in.wind10);
    out.fpm = out.ufric > 0.F ? c3.grav / (28.F * out.ufric) : 0.F;

    c3.pwind(1) = 188.F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(2) = 0.59F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(3) = 0.12F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(4) = 250.F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(5) = 0.0023F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(6) = -0.2233F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(10) = 0.0036F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(11) = 0.0012F * log_uniform(rng, 0.5F, 2.F);
    c3.pwind(14) = 0.01F;
    c3.pwind(15) = 0.41F;
    c3.pwind(16) = 1.28F;
    c3.pwind(17) = c3.rho;
    c3.pwind(9) = c3.pwind(16) / c3.rho;
    c3.pwtail(6) = uniform(rng, 0.05F, 0.5F);
    c3.icewind = uniform(rng, 0.F, 1.F);
    c3.wndscl = 32.F;
    c3.vector_tau = chance(rng, 0.5F);
    c3.true_u10 = chance(rng, 0.5F);
    c3.rdcoef = c3.zieger ? 0.04F + 0.36F * uniform(rng, 0.F, 1.F) : 0.F;
    for (int i = 1; i <= 100; ++i) {
        c3.rdfsin(i) = uniform(rng, 0.F, 1.F);
    }

    const auto kc = static_cast<std::size_t>(c3.kcgrd(1) - 1);
    out["USTAR"] = test::uniform(rng, kPoints, 0.F, 1.F);
    out["ZELEN"] = test::uniform(rng, kPoints, 0.F, 1.E-2F);
    out["TAUWV"] = test::uniform(rng, kPoints, 0.F, 1.F);
    const float before = test::friction_velocity(uniform(rng, 2.F, 30.F));
    out["USTAR"][kc] = before;
    out["ZELEN"][kc] = (((c3.pwind(14) * before) * before) / c3.grav) /
                       math::sqrt(1.F - 0.95F * uniform(rng, 0.F, 1.F));
    out["MEMSINA"] = test::uniform(rng, kBins * kPoints, 0.F, 1.E-5F);
    if (c3.pwind(31) <= 0.F) {
        std::fill(out["MEMSINA"].begin(), out["MEMSINA"].end(), 0.F);
    }
    out["MEMSINB"] = test::uniform(rng, kBins * kPoints, -1.E-3F, 1.E-3F);
}

// Bottom friction: the coefficients about SWAN's defaults, from FRCOEF in
// some samples, the near-bottom excursion and orbital velocity, which for
// Smith's ripples (IBOT 5) give a bed from flat to sheet flow; and the
// currents.
void draw_bottom(model::Modules& m, std::mt19937& rng, Inputs& in, Outputs& out) {
    auto& c3 = m.swcomm3;
    for (int i = 1; i <= model::Swcomm3::mbot; ++i) {
        c3.pbot(i) = uniform(rng, 0.F, 1.F);
    }
    c3.pbot(1) = chance(rng, 0.5F) ? -uniform(rng, 0.F, 0.1F) : log_uniform(rng, 1.E-3F, 0.1F);
    c3.pbot(2) = log_uniform(rng, 1.E-3F, 0.1F);
    c3.pbot(3) = uniform(rng, 0.01F, 0.1F);
    c3.pbot(4) = uniform(rng, -1.F, 0.5F);
    c3.pbot(5) = log_uniform(rng, 1.E-3F, 1.F);
    in.abrbot = log_uniform(rng, 1.E-3F, 10.F);
    float ubot = log_uniform(rng, 1.E-3F, 3.F);
    if (c3.ibot == 4) {
        c3.pbot(6) = uniform(rng, 0.01F, 0.1F);
        c3.pbot(7) = uniform(rng, 0.01F, 0.1F);
        c3.pbot(8) = uniform(rng, 0.F, 40.F);
        c3.pbot(9) = c3.pbot(8) + uniform(rng, 0.F, 40.F);
    } else if (c3.ibot == 5) {
        c3.pbot(6) = uniform(rng, 1.5F, 3.F);
        c3.pbot(7) = log_uniform(rng, 5.E-5F, 3.E-3F);
        const float scale = ((c3.pbot(6) - 1.F) * c3.grav) * c3.pbot(7);
        ubot = math::sqrt(log_uniform(rng, 0.1F, 1.E4F) * scale);
        in.abrbot = ubot * log_uniform(rng, 0.5F, 20.F);
    }
    in.ubot.resize(kPoints);
    out["FRCOEF"].resize(kPoints);
    for (std::size_t i = 0; i < kPoints; ++i) {
        in.ubot[i] = log_uniform(rng, 1.E-3F, 3.F);
        out["FRCOEF"][i] = log_uniform(rng, 1.E-3F, 0.5F);
    }
    in.ubot[static_cast<std::size_t>(c3.kcgrd(1) - 1)] = ubot;
    m.swcomm2.varfr = chance(rng, 0.3F);
    const float current = c3.icur == 1 ? 2.F : 0.F;
    in.ux2 = test::uniform(rng, kPoints, -current, current);
    in.uy2 = test::uniform(rng, kPoints, -current, current);
}

// Mud, vegetation, turbulence and ice: the rates of mud damping come with
// the sea; vegetation of one to three layers whose top is below or above
// the water level, with plants per m2 from NPLA2 in some samples; eddy
// viscosities of 1E-5 to 0.1 m2/s with the TURBULENCE command's
// coefficient or another; and ice of each method about the SICE command's
// defaults, its concentration and thickness from fields or constants.
void draw_sinks(model::Modules& m, std::mt19937& rng, Inputs& in) {
    auto& c3 = m.swcomm3;
    auto& c2 = m.swcomm2;
    const float depth = in.dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)];

    c3.ilmax = c3.iveg == 1 ? pick(rng, 1, 3) : 1;
    c2.varnpl = chance(rng, 0.5F);
    auto& genarr = m.m_genarr;
    genarr.layh.allocate({c3.ilmax});
    genarr.vegdil.allocate({c3.ilmax});
    genarr.vegnsl.allocate({c3.ilmax});
    genarr.vegdrl.allocate({c3.ilmax});
    const float height = depth * uniform(rng, 0.2F, 1.5F);
    for (int il = 1; il <= c3.ilmax; ++il) {
        genarr.layh(il) = height / static_cast<float>(c3.ilmax);
        genarr.vegdil(il) = 0.002F + 0.048F * uniform(rng, 0.F, 1.F);
        genarr.vegnsl(il) = static_cast<float>(c2.varnpl ? pick(rng, 1, 3) : pick(rng, 1, 1000));
        genarr.vegdrl(il) = 0.1F + 1.9F * uniform(rng, 0.F, 1.F);
    }
    in.npla2 = test::uniform(rng, kPoints, 0.F, 1000.F);

    c3.pturbv(1) = chance(rng, 0.5F) ? 0.01F : 0.002F + 0.05F * uniform(rng, 0.F, 1.F);
    in.turbv2.resize(kPoints);
    for (float& viscosity : in.turbv2) {
        viscosity = math::pow(10.F, -5.F + 4.F * uniform(rng, 0.F, 1.F));
    }
    in.mudl2 = test::uniform(rng, kPoints, 0.F, 1.F);

    const auto vary = [&](float value) { return value * uniform(rng, 0.5F, 1.5F); };
    if (c3.iice == 3) {
        c3.psice(2) = uniform(rng, 0.F, 1.E-6F);
        c3.psice(3) = uniform(rng, 0.F, 1.E-5F);
        c3.psice(4) = vary(1.06E-3F);
        c3.psice(5) = uniform(rng, -1.E-3F, 1.E-3F);
        c3.psice(6) = vary(2.3E-2F);
        c3.psice(7) = uniform(rng, -1.E-2F, 1.E-2F);
        c3.psice(8) = uniform(rng, -1.E-2F, 1.E-2F);
    } else if (c3.iice == 4) {
        c3.psice(1) = vary(0.1F);
    } else if (c3.iice == 5) {
        c3.psice(1) = vary(0.059F);
    } else if (c3.iice == 6) {
        c3.psice(1) = vary(2.9F);
        c3.psice(2) = vary(4.5F);
    }
    c3.pice(1) = 1.F - uniform(rng, 0.F, 1.F);
    c3.pice(2) = 0.05F + 2.95F * uniform(rng, 0.F, 1.F);
    c2.varaice = chance(rng, 0.3F);
    c2.varhice = chance(rng, 0.3F);
    in.aice2 = test::uniform(rng, kPoints, 0.F, 1.F);
    in.hice2 = test::uniform(rng, kPoints, 0.05F, 3.F);
}

// Surf breaking: the coefficients about SWAN's defaults, with and without
// the frequency dependence of IFRSRF 1, whose power the tail PWTAIL(1)
// exceeds, as SwanIntgratSpc requires; and HM, QBLOC and KTETA that put
// the ratio of the energy to the breaking energy at a quarter to four.
void draw_breaking(model::Modules& m, std::mt19937& rng, Inputs& in) {
    auto& c3 = m.swcomm3;
    for (int i = 1; i <= model::Swcomm3::msurf; ++i) {
        c3.psurf(i) = uniform(rng, 0.F, 1.F);
    }
    c3.psurf(1) = log_uniform(rng, 0.1F, 2.F);
    c3.psurf(4) = uniform(rng, 0.2F, 1.F);
    c3.psurf(5) = chance(rng, 0.2F) ? 4.F : uniform(rng, 0.F, 6.F);
    c3.ifrsrf = pick(rng, 0, 1);
    c3.psurf(16) = chance(rng, 0.5F) ? 2.F : uniform(rng, -2.F, 4.F);
    c3.psurf(17) = chance(rng, 0.5F) ? 0.F : uniform(rng, 0.F, 0.6F);
    c3.psurf(18) = chance(rng, 0.5F) ? 1000.F : uniform(rng, c3.psurf(17), 0.9F);
    c3.pwtail(1) = (std::max(c3.psurf(16), 0.F) + 1.F) + uniform(rng, 0.5F, 3.F);
    m.m_wcap.sigm_wam = log_uniform(rng, 0.2F, 10.F);
    in.kteta = chance(rng, 0.7F) ? 1.F : uniform(rng, 1.F, 6.F);
    in.hm = math::sqrt((8.F * in.etot) / in.kteta) * log_uniform(rng, 0.5F, 4.F);
    in.qbloc = chance(rng, 0.1F) ? 0.F : uniform(rng, 0.F, 1.F);
}

// Whitecapping: the coefficients of each formulation about SWAN's defaults,
// with and without the dissipation on currents, and the totals SINTGRL
// leaves in M_WCAP; the velocities in frequency CAS at the point, never
// zero; and the swell dissipation's coefficients with the orbital velocity
// URMSTOP at every grid point.
void draw_whitecapping(model::Modules& m, const test::SpectralGrid& grid, std::mt19937& rng,
                       Inputs& in) {
    auto& c3 = m.swcomm3;
    auto& w = m.m_wcap;
    for (int i = 1; i <= model::Swcomm3::mwcap; ++i) {
        c3.pwcap(i) = uniform(rng, 0.F, 1.F);
    }
    c3.pwcap(1) = log_uniform(rng, 1.E-6F, 1.E-3F);
    c3.pwcap(2) = log_uniform(rng, 1.E-3F, 1.E-2F);
    c3.pwcap(5) = log_uniform(rng, 1.E-3F, 10.F);
    c3.pwcap(7) = log_uniform(rng, 1.E-7F, 1.F);
    c3.pwcap(9) = uniform(rng, 0.5F, 3.F);
    c3.pwcap(10) = chance(rng, 0.5F) ? static_cast<float>(pick(rng, 0, 1)) : uniform(rng, 0.F, 1.F);
    c3.pwcap(11) = chance(rng, 0.5F) ? 1.F : uniform(rng, 0.5F, 2.F);
    c3.pwcap(12) = log_uniform(rng, 1.E-4F, 1.E-2F);
    c3.pwcap(14) = uniform(rng, 0.F, 2.F);
    c3.iwccur = pick(rng, 0, 1);
    w.km_wam = log_uniform(rng, 1.E-2F, 5.F);
    w.km01 = w.km_wam * uniform(rng, 0.7F, 1.3F);
    w.sigm_10 = log_uniform(rng, 0.2F, 10.F);
    w.sigm01 = log_uniform(rng, 0.2F, 10.F);
    w.etot2 = log_uniform(rng, 1.E-4F, 10.F);
    w.etot4 = log_uniform(rng, 0.1F, 200.F);
    w.actot = log_uniform(rng, 1.E-4F, 10.F);
    w.edrktot = log_uniform(rng, 1.E-4F, 10.F);
    c3.pwcap(6) = (w.km01 * math::sqrt(8.F * in.etot)) * log_uniform(rng, 0.5F, 8.F);
    c3.upwards = chance(rng, 0.5F);
    c3.a1sds = math::pow(10.F, -7.F + 1.7F * uniform(rng, 0.F, 1.F));
    c3.a2sds = chance(rng, 0.5F) ? math::pow(10.F, -6.F + 1.7F * uniform(rng, 0.F, 1.F)) : 0.F;
    c3.p1sds = chance(rng, 0.5F) ? 4.F : 2.F + 3.F * uniform(rng, 0.F, 1.F);
    c3.p2sds = chance(rng, 0.5F) ? 4.F : 2.F + 3.F * uniform(rng, 0.F, 1.F);

    in.cas.assign(kBins * kMicmax, 1.E3F);
    for (std::size_t i = 0; i < kBins; ++i) {
        const float sign = chance(rng, 0.5F) ? -1.F : 1.F;
        in.cas[i] = (sign * log_uniform(rng, 1.E-4F, 1.F)) * grid.spcsig[i / kDirections];
    }

    c3.b1z = chance(rng, 0.5F) ? 0.00025F : 0.0001F + 0.002F * uniform(rng, 0.F, 1.F);
    c3.cdsv = 0.5F + 1.5F * uniform(rng, 0.F, 1.F);
    c3.feswell = 0.001F + 0.006F * uniform(rng, 0.F, 1.F);
    in.urmstop.resize(kPoints);
    for (float& velocity : in.urmstop) {
        velocity = ((in.hs * c3.pi2) * in.fp) / 4.F * math::pow(2.F, uniform(rng, -1.F, 1.F));
    }
}

// SWINIT's triad coefficients and those of the TRIAD command for ITRIAD,
// with the transfer function SWAN picks for TCOEF, or in some samples
// another; QTL1 and QTL2 as SWOMPU copies them from what the reference
// FAC3WW works out; and the Ursell numbers and biphases at every grid
// point. The point's Ursell number is below, at or above URSLIM =
// PTRIAD(5) for the triads, and in some samples at or above PTRIAD(3),
// where SOURCE leaves the quadruplets out.
void draw_triads(model::Modules& m, const test::SpectralGrid& grid, std::mt19937& rng, Inputs& in) {
    auto& c3 = m.swcomm3;
    auto& s3 = m.m_snl3;
    const int itriad = c3.itriad;
    c3.ptriad(1) = 1.F;
    c3.ptriad(2) = 2.5F;
    c3.ptriad(3) = 10.F;
    c3.ptriad(4) = 0.63F;
    c3.ptriad(5) = 0.1F;
    c3.ptriad(6) = 0.95F;
    c3.ptriad(7) = 0.F;
    c3.ptriad(8) = 60.F;
    c3.ptriad(10) = -1.F;
    if (itriad == 1) {
        c3.ptriad(2) = -1.F;
    } else if (itriad == 2) {
        c3.ptriad(1) = 0.9F;
        c3.ptriad(8) = -1.F;
    } else if (itriad == 3) {
        c3.ptriad(8) = -1.F;
    } else if (itriad == 5) {
        c3.ptriad(1) = 4.4F;
        c3.ptriad(2) = 4.F / 3.F;
    } else if (itriad == 11) {
        c3.ptriad(1) = 0.05F;
        c3.ptriad(8) = 0.F;
    }
    if (itriad > 0) {
        c3.ptriad(10) = itriad == 2 || itriad == 11 ? 2.F : 4.F;
        if (chance(rng, 0.3F)) {
            c3.ptriad(10) = static_cast<float>(pick(rng, 1, 4));
        }
    }

    in.qtl1.assign(1, 0.F);
    in.qtl2.assign(1, 0.F);
    if (itriad > 0) {
        if (itriad == 1 || itriad == 11) {
            s3.msc4d = kMsc;
            s3.qtri1.allocate({0, 0});
            s3.qtri2.allocate({kMsc, kMcgrd, 2});
        } else if (itriad == 2 || itriad == 3) {
            s3.msc4d = (kMsc * kMsc) + (kMsc * (kMsc - 1) / 2);
            s3.qtri1.allocate({s3.msc4d, 2});
            s3.qtri2.allocate({s3.msc4d, kMcgrd, 4});
        } else {
            s3.msc4d = s3.tcoll ? kMsc * (kMsc - 1) / 2 : kMsc * kMsc;
            s3.qtri1.allocate({s3.msc4d, 2});
            s3.qtri2.allocate({s3.msc4d, kMcgrd, 2});
        }
        differential::store(m);
        fac3ww_(in.dep2.data(), grid.spcsig.data());
        differential::load(m);
        for (int k = 1; k <= s3.qtri1.ubound(1); ++k) {
            for (int j = 1; j <= s3.msc4d; ++j) {
                in.qtl1.push_back(s3.qtri1(j, k));
            }
        }
        in.qtl2.clear();
        for (int k = 1; k <= s3.qtri2.ubound(2); ++k) {
            for (int j = 1; j <= s3.msc4d; ++j) {
                in.qtl2.push_back(s3.qtri2(j, c3.kcgrd(1), k));
            }
        }
        if (in.qtl1.size() > 1) {
            in.qtl1.erase(in.qtl1.begin());
        }
    }

    in.ursell.resize(kPoints);
    in.biphas.resize(kPoints);
    for (std::size_t i = 0; i < kPoints; ++i) {
        in.ursell[i] = 2.F * uniform(rng, 0.F, 1.F);
        in.biphas[i] = -0.5F * c3.pi * uniform(rng, 0.F, 1.F);
    }
    float& here = in.ursell[static_cast<std::size_t>(c3.kcgrd(1) - 1)];
    const int kind = pick(rng, 0, 9);
    if (kind == 0) {
        here = c3.ptriad(5) * uniform(rng, 0.F, 1.F);
    } else if (kind == 1) {
        here = c3.ptriad(5);
    } else if (kind == 2) {
        here = c3.ptriad(3);
    } else if (kind == 3) {
        here = c3.ptriad(3) * uniform(rng, 1.F, 3.F);
    }
}

// The DIA coefficients PQUAD about SWAN's defaults, with one or three
// configurations for the multiple DIA (IQUAD 4); what the reference FAC4WW
// works out for them, as SWCOMP calls it when there are quadruplets; and
// the work arrays and MEMNL4 with stale values. Without quadruplets SWCOMP
// passes XIS zero, which SWIND4 reads. Returns how far the interacting
// directions reach.
int draw_quadruplets(model::Modules& m, const test::SpectralGrid& grid, std::mt19937& rng,
                     Outputs& out) {
    auto& c3 = m.swcomm3;
    c3.pquad(1) = 0.25F;
    c3.pquad(2) = 2.E7F + 2.E7F * uniform(rng, 0.F, 1.F);
    c3.pquad(3) = 5.5F;
    c3.pquad(4) = 0.833F;
    c3.pquad(5) = -1.25F;
    if (c3.iquad == 4) {
        auto& snl4 = m.m_snl4;
        const std::vector<float> lambda = chance(rng, 0.5F)
                                              ? std::vector<float>{0.25F}
                                              : std::vector<float>{0.126F, 0.237F, 0.32F};
        snl4.mdia = static_cast<int>(lambda.size());
        snl4.lambda.allocate({snl4.mdia});
        snl4.cnl4_1.allocate({snl4.mdia});
        snl4.cnl4_2.allocate({snl4.mdia});
        for (int idia = 1; idia <= snl4.mdia; ++idia) {
            snl4.lambda(idia) = lambda[static_cast<std::size_t>(idia - 1)];
            snl4.cnl4_1(idia) = 1.E7F + 5.E7F * uniform(rng, 0.F, 1.F);
            snl4.cnl4_2(idia) = 1.E7F + 5.E7F * uniform(rng, 0.F, 1.F);
        }
        c3.pquad(1) = snl4.lambda(1);
    }
    out["MEMNL4"] = test::uniform(rng, kBins * kPoints, -1.E-3F, 1.E-3F);
    out["WWAWG"].assign(8, 0.F);
    out["WWSWG"].assign(8, 0.F);
    if (c3.iquad == 0) {
        out.xis = 0.F;
        for (const std::string_view name : kWork) {
            out[name].assign(1, 0.F);
        }
        return 0;
    }
    differential::store(m);
    fac4ww_(&out.xis, &out.snlc1, &out.dal1, &out.dal2, &out.dal3, grid.spcsig.data(),
            out.wwint.data(), out.data("WWAWG"), out.data("WWSWG"));
    differential::load(m);
    const auto work = static_cast<std::size_t>(c3.msc4ma - c3.msc4mi + 1) *
                      static_cast<std::size_t>(c3.mdc4ma - c3.mdc4mi + 1);
    for (const std::string_view name : kWork) {
        out[name] = test::uniform(rng, work, 0.F, 1.F);
    }
    return std::max(out.wwint[1], out.wwint[3]);
}

// Sweep ranges as SWPSEL makes them, without a current or with one, that
// keep SWLTA and SWFTIM within AC2 with their window of PTRIAD(8) degrees
// on the full circle, and SWSNL1 and SWSNL2 within their work arrays; and
// the highest frequency of the sweep.
void draw_sweep(const model::Modules& m, std::mt19937& rng, int reach, Inputs& in) {
    const auto& c3 = m.swcomm3;
    const float dint = c3.ptriad(8);
    const int window = c3.itriad > 0 && dint >= 0.F
                           ? static_cast<int>((dint * c3.pi / 180.F) / (2.F * c3.ddir)) + 1
                           : 0;
    const bool sweeps = c3.iquad == 1 || c3.iquad == 2;
    test::Directions dirs;
    do {
        dirs = test::directions(kMdc, kMsc, c3.icur == 0 ? pick(rng, 0, 1) : pick(rng, 0, 4), rng);
    } while (dirs.iddlow > dirs.iddtop || dirs.iddlow - window < 1 - kMdc ||
             (sweeps && !(dirs.iddlow == 1 && dirs.iddtop == kMdc) &&
              (dirs.iddlow < 1 - kMdc + 2 * reach || dirs.iddtop > 2 * kMdc - reach)));
    in.dirs = dirs;
    in.isstop = chance(rng, 0.5F) ? kMsc : pick(rng, 1, kMsc);
}

// A spectral density of the bottom (m4) from 1E-4 to 1E3, more of them small.
float density(std::mt19937& rng) {
    const float u = uniform(rng, 0.F, 1.F);
    return 1.E3F * (u * u) * (u * u) + 1.E-4F;
}

// Bragg scattering: FBDXY for SWBRAGG1 with densities at the point, some of
// them zero, and -1 elsewhere, which SWBRAGG1 must not read; for SWFB a
// rough bottom on a wave number grid of 2 to 65 points either way, with the
// spacings of bottom grids of 0.5 to 20 m and SWAN's cutoff or another; and
// FBD and MEMBRG with stale values.
void draw_bragg(model::Modules& m, std::mt19937& rng, Outputs& out) {
    auto& c3 = m.swcomm3;
    auto& b = m.swanbraggscat;
    const int kc = c3.kcgrd(1);
    if (c3.ibrag == 1) {
        b.fbdxy.allocate({kMdc, kMdc, kMsc, kMcgrd}, -1.F);
        for (int is = 1; is <= kMsc; ++is) {
            for (int id = 1; id <= kMdc; ++id) {
                for (int ida = 1; ida <= kMdc; ++ida) {
                    b.fbdxy(ida, id, is, kc) = chance(rng, 0.2F) ? 0.F : density(rng);
                }
            }
        }
    } else if (c3.ibrag == 2 || c3.ibrag == 3) {
        const auto spacing = [&]() { return 0.5F * math::pow(40.F, uniform(rng, 0.F, 1.F)); };
        b.mkbx = pick(rng, 2, 65);
        b.mkby = chance(rng, 0.5F) ? b.mkbx : pick(rng, 2, 65);
        b.dkbx = c3.pi2 / (spacing() * static_cast<float>(b.mkbx));
        b.dkby = c3.pi2 / (spacing() * static_cast<float>(b.mkby));
        c3.pbrag(2) = chance(rng, 0.5F) ? 5.F : 1.F + 19.F * uniform(rng, 0.F, 1.F);
        b.fb.allocate({b.mkbx, b.mkby, kMcgrd});
        for (int ip = 1; ip <= kMcgrd; ++ip) {
            for (int jk = 1; jk <= b.mkby; ++jk) {
                for (int ik = 1; ik <= b.mkbx; ++ik) {
                    b.fb(ik, jk, ip) = density(rng);
                }
            }
        }
    }
    out["FBD"] = test::uniform(rng, kDirections * kBins, -1.F, 1.F);
    out["MEMBRG"] = test::uniform(rng, kBins * kPoints, -1.E-3F, 1.E-3F);
}

// Reflecting obstacles in some samples, with the reflection source REFLSO
// added in the bins ANYBIN marks; the grid, regular, curvilinear or
// unstructured, whose matrices SOURCE keeps (OPTG 5); and the matrices,
// test point output, coefficients and GROWW with the values of an earlier
// sweep.
void draw_matrices(model::Modules& m, std::mt19937& rng, Case& c) {
    m.swcomm3.numobs = chance(rng, 0.3F) ? pick(rng, 1, 3) : 0;
    for (std::size_t i = 0; i < kBins; ++i) {
        c.in.anybin.set(i, chance(rng, 0.8F));
    }
    c.in.reflso = test::uniform(rng, kBins, -1.E-4F, 1.E-4F);
    m.swcomm2.optg = chance(rng, 0.3F) ? 5 : pick(rng, std::array{1, 3});

    Outputs& out = c.out;
    out["IMATDA"] = test::uniform(rng, kBins, 0.F, 1.E-3F);
    out["IMATRA"] = test::uniform(rng, kBins, -1.E-3F, 1.E-3F);
    out["ALIMW"] = test::uniform(rng, kBins, 0.F, 1.E-3F);
    for (const std::string_view name :
         {"PLWNDS", "PLWNDD", "PLWCAP", "PLBTFR", "PLSWEL", "PLWBRK", "PLNL4S", "PLNL4D", "PLVEGT",
          "PLTURB", "PLMUD", "PLICE", "PLBRAG", "PLTRI"}) {
        out[name] = test::uniform(rng, kBins * kNptst, -1.E-3F, 1.E-3F);
    }
    out["DISSC0"] = test::uniform(rng, kBins * model::Swcomm3::mdisp, 0.F, 1.E-3F);
    out["DISSC1"] = test::uniform(rng, kBins * model::Swcomm3::mdisp, 0.F, 1.E-3F);
    out["GENC0"] = test::uniform(rng, kBins * model::Swcomm3::mgenr, 0.F, 1.E-3F);
    out["GENC1"] = test::uniform(rng, kBins * model::Swcomm3::mgenr, 0.F, 1.E-3F);
    out["REDC0"] = test::uniform(rng, kBins * model::Swcomm3::mreds, 0.F, 1.E-3F);
    out["REDC1"] = test::uniform(rng, kBins * model::Swcomm3::mreds, 0.F, 1.E-3F);
    for (std::size_t i = 0; i < kBins; ++i) {
        c.groww.set(i, i % 3 == 0);
    }
}

// Everything of a sample beyond its processes and point, which m and c
// already hold.
void draw(model::Modules& m, fortran::Io& io, const test::SpectralGrid& grid, std::mt19937& rng,
          Case& c) {
    auto& c3 = m.swcomm3;
    for (int i = 2; i <= c3.icmax; ++i) {
        c3.kcgrd(i) = pick(rng, 1, kMcgrd);
    }
    c3.kcgrd(1) = pick(rng, 2, kMcgrd);
    c3.ixcgrd(1) = c.point.ix;
    c3.iycgrd(1) = c.point.iy;
    c3.nstatc = pick(rng, 0, 1);
    c3.icur = chance(rng, 0.4F) ? 1 : 0;
    m.swcomm2.icond = chance(rng, 0.5F) ? 0 : 4;
    draw_sea(m, io, grid, rng, c.in);
    draw_wind(m, grid, rng, c);
    draw_bottom(m, rng, c.in, c.out);
    draw_sinks(m, rng, c.in);
    draw_breaking(m, rng, c.in);
    draw_whitecapping(m, grid, rng, c.in);
    draw_triads(m, grid, rng, c.in);
    const int reach = draw_quadruplets(m, grid, rng, c.out);
    draw_sweep(m, rng, reach, c.in);
    draw_bragg(m, rng, c.out);
    draw_matrices(m, rng, c);
}

void run_port(model::Modules& m, fortran::Io& io, const test::SpectralGrid& grid, const Case& c,
              Outputs& o, bool* groww) {
    const Point& p = c.point;
    const Inputs& in = c.in;
    const float* spcdir = grid.spcdir.data();
    source(m, io, p.iter, p.ix, p.iy, p.swpdir, in.kwave.data(), grid.spcsig.data(),
           spcdir + kDirections, spcdir + (2 * kDirections), in.ac2.data(), in.dep2.data(),
           o.data("IMATDA"), o.data("IMATRA"), in.abrbot, in.kmespc, in.smespc, in.ubot.data(),
           o.ufric, in.ux2.data(), in.uy2.data(), in.dirs.sweep.idcmin.data(),
           in.dirs.sweep.idcmax.data(), in.dirs.iddlow, in.dirs.iddtop, in.idwmin, in.idwmax,
           in.isstop, o.data("PLWNDS"), o.data("PLWNDD"), o.data("PLWCAP"), o.data("PLBTFR"),
           o.data("PLSWEL"), o.data("PLWBRK"), o.data("PLNL4S"), o.data("PLNL4D"), o.data("PLVEGT"),
           o.data("PLTURB"), o.data("PLMUD"), o.data("PLICE"), o.data("PLBRAG"), o.data("PLTRI"),
           in.hs, in.etot, in.qbloc, in.thetaw, in.hm, o.fpm, in.wind10, o.etotw, groww,
           o.data("ALIMW"), in.smebrk, in.kteta, o.snlc1, o.dal1, o.dal2, o.dal3, o.data("UE"),
           o.data("SA1"), o.data("SA2"), o.data("DA1C"), o.data("DA1P"), o.data("DA1M"),
           o.data("DA2C"), o.data("DA2P"), o.data("DA2M"), o.data("SFNL"), o.data("DSNL"),
           o.data("MEMNL4"), o.wwint.data(), o.data("WWAWG"), o.data("WWSWG"), in.cgo.data(),
           o.data("USTAR"), o.data("ZELEN"), spcdir, in.anywnd.port(), in.dmw.data(), o.data("FBD"),
           o.data("MEMBRG"), in.cas.data(), in.qtl1.data(), in.qtl2.data(), o.data("MEMSINA"),
           o.data("MEMSINB"), o.data("DISSC0"), o.data("DISSC1"), o.data("GENC0"), o.data("GENC1"),
           o.data("REDC0"), o.data("REDC1"), o.xis, o.data("FRCOEF"), p.it, in.npla2.data(),
           in.turbv2.data(), in.mudl2.data(), in.aice2.data(), in.hice2.data(), in.ursell.data(),
           in.anybin.port(), in.reflso.data(), o.data("TAUWV"), in.biphas.data(),
           in.urmstop[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)]);
}

void run_reference(const test::SpectralGrid& grid, const Case& c, Outputs& o, int* groww) {
    const Point& p = c.point;
    const Inputs& in = c.in;
    const float* spcdir = grid.spcdir.data();
    source_(&p.iter, &p.ix, &p.iy, &p.swpdir, in.kwave.data(), grid.spcsig.data(),
            spcdir + kDirections, spcdir + (2 * kDirections), in.ac2.data(), in.dep2.data(),
            o.data("IMATDA"), o.data("IMATRA"), &in.abrbot, &in.kmespc, &in.smespc, in.ubot.data(),
            &o.ufric, in.ux2.data(), in.uy2.data(), in.dirs.sweep.idcmin.data(),
            in.dirs.sweep.idcmax.data(), &in.dirs.iddlow, &in.dirs.iddtop, &in.idwmin, &in.idwmax,
            &in.isstop, o.data("PLWNDS"), o.data("PLWNDD"), o.data("PLWCAP"), o.data("PLBTFR"),
            o.data("PLSWEL"), o.data("PLWBRK"), o.data("PLNL4S"), o.data("PLNL4D"),
            o.data("PLVEGT"), o.data("PLTURB"), o.data("PLMUD"), o.data("PLICE"), o.data("PLBRAG"),
            o.data("PLTRI"), &in.hs, &in.etot, &in.qbloc, &in.thetaw, &in.hm, &o.fpm, &in.wind10,
            &o.etotw, groww, o.data("ALIMW"), &in.smebrk, &in.kteta, &o.snlc1, &o.dal1, &o.dal2,
            &o.dal3, o.data("UE"), o.data("SA1"), o.data("SA2"), o.data("DA1C"), o.data("DA1P"),
            o.data("DA1M"), o.data("DA2C"), o.data("DA2P"), o.data("DA2M"), o.data("SFNL"),
            o.data("DSNL"), o.data("MEMNL4"), o.wwint.data(), o.data("WWAWG"), o.data("WWSWG"),
            in.cgo.data(), o.data("USTAR"), o.data("ZELEN"), spcdir, in.anywnd.ref(), in.dmw.data(),
            o.data("FBD"), o.data("MEMBRG"), in.cas.data(), in.qtl1.data(), in.qtl2.data(),
            o.data("MEMSINA"), o.data("MEMSINB"), o.data("DISSC0"), o.data("DISSC1"),
            o.data("GENC0"), o.data("GENC1"), o.data("REDC0"), o.data("REDC1"), &o.xis,
            o.data("FRCOEF"), &p.it, in.npla2.data(), in.turbv2.data(), in.mudl2.data(),
            in.aice2.data(), in.hice2.data(), in.ursell.data(), in.anybin.ref(), in.reflso.data(),
            o.data("TAUWV"), in.biphas.data(), in.urmstop.data());
}

std::string describe(const model::Modules& m, const Case& c, int sample) {
    const auto& c3 = m.swcomm3;
    const Point& p = c.point;
    std::ostringstream s;
    s << "sample " << sample << ": IBOT " << c3.ibot << ", IMUD " << c3.imud << ", IVEG " << c3.iveg
      << ", ITURBV " << c3.iturbv << ", IICE " << c3.iice << ", ISURF " << c3.isurf << ", IWIND "
      << c3.iwind << ", PWIND(31) " << c3.pwind(31) << ", IWCAP " << c3.iwcap << ", ITRIAD "
      << c3.itriad << ", TCOLL " << m.m_snl3.tcoll << ", IQUAD " << c3.iquad << ", IBRAG "
      << c3.ibrag << ", ICUR " << c3.icur << ", OPTG " << m.swcomm2.optg << ", NUMOBS " << c3.numobs
      << ", ITER " << p.iter << ", IT " << p.it << ", SWPDIR " << p.swpdir << ", IX " << p.ix
      << ", IY " << p.iy << ", ONED " << c3.oned << ", KCGRD(1) " << c3.kcgrd(1) << ", depth "
      << c.in.dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)] << ", U10 " << c.in.wind10
      << ", ITEST " << m.ocpcomm4.itest << ", LTRACE " << m.ocpcomm4.ltrace << ", TESTFL "
      << m.swcomm4.testfl;
    return s.str();
}

// Runs the port and the reference from the same state, and expects the same
// arguments, modules and output.
void expect_same(model::Modules& m, differential::PrintUnit& print, const test::SpectralGrid& grid,
                 Case& c, const std::string& where) {
    for (std::size_t i = 0; i < kArrays.size(); ++i) {
        ASSERT_FALSE(c.out.arrays.at(i).empty()) << kArrays.at(i) << ", " << where;
    }
    // An earlier sweep leaves zero in the slots that no process writes.
    const SourceSlots slots = source_slots(m.swcomm3, m.swcomm2);
    for (const Coefficients& a : kCoefficients) {
        for (int k = 1; k <= a.slots; ++k) {
            if (!in_slots(slots, a, k)) {
                std::ranges::fill(slot_of(c.out[a.name], k), 0.F);
            }
        }
    }
    Outputs reference = c.out;
    const std::vector<float> ac2 = c.in.ac2;
    differential::store(m);
    run_port(m, print.io(), grid, c, c.out, c.groww.port());
    run_reference(grid, c, reference, c.groww.reference());
    model::Modules after{};
    differential::load(after);

    for (std::size_t i = 0; i < kArrays.size(); ++i) {
        EXPECT_EQ(differential::mismatches<float>(c.out.arrays.at(i), reference.arrays.at(i)), "")
            << kArrays.at(i) << ", " << where;
    }
    // No process writes a slot outside source_slots.
    const std::vector<float> zeros(kBins, 0.F);
    for (const Coefficients& a : kCoefficients) {
        for (int k = 1; k <= a.slots; ++k) {
            if (!in_slots(slots, a, k)) {
                EXPECT_EQ(differential::mismatches<float>(slot_of(reference[a.name], k), zeros), "")
                    << a.name << " slot " << k << " is not in source_slots, " << where;
            }
        }
    }
    EXPECT_EQ(differential::mismatches<int>(c.out.wwint, reference.wwint), "")
        << "WWINT, " << where;
    EXPECT_EQ(differential::mismatches<float>(c.out.scalars(), reference.scalars()), "")
        << "UFRIC, FPM, ETOTW, SNLC1, DAL1, DAL2, DAL3, XIS, " << where;
    EXPECT_EQ(differential::mismatches<int>(c.groww.port_values(), c.groww.reference_values()), "")
        << "GROWW, " << where;
    EXPECT_EQ(differential::mismatches<float>(c.in.ac2, ac2), "") << "AC2, " << where;
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences.front()) << ", " << where;
    const auto [port, ref] = print.appended();
    EXPECT_EQ(port, ref) << where;
}

// The branches of SOURCE a sample takes, counted.
void count(std::map<std::string, int>& coverage, const model::Modules& m, const Case& c,
           int sample) {
    const auto& c3 = m.swcomm3;
    const auto add = [&](const std::string& name, int value) {
        ++coverage[name + " " + std::to_string(value)];
    };
    add("IBOT", c3.ibot);
    add("IMUD", c3.imud);
    add("IVEG", c3.iveg);
    add("ITURBV", c3.iturbv);
    add("IICE", c3.iice);
    add("ISURF", c3.isurf);
    add("IWIND", c3.iwind);
    add("IWCAP", c3.iwcap);
    add("ITRIAD", c3.itriad);
    add("IQUAD", c3.iquad);
    add("IBRAG", c3.ibrag);
    add("OPTG", m.swcomm2.optg);
    add("obstacles", static_cast<int>(c3.numobs != 0));
    add("full circle", static_cast<int>(c.point.full_circle()));
    add("ice field", static_cast<int>(m.swcomm2.varaice));
    if (c3.iwind >= 3) {
        add("linear growth, IWIND 8", static_cast<int>(c3.pwind(31) > 0.F && c3.iwind == 8));
        add("linear growth", static_cast<int>(c3.pwind(31) > 0.F));
    }
    if (c3.iwind == 8) {
        add("IWIND 8 full circle", static_cast<int>(c.point.full_circle()));
    }
    if (c3.iwcap == 8) {
        add("IWCAP 8 Zieger, Rogers, Ardhuin",
            c3.zieger ? 1 : (c3.rogers ? 2 : (c3.ardhuin ? 3 : 0)));
    }
    if (c3.itriad == 5) {
        add("ITRIAD 5 TCOLL", static_cast<int>(m.m_snl3.tcoll));
    }
    if (c3.itriad > 0) {
        add("triads held back", static_cast<int>(c3.icur == 1 && c.point.iter == 1));
    }
    const float ursell = c.in.ursell[static_cast<std::size_t>(c3.kcgrd(1) - 1)];
    if (c3.iquad > 0) {
        add("quadruplets below PTRIAD(3)", static_cast<int>(ursell < c3.ptriad(3)));
        add("quadruplets at PTRIAD(3)", static_cast<int>(ursell == c3.ptriad(3)));
    }
    if ((c3.iquad == 3 || c3.iquad == 4 || c3.iquad == 8) && ursell < c3.ptriad(3)) {
        add("IQUAD " + std::to_string(c3.iquad) + " computed",
            static_cast<int>(c.point.iter == 1 || c.point.full_circle()));
    }
    if (c3.ibrag == 3) {
        add("IBRAG 3 full circle", static_cast<int>(c.point.full_circle()));
    }
    if (sample % 10 == 0) {
        add("study", 1);
    }
}

TEST(Source, MatchesReference) {
    differential::PrintUnit print(kUnit, "source_test", "matches");
    std::mt19937 rng(6825);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::map<std::string, int> coverage;
    for (int sample = 0; sample < kSamples; ++sample) {
        model::Modules m{};
        const test::SpectralGrid grid = setup(m);
        draw_processes(m, sample, rng);
        Case c;
        c.point = draw_point(rng);
        draw(m, print.io(), grid, rng, c);
        m.ocpcomm4.itest = pick(rng, 0, 1);
        m.ocpcomm4.ltrace = chance(rng, 0.5F);
        m.swcomm4.testfl = chance(rng, 0.5F);
        m.swcomm4.iptst = pick(rng, 1, kNptst);
        expect_same(m, print, grid, c, describe(m, c, sample));
        count(coverage, m, c, sample);
    }

    // Each branch runs in a fair number of samples.
    std::vector<std::pair<std::string, int>> least = {
        {"study 1", 60},
        {"IWCAP 8 Zieger, Rogers, Ardhuin 0", 8},
        {"IWCAP 8 Zieger, Rogers, Ardhuin 1", 8},
        {"IWCAP 8 Zieger, Rogers, Ardhuin 2", 8},
        {"IWCAP 8 Zieger, Rogers, Ardhuin 3", 8},
        {"ITRIAD 5 TCOLL 0", 20},
        {"ITRIAD 5 TCOLL 1", 60},
        {"linear growth, IWIND 8 1", 15},
        {"triads held back 0", 100},
        {"triads held back 1", 40},
        {"quadruplets at PTRIAD(3) 1", 20},
        {"quadruplets below PTRIAD(3) 0", 40},
        {"OPTG 5", 100},
        {"obstacles 1", 100},
        {"ice field 1", 100},
    };
    const auto values = [&](const std::string& name, const std::vector<int>& all, int n) {
        for (const int value : all) {
            least.emplace_back(name + " " + std::to_string(value), n);
        }
    };
    values("IBOT", {0, 1, 2, 3, 4, 5}, 40);
    values("IMUD", {0, 1}, 150);
    values("IVEG", {0, 1, 2}, 100);
    values("ITURBV", {0, 1, 2}, 100);
    values("IICE", {0, 1, 2, 3, 4, 5, 6}, 35);
    values("ISURF", {0, 1, 2, 3, 4, 5, 6, 7, 8}, 30);
    values("IWIND", {0, 1, 2, 3, 4, 5, 8}, 40);
    values("IWCAP", {0, 1, 2, 3, 4, 5, 7, 8}, 35);
    values("ITRIAD", {0, 1, 2, 3, 5, 11}, 45);
    values("IQUAD", {0, 1, 2, 3, 4, 8}, 45);
    values("IBRAG", {0, 1, 2, 3, 4}, 60);
    values("full circle", {0, 1}, 150);
    values("IWIND 8 full circle", {0, 1}, 15);
    values("IBRAG 3 full circle", {0, 1}, 20);
    values("IQUAD 3 computed", {0, 1}, 10);
    values("IQUAD 4 computed", {0, 1}, 10);
    values("IQUAD 8 computed", {0, 1}, 10);
    for (const auto& [name, n] : least) {
        EXPECT_GE(coverage[name], n) << name;
    }
}

TEST(Source, XnlQuadrupletsMatchReference) {
    differential::PrintUnit print(kUnit, "source_test", "xnl");
    std::mt19937 rng(7704);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int sample = 0; sample < kXnlSamples; ++sample) {
        model::Modules m{};
        const test::SpectralGrid grid = setup(m);
        m.swcomm3.iquad = 51 + (sample / 8) % 3;
        m.swcomm3.igen = 3;
        Case c;
        c.point = xnl_point(m, rng);
        draw(m, print.io(), grid, rng, c);
        c.in.ursell[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)] =
            m.swcomm3.ptriad(3) * uniform(rng, 0.F, 0.9F);
        m.ocpcomm4.itest = sample % 2 == 0 ? 30 : 100;
        m.swcomm4.testfl = (sample / 2) % 2 == 1;
        m.ocpcomm4.ltrace = (sample / 4) % 2 == 1;
        m.swcomm4.iptst = pick(rng, 1, kNptst);
        expect_same(m, print, grid, c, describe(m, c, sample));
    }
}

// A point at which SOURCE calls SWINTFXNL on a two-dimensional grid: any
// point of the first sweep, the first column in the second, the first row
// in the third and the corner in the fourth.
Point full_circle_point(std::mt19937& rng) {
    Point p;
    p.iter = pick(rng, 1, 3);
    p.it = pick(rng, 1, 2);
    p.swpdir = pick(rng, 1, 4);
    p.ix = pick(rng, 1, kMxc);
    p.iy = pick(rng, 1, kMyc);
    if (p.swpdir == 2) {
        p.ix = 1;
    } else if (p.swpdir == 3) {
        p.iy = 1;
    } else if (p.swpdir == 4) {
        p.ix = kMxc;
        p.iy = 1;
    }
    return p;
}

// The depth of every point of the XNL samples.
constexpr float kXnlDepth = 20.F;

// M_XNLDATA and M_FILEIO after XNL_INIT, as SWCOMP calls it, for IQUAD
// (51 to 53) on setup's grid with every point at kXnlDepth. The port makes
// the interaction grid in a directory of its own, which it removes again;
// its units are closed.
void xnl_initialised(model::Modules& m, const test::SpectralGrid& grid, int iquad) {
    namespace fs = std::filesystem;
    const fs::path start = fs::current_path();
    const fs::path dir = start / ("source_test_xnl_" + std::to_string(iquad));
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);
    {
        fortran::Io io;
        init_constants(m);
        std::vector<float> dird(kDirections);
        for (std::size_t id = 0; id < kDirections; ++id) {
            dird[id] = (grid.spcdir[id] * 180.F) / m.swcomm3.pi;
        }
        const std::vector<float> depths(kPoints - 1, kXnlDepth);
        int ierror = -1;
        xnl_init(m, io, grid.spcsig.data(), dird.data(), kMsc, kMdc, -4.F, m.swcomm3.grav,
                 depths.data(), kMcgrd - 1, iquad - 50, 3, 1, ierror);
        EXPECT_EQ(ierror, 0) << "IQUAD " << iquad;
    }
    fs::current_path(start);
    fs::remove_all(dir);
}

// Where SOURCE works out the full circle, it calls SWINTFXNL for the XNL
// quadruplets.
TEST(Source, XnlQuadrupletsAtFullCirclePointsMatchReference) {
    differential::PrintUnit print(kUnit, "source_test", "xnl full circle");
    std::mt19937 rng(7858);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int iquad = 51; iquad <= 53; ++iquad) {
        model::Modules initialised{};
        xnl_initialised(initialised, setup(initialised), iquad);
        for (int sample = 0; sample < 4; ++sample) {
            model::Modules m{};
            const test::SpectralGrid grid = setup(m);
            m.m_constants = initialised.m_constants;
            m.m_xnldata = initialised.m_xnldata;
            m.m_fileio = initialised.m_fileio;
            m.swcomm3.iquad = iquad;
            m.swcomm3.igen = 3;
            Case c;
            c.point = full_circle_point(rng);
            draw(m, print.io(), grid, rng, c);
            std::ranges::fill(c.in.dep2, kXnlDepth);
            c.in.ursell[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)] =
                m.swcomm3.ptriad(3) * uniform(rng, 0.F, 0.9F);
            m.ocpcomm4.itest = sample % 2 == 0 ? 30 : 100;
            m.swcomm4.testfl = sample % 3 == 1;
            m.ocpcomm4.ltrace = sample == 3;
            m.swcomm4.iptst = pick(rng, 1, kNptst);
            expect_same(m, print, grid, c, describe(m, c, sample));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
