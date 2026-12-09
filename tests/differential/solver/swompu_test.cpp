// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOMPU against the reference: one grid point of one sweep, on a small
// regular, rotated or curvilinear grid in Cartesian or spherical
// coordinates, or on a one-dimensional transect. The samples draw:
// - the sweep, the point within the range SWCOMP sweeps, so that the upwave
//   and downwave neighbours of the stencils of the BSBT, SORDUP and S&L
//   schemes (PROPSC 1 to 3) fall inside or outside the grid, repeating in x
//   (KREPTX) or not, on land or dry, and the scheme falls back as SWAN
//   prescribes; land points and dry points, where SWOMPU returns early;
// - obstacles, which make the higher order schemes fall back where they
//   cross the stencil, and whose transmission and reflection SWTRCF works
//   out where they cross the point's links;
// - the processes: the study's configuration (GEN3 WESTH, BREAKING,
//   FRICTION JONSWAP, collinear TRIAD and DIA quadruplets) in a fifth of the
//   samples, and otherwise GEN3 KOMEN, JANSSEN and ST6, GEN1, GEN2 or no
//   wind, each with bottom friction, breaking, triads and quadruplets on or
//   off;
// - the first iteration of a stationary computation, with SPREDT's first
//   estimate, later iterations and nonstationary time steps; currents, the
//   scheme in frequency space (PNUMS(8): SIP, or explicit with the CFL
//   criterion), refraction, frequency shift and spherical refraction on or
//   off; rescaling, the output quantities of LADDS, the limiter on or off
//   and the Hersbach and Janssen one, and ACUPDA off;
// - test points, and ITEST up to 220, so that every test output of SWOMPU
//   runs along with those of its callees.
// SWMATR holds what an earlier point left, but zero in the slots of SOURCE's
// coefficients that no process of the computation writes, as in a run.
// It compares every argument, the module state and the PRINT output byte for
// byte. SOURCE's own test covers the processes this one leaves out.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/physics_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "solver/source.hpp"
#include "solver/swompu.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" {
void swompu_(const int* swpdir, const int* ksx, const int* ksy, const int* ix, const int* iy,
             const float* ddx, const float* ddy, const float* dt, float* snlc1, float* dal1,
             float* dal2, float* dal3, float* xis, float* swtsda, int* inocnv, float* ac2,
             float* compda, const float* spcdir, const float* spcsig, const int* xytst,
             const int* iter, float* cgo, float* cax, float* cay, float* cas, float* cad,
             float* swmatr, int* lswmat, float* kwave, float* dmw, float* alimw, int* groww,
             float* ue, float* sa1, float* sa2, float* da1c, float* da1p, float* da1m, float* da2c,
             float* da2p, float* da2m, float* sfnl, float* dsnl, float* memnl4, float* qtl1,
             float* qtl2, int* idcmin, int* idcmax, int* wwint, float* wwawg, float* wwswg,
             int* iscmin, int* iscmax, int* anywnd, const float* ac1, const int* it,
             const float* xcgrid, const float* ycgrid, const int* kgrpnt, const int* cross,
             float* obredf, float* reflso, float* fbd, float* membrg, float* sigft, float* cgft,
             std::complex<float>* uxft, std::complex<float>* uyft, std::complex<double>* cft,
             double* rft, double* sft, double* wft, double* wsave, std::complex<double>* cfd,
             double* wfd, double* wsavd, float* memqcm, float* memqcb, int* islmin, int* nflim,
             int* nrscal, float* memsina, float* memsinb, float* cax1, float* cay1);
void fac4ww_(float* xis, float* snlc1, float* dal1, float* dal2, float* dal3, const float* spcsig,
             int* wwint, float* wwawg, float* wwswg);
void fac3ww_(const float* dep, const float* spcsig);
void swobst_(const float* xcgrid, const float* ycgrid, const int* kgrpnt, int* cross);
void kscip1_(const int* mmt, const float* sig, const float* d, float* k, float* cg, float* n,
             float* nd);
}

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

constexpr int kMdc = 18;
constexpr int kMsc = 20;
constexpr int kUnit = 88;
constexpr int kSamples = 400;
constexpr int kPrintSamples = 60;
constexpr std::size_t kDirections = kMdc;
constexpr std::size_t kBins = std::size_t{kMdc} * std::size_t{kMsc};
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

// SWINIT's defaults of what SWOMPU and its callees read, with PNUMS(2) and
// PNUMS(8) as SWAN's checks after the commands leave them.
void swinit(model::Modules& m) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.pwtail(1) = 4.F;
    c3.pwtail(2) = 2.5F;
    c3.pwtail(3) = c3.pwtail(1) + 1.F;
    c3.pwtail(4) = 3.F;
    c3.depmin = 0.05F;
    c3.cdcap = 99999.F;
    c3.uscap = 99999.F;
    c3.irefr = 1;
    c3.itfre = 1;
    c3.idrag = 1;
    c3.igen = 3;
    c3.iquad = 2;
    c3.iwcap = 7;
    c3.isurf = 1;
    c3.brescl = true;
    c3.acupda = true;
    c4.propsc = 1;
    c4.propsl = 1;
    c4.rearth = 2.E7F / c3.pi;
    c4.lendeg = 2.E7F / 180.F;
    const std::array<std::pair<int, float>, 33> pnums = {{{1, 0.01F},
                                                          {2, 0.005F},
                                                          {3, 1000.F},
                                                          {4, 99.5F},
                                                          {5, 0.F},
                                                          {6, 0.5F},
                                                          {7, 0.5F},
                                                          {8, 1.F},
                                                          {9, 0.01F},
                                                          {12, 1.E-4F},
                                                          {13, 0.F},
                                                          {14, 20.F},
                                                          {15, 0.005F},
                                                          {16, 1000.F},
                                                          {17, -999.F},
                                                          {18, 0.8F},
                                                          {19, 0.5F * math::sqrt(2.F)},
                                                          {20, 0.1F},
                                                          {21, 1.F},
                                                          {23, 1.E-6F},
                                                          {24, 0.F},
                                                          {25, 1000.F},
                                                          {26, 0.2F},
                                                          {27, 2.F},
                                                          {28, 1.F},
                                                          {29, 0.F},
                                                          {30, 0.F},
                                                          {32, 1.F},
                                                          {33, 0.F},
                                                          {34, 0.9F},
                                                          {35, 0.F},
                                                          {36, 0.9F},
                                                          {37, 95.F}}};
    for (const auto& [i, value] : pnums) {
        c3.pnums(i) = value;
    }
    const std::array<std::pair<int, float>, 13> pwcap = {{{1, 2.36E-5F},
                                                          {2, 3.02E-3F},
                                                          {3, 4.5F},
                                                          {4, 0.5F},
                                                          {5, 1.F},
                                                          {6, 0.88F},
                                                          {7, 1.F},
                                                          {8, 0.75F},
                                                          {9, 2.F},
                                                          {10, 1.F},
                                                          {11, 1.F},
                                                          {12, 1.75E-3F},
                                                          {14, 0.8F}}};
    for (const auto& [i, value] : pwcap) {
        c3.pwcap(i) = value;
    }
    c3.a1sds = 2.8E-6F;
    c3.a2sds = 3.5E-5F;
    c3.p1sds = 4.F;
    c3.p2sds = 4.F;
    c3.upwards = true;
    c3.cdsv = 1.2F;
    c3.wndscl = 32.F;
    c3.cdfac = 1.F;
    c3.b1z = 0.00025F;
    c3.ardhuin = true;
    c3.fpi = 1.F;
    c3.pbot(2) = 0.015F;
    c3.pbot(3) = 0.038F;
    c3.pbot(4) = -0.08F;
    c3.pbot(5) = 0.05F;
    c3.pbot(6) = 2.65F;
    c3.pbot(7) = 0.0001F;
    c3.psurf(1) = 1.F;
    c3.psurf(2) = 0.73F;
    c3.pmud(2) = 1300.F;
    c3.pmud(3) = 0.0076F;
    c3.pmud(4) = c3.rho;
    c3.pmud(5) = 1.3E-6F;
    c3.pbrag(2) = 5.F;
    c3.ptriad(1) = 1.F;
    c3.ptriad(2) = 2.5F;
    c3.ptriad(3) = 10.F;
    c3.ptriad(4) = 0.63F;
    c3.ptriad(5) = 0.1F;
    c3.ptriad(6) = 0.95F;
    c3.ptriad(8) = 60.F;
    c3.ptriad(10) = -1.F;
    c3.pquad(1) = 0.25F;
    c3.pquad(2) = 3.E7F;
    c3.pquad(3) = 5.5F;
    c3.pquad(4) = 0.833F;
    c3.pquad(5) = -1.25F;
    const std::array<float, 17> pwind = {188.F, 0.59F,  0.12F, 250.F,   0.0023F,  -0.223F,
                                         0.F,   -0.56F, 0.F,   0.0036F, 0.00123F, 1.F,
                                         0.13F, 0.01F,  0.41F, 1.28F,   c3.rho};
    for (std::size_t i = 0; i < pwind.size(); ++i) {
        c3.pwind(static_cast<int>(i) + 1) = pwind.at(i);
    }
    c3.pwind(9) = c3.pwind(16) / c3.rho;
    c3.vector_tau = true;
    auto& snl4 = m.m_snl4;
    snl4.mdia = 6;
    snl4.lambda.allocate({6});
    snl4.cnl4_1.allocate({6});
    snl4.cnl4_2.allocate({6});
    const std::array<float, 6> lambda = {0.08F, 0.09F, 0.11F, 0.15F, 0.16F, 0.29F};
    const std::array<float, 6> cnl4 = {8.77F, -13.82F, 10.02F, -15.92F, 14.41F, 0.65F};
    for (int i = 1; i <= 6; ++i) {
        snl4.lambda(i) = lambda.at(static_cast<std::size_t>(i - 1));
        snl4.cnl4_1(i) = cnl4.at(static_cast<std::size_t>(i - 1)) * math::pow(2.F * c3.pi, 9.F);
        snl4.cnl4_2(i) = snl4.cnl4_1(i);
    }
}

// The columns of COMPDA, each variable SWOMPU or a callee reads or writes in
// one of its own, the planes of SWMATR and LSWMAT as SWCOMP numbers them,
// and the test point variables of SWTSDA as SWINIT does.
void layout(model::Modules& m) {
    auto& c3 = m.swcomm3;
    int column = 0;
    for (int* j :
         {&c3.jdiss,  &c3.jubot,  &c3.jqb,    &c3.jstp,   &c3.jdhs,   &c3.jdp1,   &c3.jdp2,
          &c3.jvx1,   &c3.jvy1,   &c3.jvx2,   &c3.jvy2,   &c3.jvx3,   &c3.jvy3,   &c3.jdp3,
          &c3.jwx2,   &c3.jwy2,   &c3.jwx3,   &c3.jwy3,   &c3.jdtm,   &c3.jleak,  &c3.jwlv1,
          &c3.jwlv3,  &c3.jwlv2,  &c3.jhsibc, &c3.jhs,    &c3.jursel, &c3.jbotlv, &c3.jbiph,
          &c3.jfrc2,  &c3.justar, &c3.jzel,   &c3.jtauw,  &c3.jcdrag, &c3.jmudl1, &c3.jmudl2,
          &c3.jnpla2, &c3.jturb2, &c3.jgamma, &c3.jaice2, &c3.jhice2, &c3.jhss2,  &c3.jtss2,
          &c3.jdss2,  &c3.jpbot,  &c3.jdsxb,  &c3.jdsxs,  &c3.jdsxw,  &c3.jdsxm,  &c3.jdsxv,
          &c3.jdsxt,  &c3.jdsxi,  &c3.jdsxl,  &c3.jgenr,  &c3.jgsxw,  &c3.jreds,  &c3.jrsxq,
          &c3.jrsxt,  &c3.jrsxb,  &c3.jrsxc,  &c3.jtran,  &c3.jtsxg,  &c3.jtsxt,  &c3.jtsxs,
          &c3.jrads}) {
        *j = column + 2;
        ++column;
    }
    c3.mcmvar = column + 1;

    c3.jmatd = 1;
    c3.jmatr = 2;
    c3.jmatl = 3;
    c3.jmatu = 4;
    c3.jmat5 = 5;
    c3.jmat6 = 6;
    c3.jdis0 = 7;
    c3.jdis1 = c3.jdis0 + model::Swcomm3::mdisp;
    c3.jgen0 = c3.jdis1 + model::Swcomm3::mdisp;
    c3.jgen1 = c3.jgen0 + model::Swcomm3::mgenr;
    c3.jred0 = c3.jgen1 + model::Swcomm3::mgenr;
    c3.jred1 = c3.jred0 + model::Swcomm3::mreds;
    c3.jtra0 = c3.jred1 + model::Swcomm3::mreds;
    c3.jtra1 = c3.jtra0 + model::Swcomm3::mtrnp;
    c3.jaold = c3.jtra1 + model::Swcomm3::mtrnp;
    c3.jlek1 = c3.jaold + 1;
    c3.mswmatr = c3.jlek1;
    c3.jabin = 1;
    c3.jablk = 2;
    c3.mlswmat = 2;

    c3.jpwnds = 1;
    c3.jpwndd = 2;
    c3.jpwcap = 3;
    c3.jpbtfr = 4;
    c3.jpwbrk = 5;
    c3.jp4s = 6;
    c3.jp4d = 7;
    c3.jptri = 8;
    c3.jpvegt = 9;
    c3.jpturb = 10;
    c3.jpmud = 11;
    c3.jpice = 13;
    c3.jpbrag = 14;
    c3.jpqcs = 15;
    c3.mtsvar = 15;
    c3.jpswel = 1;
}

// The processes of a sample, each as its command sets it: in every fifth
// sample the study's configuration; otherwise a wind formulation (GEN3
// KOMEN, JANSSEN or ST6, GEN1, GEN2, or none), bottom friction, breaking,
// triads and quadruplets each drawn, with the linear growth in some.
void draw_processes(model::Modules& m, int sample, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    const int formulation = sample % 5 == 0 ? 0 : pick(rng, 1, 6);
    if (formulation == 0) {
        // GEN3 WESTH, FRICTION JONSWAP, BREAKING CONSTANT and TRIAD.
        c3.iwind = 5;
        c3.iwcap = 7;
        c3.pwcap(1) = 5.E-5F;
        c3.ibot = 1;
        c3.isurf = 1;
        c3.itriad = 5;
        m.m_snl3.tcoll = true;
        c3.ptriad(1) = 4.4F;
        c3.ptriad(2) = 4.F / 3.F;
        c3.ptriad(10) = 4.F;
        return;
    }
    if (formulation == 1) {
        c3.iwind = 3;
        c3.iwcap = 1;
    } else if (formulation == 2) {
        c3.iwind = 4;
        c3.iwcap = 2;
        c3.pwcap(1) = c3.pwcap(3) * math::pow(c3.pwcap(2), c3.pwcap(9));
        c3.pwcap(10) = c3.pwcap(4);
        c3.pwtail(1) = 5.F;
        c3.pwtail(3) = c3.pwtail(1) + 1.F;
    } else if (formulation == 3) {
        c3.iwind = 8;
        c3.iwcap = 8;
        c3.idrag = 4;
        c3.a1sds = 4.75E-6F;
        c3.a2sds = 7.E-5F;
        c3.ardhuin = chance(rng, 0.5F);
        c3.rogers = !c3.ardhuin;
        c3.cdsv = 1.2F;
        c3.feswell = 0.007F;
    } else if (formulation == 4 || formulation == 5) {
        c3.igen = formulation - 3;
        c3.iwind = c3.igen;
        c3.iquad = 0;
        c3.iwcap = 0;
        c3.pwtail(1) = 5.F;
        c3.pwtail(3) = c3.pwtail(1) + 1.F;
    } else {
        c3.iwind = 0;
    }
    if (c3.iwind >= 3 && chance(rng, 0.3F)) {
        c3.pwind(31) = 0.0015F;
    }
    c3.ibot = pick(rng, 0, 3);
    if (c3.ibot == 3) {
        c3.pbot(4) = -0.08F;
    }
    // Without breaking (ISURF 0) SINTGRL passes FRABRE a KTETA that SWAN
    // leaves unset; the reference's -finit-local-zero makes it zero, as the
    // port does.
    c3.isurf = pick(rng, std::array{0, 1, 2, 3, 4});
    if (c3.isurf == 2) {
        c3.psurf(1) = 1.5F;
        c3.psurf(4) = 0.55F;
        c3.psurf(5) = 0.81F;
        c3.psurf(6) = 0.73F;
        c3.psurf(7) = 0.88F;
        c3.psurf(8) = 0.012F;
    } else if (c3.isurf == 3) {
        c3.psurf(4) = 0.76F;
        c3.psurf(5) = 0.29F;
    } else if (c3.isurf == 4) {
        c3.psurf(4) = 0.42F;
        c3.psurf(5) = 4.F;
    }
    c3.itriad = pick(rng, std::array{0, 1, 2, 5, 11});
    m.m_snl3.tcoll = c3.itriad != 5 || chance(rng, 0.5F);
    if (c3.itriad == 1) {
        c3.ptriad(2) = -1.F;
    } else if (c3.itriad == 2) {
        c3.ptriad(1) = 0.9F;
        c3.ptriad(8) = -1.F;
    } else if (c3.itriad == 5) {
        c3.ptriad(1) = 4.4F;
        c3.ptriad(2) = 4.F / 3.F;
    } else if (c3.itriad == 11) {
        c3.ptriad(1) = 0.05F;
        c3.ptriad(8) = 0.F;
    }
    if (c3.itriad > 0) {
        c3.ptriad(10) = c3.itriad == 2 || c3.itriad == 11 ? 2.F : 4.F;
    }
    if (c3.igen == 3 && chance(rng, 0.4F)) {
        c3.iquad = pick(rng, std::array{0, 1, 3, 4, 8});
    }
}

// The computational grid: MXC by MYC points, or a transect of MXC points,
// regular and possibly rotated or curvilinear, in metres or, on spherical
// coordinates, in degrees; KGRPNT with land in some samples, CROSS from the
// reference SWOBST for a wall that crosses the grid, and test points.
struct Grid {
    int mxc = 0;
    int myc = 0;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<int> kgrpnt;
    std::vector<int> cross;
    std::vector<int> xytst;

    [[nodiscard]] int point(int ix, int iy) const {
        return kgrpnt[static_cast<std::size_t>(ix - 1) +
                      (static_cast<std::size_t>(mxc) * static_cast<std::size_t>(iy - 1))];
    }
};

Grid draw_grid(model::Modules& m, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    Grid g;
    c3.oned = chance(rng, 0.15F);
    // Six points either way leave room for the stencil of the S&L scheme,
    // three points upwave and one downwave.
    g.mxc = 6;
    g.myc = c3.oned ? 1 : 6;
    c3.mxc = g.mxc;
    c3.myc = g.myc;
    c3.mcgrd = 1 + g.mxc * g.myc;
    c4.kspher = chance(rng, 0.2F) ? 1 : 0;
    c4.kreptx = !c3.oned && chance(rng, 0.15F) ? 1 : 0;
    m.swcomm2.optg = chance(rng, 0.3F) ? 3 : 1;
    m.swcomm2.ccurv = m.swcomm2.optg == 3;
    const float scale = c4.kspher > 0 ? 1.F / c4.lendeg : 1.F;
    c3.dx = uniform(rng, 20.F, 200.F) * scale;
    c3.dy = uniform(rng, 20.F, 200.F) * scale;
    c3.alpc = chance(rng, 0.5F) ? 0.F : uniform(rng, -c3.pi, c3.pi);
    c3.cospc = math::cos(c3.alpc);
    c3.sinpc = math::sin(c3.alpc);
    if (c4.kspher > 0) {
        m.swcomm2.yoffs = uniform(rng, -60.F, 60.F);
    }
    const std::size_t points = static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(g.myc);
    g.xcgrid.resize(points);
    g.ycgrid.resize(points);
    g.kgrpnt.resize(points);
    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            const std::size_t i =
                static_cast<std::size_t>(ix - 1) +
                (static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(iy - 1));
            float x = (static_cast<float>(ix - 1) * c3.dx) * c3.cospc -
                      (static_cast<float>(iy - 1) * c3.dy) * c3.sinpc;
            float y = (static_cast<float>(ix - 1) * c3.dx) * c3.sinpc +
                      (static_cast<float>(iy - 1) * c3.dy) * c3.cospc;
            if (m.swcomm2.optg == 3) {
                x = x + 0.2F * c3.dx * uniform(rng, -1.F, 1.F);
                y = y + 0.2F * c3.dy * uniform(rng, -1.F, 1.F);
            }
            g.xcgrid[i] = x;
            g.ycgrid[i] = y;
            g.kgrpnt[i] = static_cast<int>(i) + 2;
        }
    }
    return g;
}

// The sweep and its directions in x and y, and a point in the range SWCOMP
// sweeps.
struct Point {
    int swpdir = 1;
    int ksx = -1;
    int ksy = -1;
    int ix = 1;
    int iy = 1;
    int iter = 1;
    int it = 1;
};

// Land in some samples, at the point, a neighbour or elsewhere; a wall
// across the grid between two columns, with a constant transmission and a
// reflection, in others, whose crossings the reference SWOBST finds; and
// test points.
void finish_grid(model::Modules& m, std::mt19937& rng, const Point& p, Grid& g) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto land = [&](int ix, int iy) {
        if (ix >= 1 && ix <= g.mxc && iy >= 1 && iy <= g.myc) {
            g.kgrpnt[static_cast<std::size_t>(ix - 1) +
                     (static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(iy - 1))] = 1;
        }
    };
    const int where = pick(rng, 0, 9);
    if (where == 0) {
        land(p.ix, p.iy);
    } else if (where == 1) {
        land(p.ix + p.ksx, p.iy);
    } else if (where == 2) {
        land(p.ix, p.iy + p.ksy);
    } else if (where == 3) {
        land(p.ix - p.ksx, p.iy);
    } else if (where == 4) {
        land(pick(rng, 1, g.mxc), pick(rng, 1, g.myc));
    }

    auto& obstacles = m.m_obsta.fobstac;
    g.cross.assign(2 * static_cast<std::size_t>(c3.mcgrd), 0);
    c3.numobs = 0;
    if (chance(rng, 0.3F)) {
        model::Obstdat wall{};
        const float at =
            (static_cast<float>(pick(rng, 1, g.mxc - 1)) + uniform(rng, 0.2F, 0.8F)) * c3.dx;
        const float extent = (static_cast<float>(g.myc) + 1.F) * c3.dy;
        wall.ncrpts = 2;
        wall.xcrp.allocate({2});
        wall.ycrp.allocate({2});
        wall.xcrp(1) = at * c3.cospc + extent * c3.sinpc;
        wall.ycrp(1) = at * c3.sinpc - extent * c3.cospc;
        wall.xcrp(2) = at * c3.cospc - extent * c3.sinpc;
        wall.ycrp(2) = at * c3.sinpc + extent * c3.cospc;
        wall.trtype = 0;
        wall.trcoef(1) = uniform(rng, 0.F, 1.F);
        if (chance(rng, 0.5F)) {
            wall.rftyp1 = 1;
            wall.rfcoef(1) = uniform(rng, 0.F, 0.8F);
            wall.rfcoef(2) = 2.F;
            wall.rfcoef(3) = 0.3F;
            wall.rfcoef(4) = 0.4F;
            wall.rfcoef(5) = 2.F;
            wall.rfcoef(6) = 1.F;
        }
        obstacles.assign(1, wall);
        c3.numobs = 1;
        differential::store(m);
        swobst_(g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), g.cross.data());
        differential::load(m);
    }

    // Test points, in some samples at the point.
    const int nptst = pick(rng, 0, 2);
    c4.nptst = nptst;
    c4.nptsta = std::max(1, nptst);
    const int here = chance(rng, 0.5F) ? pick(rng, 1, std::max(1, nptst)) : 0;
    for (int ii = 1; ii <= nptst; ++ii) {
        g.xytst.push_back(ii == here ? p.ix : pick(rng, 1, g.mxc));
        g.xytst.push_back(ii == here ? p.iy : pick(rng, 1, g.myc));
    }
    g.xytst.push_back(0);
}

Point draw_point(const model::Modules& m, std::mt19937& rng) {
    const auto& c3 = m.swcomm3;
    const bool repeating = m.swcomm4.kreptx > 0;
    Point p;
    p.swpdir = pick(rng, 1, 4);
    p.ksx = p.swpdir == 1 || p.swpdir == 4 ? -1 : 1;
    p.ksy = p.swpdir <= 2 ? -1 : 1;
    const int first = repeating ? 1 : (p.ksx < 0 ? 2 : 1);
    const int last = repeating ? c3.mxc : (p.ksx < 0 ? c3.mxc : c3.mxc - 1);
    p.ix = pick(rng, first, last);
    if (c3.oned) {
        p.ksy = 0;
        p.iy = 1;
    } else {
        p.iy = p.ksy < 0 ? pick(rng, 2, c3.myc) : pick(rng, 1, c3.myc - 1);
    }
    p.iter = pick(rng, 1, 3);
    p.it = pick(rng, 1, 2);
    return p;
}

// What SWOMPU reads and changes, on one side, but for the logical arrays.
struct Arrays {
    std::map<std::string, std::vector<float>> reals;
    std::map<std::string, std::vector<int>> integers;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    float xis = 0.F;
    int inocnv = 0;

    float* r(const std::string& name) { return reals.at(name).data(); }
    int* i(const std::string& name) { return integers.at(name).data(); }
    [[nodiscard]] std::vector<float> scalars() const { return {snlc1, dal1, dal2, dal3, xis}; }
};

// The logical arrays, for both sides.
struct Logicals {
    physics_test::Logicals lswmat{kBins * 2};
    physics_test::Logicals groww{kBins};
    physics_test::Logicals anywnd{kDirections};
};

// One sample.
struct Case {
    Grid grid;
    Point point;
    Arrays a;
    Logicals l;
    std::vector<float> spcsig;
    std::vector<float> spcdir;
    std::vector<float> ac1;
};

// The fields over the grid in COMPDA: depths, from dry to 50 m, with dry
// points in some samples, of both time levels; currents; wind; and the
// other fields and output quantities with values of an earlier sweep.
void draw_fields(model::Modules& m, std::mt19937& rng, Case& c) {
    auto& c3 = m.swcomm3;
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> compda(mcgrd * static_cast<std::size_t>(c3.mcmvar));
    const auto column = [&](int j) {
        return compda.begin() +
               static_cast<std::ptrdiff_t>(mcgrd * static_cast<std::size_t>(j - 1));
    };
    for (std::size_t i = 0; i < compda.size(); ++i) {
        compda[i] = uniform(rng, 0.F, 1.F);
    }
    const float depth = log_uniform(rng, 0.5F, 50.F);
    const bool dry = chance(rng, 0.15F);
    for (std::size_t ip = 1; ip < mcgrd; ++ip) {
        const float d = depth * uniform(rng, 0.6F, 1.4F);
        column(c3.jdp2)[static_cast<std::ptrdiff_t>(ip)] = d;
        column(c3.jdp1)[static_cast<std::ptrdiff_t>(ip)] = d * uniform(rng, 0.9F, 1.1F);
        column(c3.jwlv2)[static_cast<std::ptrdiff_t>(ip)] = uniform(rng, -0.5F, 0.5F);
        column(c3.jbotlv)[static_cast<std::ptrdiff_t>(ip)] = -d;
        column(c3.jmudl1)[static_cast<std::ptrdiff_t>(ip)] = uniform(rng, 0.F, 0.5F);
        column(c3.jmudl2)[static_cast<std::ptrdiff_t>(ip)] = uniform(rng, 0.F, 0.5F);
    }
    if (dry) {
        const Point& p = c.point;
        const std::array<std::array<int, 2>, 3> near = {
            {{p.ix, p.iy}, {p.ix + p.ksx, p.iy}, {p.ix, p.iy + p.ksy}}};
        const std::array<int, 2> at = near.at(static_cast<std::size_t>(pick(rng, 0, 2)));
        const auto inside = [&](int ix, int iy) {
            return ix >= 1 && ix <= c3.mxc && iy >= 1 && iy <= c3.myc;
        };
        if (inside(at[0], at[1]) && c.grid.point(at[0], at[1]) > 1) {
            column(c3.jdp2)[c.grid.point(at[0], at[1]) - 1] = uniform(rng, 0.F, c3.depmin);
        }
    }
    // Point 1 stands for the points outside the grid.
    column(c3.jdp2)[0] = 0.F;
    column(c3.jdp1)[0] = 0.F;
    const float current = c3.icur == 1 ? 1.F : 0.F;
    const float wind = uniform(rng, 2.F, 25.F);
    const float direction = uniform(rng, -c3.pi, c3.pi);
    c3.u10 = wind;
    c3.wdip = direction;
    c3.wdic = direction;
    m.swcomm2.varwi = chance(rng, 0.5F);
    for (std::size_t ip = 0; ip < mcgrd; ++ip) {
        for (const int j : {c3.jvx1, c3.jvy1, c3.jvx2, c3.jvy2}) {
            column(j)[static_cast<std::ptrdiff_t>(ip)] = current * uniform(rng, -1.F, 1.F);
        }
        const float speed = wind * uniform(rng, 0.8F, 1.2F);
        const float angle = direction + uniform(rng, -0.3F, 0.3F);
        column(c3.jwx2)[static_cast<std::ptrdiff_t>(ip)] = speed * math::cos(angle);
        column(c3.jwy2)[static_cast<std::ptrdiff_t>(ip)] = speed * math::sin(angle);
    }
    c.a.reals["COMPDA"] = std::move(compda);
}

// SSFILL's spectral grid, the action densities of the present and the
// previous iteration or time step at every grid point, JONSWAP-like seas
// limited by the depth, and SWOMPU's work arrays with values of an earlier
// point.
void draw_spectra(model::Modules& m, std::mt19937& rng, Case& c) {
    const auto& c3 = m.swcomm3;
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const test::SpectralGrid grid = test::spectral_grid(m, kMdc, kMsc, 0.05F, 0.6F);
    c.spcsig = grid.spcsig;
    c.spcdir = grid.spcdir;
    const std::vector<float>& compda = c.a.reals.at("COMPDA");
    std::vector<float> ac2;
    for (std::size_t ip = 0; ip < mcgrd; ++ip) {
        const float d = std::max(compda[ip + mcgrd * static_cast<std::size_t>(c3.jdp2 - 1)], 0.1F);
        const float height = uniform(rng, 0.F, 1.F);
        const float hs = std::min(0.1F + 4.F * height * height, 0.6F * d);
        const std::vector<float> sea =
            test::jonswap(m, grid, hs, 0.07F + 0.15F * uniform(rng, 0.F, 1.F),
                          c3.pi2 * uniform(rng, 0.F, 1.F), 2.F + 8.F * uniform(rng, 0.F, 1.F), rng);
        ac2.insert(ac2.end(), sea.begin(), sea.end());
    }
    c.ac1 = ac2;
    for (float& value : c.ac1) {
        value = value * uniform(rng, 0.9F, 1.1F);
    }
    auto& genarr = m.m_genarr;
    genarr.ac2.allocate({kMdc, kMsc, c3.mcgrd});
    std::copy(ac2.begin(), ac2.end(), genarr.ac2.data());
    genarr.spcsig.allocate({kMsc});
    std::copy(grid.spcsig.begin(), grid.spcsig.end(), genarr.spcsig.data());
    c.a.reals["AC2"] = std::move(ac2);

    auto& sigpow = m.m_wcap.sigpow;
    sigpow.allocate({kMsc, 6});
    for (int is = 1; is <= kMsc; ++is) {
        const float sigma = grid.sigma(is);
        sigpow(is, 1) = sigma;
        sigpow(is, 2) = sigma * sigma;
        for (int j = 3; j <= 6; ++j) {
            sigpow(is, j) = sigma * sigpow(is, j - 1);
        }
    }

    Arrays& a = c.a;
    const auto stencil = kBins * kMicmax;
    for (const char* name : {"CAX", "CAY", "CAS", "CAD", "CAX1", "CAY1"}) {
        a.reals[name] = test::uniform(rng, stencil, -1.F, 1.F);
    }
    for (const char* name : {"CGO", "KWAVE", "DMW"}) {
        a.reals[name] = test::uniform(rng, kMsc * kMicmax, 0.F, 1.F);
    }
    a.reals["SWMATR"] =
        test::uniform(rng, kBins * static_cast<std::size_t>(c3.mswmatr), 0.F, 1.E-3F);
    a.reals["SWTSDA"] = test::uniform(
        rng,
        kBins * static_cast<std::size_t>(m.swcomm4.nptsta) * static_cast<std::size_t>(c3.mtsvar),
        -1.E-3F, 1.E-3F);
    a.reals["ALIMW"] = test::uniform(rng, kBins, 0.F, 1.E-3F);
    for (const char* name : {"MEMNL4", "MEMBRG", "MEMSINA", "MEMSINB"}) {
        a.reals[name] = test::uniform(rng, kBins * mcgrd, -1.E-4F, 1.E-4F);
    }
    if (c3.pwind(31) <= 0.F) {
        std::fill(a.reals["MEMSINA"].begin(), a.reals["MEMSINA"].end(), 0.F);
    }
    a.reals["OBREDF"] = test::uniform(rng, kBins * 2, 0.F, 1.F);
    a.reals["REFLSO"] = test::uniform(rng, kBins, -1.E-4F, 1.E-4F);
    a.reals["FBD"] = test::uniform(rng, kDirections * kBins, -1.F, 1.F);
    a.integers["IDCMIN"] = std::vector<int>(kMsc, 1);
    a.integers["IDCMAX"] = std::vector<int>(kMsc, kMdc);
    a.integers["ISCMIN"] = std::vector<int>(kMdc, 1);
    a.integers["ISCMAX"] = std::vector<int>(kMdc, kMsc);
    for (const char* name : {"ISLMIN", "NFLIM", "NRSCAL"}) {
        a.integers[name] = std::vector<int>(mcgrd);
        for (int& value : a.integers[name]) {
            value = pick(rng, 0, 9);
        }
    }
    for (std::size_t i = 0; i < kBins * 2; ++i) {
        c.l.lswmat.set(i, chance(rng, 0.5F));
    }
    for (std::size_t i = 0; i < kBins; ++i) {
        c.l.groww.set(i, i % 3 == 0);
    }
}

// What SWCOMP prepares before the sweeps: the triads' coefficients of the
// reference FAC3WW and the DIA's of the reference FAC4WW, with the work
// arrays of the quadruplets, and the arrays of the processes.
void prepare(model::Modules& m, std::mt19937& rng, Case& c) {
    auto& c3 = m.swcomm3;
    Arrays& a = c.a;
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    auto& s3 = m.m_snl3;
    s3.bphtmp.allocate({c3.mcgrd});
    int columns = 1;
    s3.msc4d = 1;
    if (c3.itriad > 0) {
        if (c3.itriad == 1 || c3.itriad == 11) {
            s3.msc4d = kMsc;
            s3.qtri1.allocate({0, 0});
            s3.qtri2.allocate({kMsc, c3.mcgrd, 2});
            columns = 2;
        } else if (c3.itriad == 2) {
            s3.msc4d = (kMsc * kMsc) + (kMsc * (kMsc - 1) / 2);
            s3.qtri1.allocate({s3.msc4d, 2});
            s3.qtri2.allocate({s3.msc4d, c3.mcgrd, 4});
            columns = 4;
        } else {
            s3.msc4d = s3.tcoll ? kMsc * (kMsc - 1) / 2 : kMsc * kMsc;
            s3.qtri1.allocate({s3.msc4d, 2});
            s3.qtri2.allocate({s3.msc4d, c3.mcgrd, 2});
            columns = 2;
        }
        differential::store(m);
        fac3ww_(&a.reals.at("COMPDA")[mcgrd * static_cast<std::size_t>(c3.jdp2 - 1)],
                c.spcsig.data());
        differential::load(m);
    }
    a.reals["QTL1"] = test::uniform(rng, static_cast<std::size_t>(s3.msc4d) * 2, 0.F, 1.F);
    a.reals["QTL2"] = test::uniform(
        rng, static_cast<std::size_t>(s3.msc4d) * static_cast<std::size_t>(columns), 0.F, 1.F);

    a.integers["WWINT"] = std::vector<int>(24);
    a.reals["WWAWG"] = std::vector<float>(8);
    a.reals["WWSWG"] = std::vector<float>(8);
    std::size_t work = 1;
    if (c3.iquad >= 1) {
        if (c3.iquad == 4) {
            c3.pquad(1) = m.m_snl4.lambda(m.m_snl4.mdia);
        }
        differential::store(m);
        fac4ww_(&a.xis, &a.snlc1, &a.dal1, &a.dal2, &a.dal3, c.spcsig.data(), a.i("WWINT"),
                a.r("WWAWG"), a.r("WWSWG"));
        differential::load(m);
        work = static_cast<std::size_t>(c3.msc4ma - c3.msc4mi + 1) *
               static_cast<std::size_t>(c3.mdc4ma - c3.mdc4mi + 1);
    } else {
        // SWCOMP leaves XIS undefined without quadruplets; SWIND4 reads it.
        a.xis = c.spcsig[1] / c.spcsig[0];
    }
    for (const char* name :
         {"UE", "SA1", "SA2", "DA1C", "DA1P", "DA1M", "DA2C", "DA2P", "DA2M", "SFNL", "DSNL"}) {
        a.reals[name] = test::uniform(rng, work, 0.F, 1.F);
    }
}

// The numerical options of the sample.
void draw_options(model::Modules& m, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c4.propsc = pick(rng, 1, 3);
    c3.nstatc = chance(rng, 0.3F) ? 1 : 0;
    m.swcomm2.icond = chance(rng, 0.2F) ? 4 : 0;
    m.swcomm2.dyndep = c3.nstatc == 1 && chance(rng, 0.3F);
    c3.icur = chance(rng, 0.4F) ? 1 : 0;
    c3.irefr = chance(rng, 0.8F) ? 1 : 0;
    c3.itfre = chance(rng, 0.8F) ? 1 : 0;
    c3.pnums(8) = static_cast<float>(pick(rng, 1, 3));
    c3.pnums(20) = chance(rng, 0.8F) ? 0.1F : 1000.F;
    c3.brescl = chance(rng, 0.8F);
    c3.ladds = chance(rng, 0.5F);
    c3.acupda = chance(rng, 0.9F);
}

void run_port(model::Modules& m, fortran::Io& io, Case& c, Arrays& a, Logicals& l) {
    const Point& p = c.point;
    float none = 0.F;
    std::complex<float> fft{};
    std::complex<double> fft8{};
    double work8 = 0.;
    swompu(m, io, p.swpdir, p.ksx, p.ksy, p.ix, p.iy, 0.F, 0.F, 0.F, a.snlc1, a.dal1, a.dal2,
           a.dal3, a.xis, a.r("SWTSDA"), a.inocnv, a.r("AC2"), a.r("COMPDA"), c.spcdir.data(),
           c.spcsig.data(), c.grid.xytst.data(), p.iter, a.r("CGO"), a.r("CAX"), a.r("CAY"),
           a.r("CAS"), a.r("CAD"), a.r("SWMATR"), l.lswmat.port(), a.r("KWAVE"), a.r("DMW"),
           a.r("ALIMW"), l.groww.port(), a.r("UE"), a.r("SA1"), a.r("SA2"), a.r("DA1C"),
           a.r("DA1P"), a.r("DA1M"), a.r("DA2C"), a.r("DA2P"), a.r("DA2M"), a.r("SFNL"),
           a.r("DSNL"), a.r("MEMNL4"), a.r("QTL1"), a.r("QTL2"), a.i("IDCMIN"), a.i("IDCMAX"),
           a.i("WWINT"), a.r("WWAWG"), a.r("WWSWG"), a.i("ISCMIN"), a.i("ISCMAX"), l.anywnd.port(),
           c.ac1.data(), p.it, c.grid.xcgrid.data(), c.grid.ycgrid.data(), c.grid.kgrpnt.data(),
           c.grid.cross.data(), a.r("OBREDF"), a.r("REFLSO"), a.r("FBD"), a.r("MEMBRG"), &none,
           &none, &fft, &fft, &fft8, &work8, &work8, &work8, &work8, &fft8, &work8, &work8, &none,
           &none, a.i("ISLMIN"), a.i("NFLIM"), a.i("NRSCAL"), a.r("MEMSINA"), a.r("MEMSINB"),
           a.r("CAX1"), a.r("CAY1"));
}

void run_reference(Case& c, Arrays& a, Logicals& l) {
    const Point& p = c.point;
    const float zero = 0.F;
    float none = 0.F;
    std::complex<float> fft{};
    std::complex<double> fft8{};
    double work8 = 0.;
    swompu_(&p.swpdir, &p.ksx, &p.ksy, &p.ix, &p.iy, &zero, &zero, &zero, &a.snlc1, &a.dal1,
            &a.dal2, &a.dal3, &a.xis, a.r("SWTSDA"), &a.inocnv, a.r("AC2"), a.r("COMPDA"),
            c.spcdir.data(), c.spcsig.data(), c.grid.xytst.data(), &p.iter, a.r("CGO"), a.r("CAX"),
            a.r("CAY"), a.r("CAS"), a.r("CAD"), a.r("SWMATR"), l.lswmat.reference(), a.r("KWAVE"),
            a.r("DMW"), a.r("ALIMW"), l.groww.reference(), a.r("UE"), a.r("SA1"), a.r("SA2"),
            a.r("DA1C"), a.r("DA1P"), a.r("DA1M"), a.r("DA2C"), a.r("DA2P"), a.r("DA2M"),
            a.r("SFNL"), a.r("DSNL"), a.r("MEMNL4"), a.r("QTL1"), a.r("QTL2"), a.i("IDCMIN"),
            a.i("IDCMAX"), a.i("WWINT"), a.r("WWAWG"), a.r("WWSWG"), a.i("ISCMIN"), a.i("ISCMAX"),
            l.anywnd.reference(), c.ac1.data(), &p.it, c.grid.xcgrid.data(), c.grid.ycgrid.data(),
            c.grid.kgrpnt.data(), c.grid.cross.data(), a.r("OBREDF"), a.r("REFLSO"), a.r("FBD"),
            a.r("MEMBRG"), &none, &none, &fft, &fft, &fft8, &work8, &work8, &work8, &work8, &fft8,
            &work8, &work8, &none, &none, a.i("ISLMIN"), a.i("NFLIM"), a.i("NRSCAL"),
            a.r("MEMSINA"), a.r("MEMSINB"), a.r("CAX1"), a.r("CAY1"));
}

// A sample: the modules, the grid, the point, the processes and options,
// and every array SWOMPU reads or changes.
void draw(model::Modules& m, std::mt19937& rng, int sample, Case& c) {
    test::spectral_grid(m, kMdc, kMsc, 0.05F, 0.6F);
    swinit(m);
    layout(m);
    m.ocpcomm4.printf = kUnit;
    m.ocpcomm4.prtest = kUnit;
    m.ocpcomm4.screen = kUnit;
    m.ocpcomm4.itrace = 1000000;
    m.ocpcomm4.maxerr = 4;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    draw_processes(m, sample, rng);
    draw_options(m, rng);
    c.grid = draw_grid(m, rng);
    c.point = draw_point(m, rng);
    finish_grid(m, rng, c.point, c.grid);
    draw_fields(m, rng, c);
    draw_spectra(m, rng, c);
    prepare(m, rng, c);
}

std::string describe(const model::Modules& m, const Case& c, int sample) {
    const auto& c3 = m.swcomm3;
    const Point& p = c.point;
    std::ostringstream s;
    s << "sample " << sample << ": SWPDIR " << p.swpdir << ", IX " << p.ix << ", IY " << p.iy
      << ", ITER " << p.iter << ", IT " << p.it << ", MXC " << c3.mxc << ", MYC " << c3.myc
      << ", ONED " << c3.oned << ", OPTG " << m.swcomm2.optg << ", KSPHER " << m.swcomm4.kspher
      << ", KREPTX " << m.swcomm4.kreptx << ", PROPSC " << m.swcomm4.propsc << ", NUMOBS "
      << c3.numobs << ", NSTATC " << c3.nstatc << ", ICOND " << m.swcomm2.icond << ", ICUR "
      << c3.icur << ", IREFR " << c3.irefr << ", ITFRE " << c3.itfre << ", PNUMS(8) " << c3.pnums(8)
      << ", IGEN " << c3.igen << ", IWIND " << c3.iwind << ", IWCAP " << c3.iwcap << ", IQUAD "
      << c3.iquad << ", ITRIAD " << c3.itriad << ", ISURF " << c3.isurf << ", IBOT " << c3.ibot
      << ", ITEST " << m.ocpcomm4.itest << ", NPTST " << m.swcomm4.nptst;
    return s.str();
}

// Whether SWOMPU, which has run, went past the checks of the point and its
// stencil.
bool computed(const model::Modules& m, const Case& c) {
    const auto& c3 = m.swcomm3;
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const int kc = c3.kcgrd(1);
    return kc > 1 &&
           c.a.reals.at("COMPDA")[static_cast<std::size_t>(kc - 1) +
                                  mcgrd * static_cast<std::size_t>(c3.jdp2 - 1)] > c3.depmin &&
           c3.kcgrd(2) > 1 && (c3.oned || c3.kcgrd(3) > 1);
}

// SWMATR as a run leaves it between points: zero in the slots of SOURCE's
// coefficients that no process of the computation writes.
void clear_unwritten_slots(const model::Modules& m, std::vector<float>& swmatr) {
    const auto& c3 = m.swcomm3;
    const SourceSlots slots = source_slots(c3, m.swcomm2);
    const auto clear = [&](int plane, unsigned mask, int count) {
        for (int k = 1; k <= count; ++k) {
            if (((mask >> (k - 1)) & 1U) == 0U) {
                const auto first = kBins * static_cast<std::size_t>(plane + k - 2);
                std::fill_n(swmatr.begin() + static_cast<std::ptrdiff_t>(first), kBins, 0.F);
            }
        }
    };
    clear(c3.jdis0, slots.dissc0, model::Swcomm3::mdisp);
    clear(c3.jdis1, slots.dissc1, model::Swcomm3::mdisp);
    clear(c3.jgen0, slots.genc0, model::Swcomm3::mgenr);
    clear(c3.jgen1, slots.genc1, model::Swcomm3::mgenr);
    clear(c3.jred0, slots.redc0, model::Swcomm3::mreds);
    clear(c3.jred1, slots.redc1, model::Swcomm3::mreds);
}

// Runs the port and the reference from the same state, and expects the same
// arrays, modules and output.
void expect_same(model::Modules& m, differential::PrintUnit& print, Case& c,
                 const std::string& where) {
    clear_unwritten_slots(m, c.a.reals.at("SWMATR"));
    Arrays reference = c.a;
    differential::store(m);
    run_port(m, print.io(), c, c.a, c.l);
    run_reference(c, reference, c.l);
    model::Modules after{};
    differential::load(after);

    for (const auto& [name, values] : c.a.reals) {
        EXPECT_EQ(differential::mismatches<float>(values, reference.reals.at(name)), "")
            << name << ", " << where;
    }
    for (const auto& [name, values] : c.a.integers) {
        EXPECT_EQ(differential::mismatches<int>(values, reference.integers.at(name)), "")
            << name << ", " << where;
    }
    EXPECT_EQ(differential::mismatches<float>(c.a.scalars(), reference.scalars()), "")
        << "SNLC1, DAL1, DAL2, DAL3, XIS, " << where;
    EXPECT_EQ(c.a.inocnv, reference.inocnv) << "INOCNV, " << where;
    for (physics_test::Logicals* logical : {&c.l.lswmat, &c.l.groww, &c.l.anywnd}) {
        EXPECT_EQ(
            differential::mismatches<int>(logical->port_values(), logical->reference_values()), "")
            << "LSWMAT, GROWW or ANYWND, " << where;
    }
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences.front()) << ", " << where;
    const auto [port, ref] = print.appended();
    EXPECT_EQ(port, ref) << where;
}

TEST(Swompu, MatchesReference) {
    differential::PrintUnit print(kUnit, "swompu_test", "matches");
    std::mt19937 rng(2485);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::map<std::string, int> coverage;
    for (int sample = 0; sample < kSamples; ++sample) {
        model::Modules m{};
        Case c;
        draw(m, rng, sample, c);
        m.ocpcomm4.itest = pick(rng, 0, 1);
        m.ocpcomm4.ltrace = chance(rng, 0.5F);
        expect_same(m, print, c, describe(m, c, sample));
        const auto& c3 = m.swcomm3;
        ++coverage["PROPSL " + std::to_string(m.swcomm4.propsl)];
        ++coverage[computed(m, c) ? "computed" : "returned"];
        ++coverage["IWIND " + std::to_string(c3.iwind)];
        ++coverage["ITRIAD " + std::to_string(c3.itriad)];
        ++coverage["IQUAD " + std::to_string(c3.iquad)];
        ++coverage["ISURF " + std::to_string(c3.isurf)];
        if (c3.isurf == 0 && c3.pnums(20) < 100.F) {
            ++coverage["ISURF 0 with the limiter"];
        }
        ++coverage["PNUMS(8) " + std::to_string(static_cast<int>(c3.pnums(8)))];
        ++coverage["obstacles " + std::to_string(c3.numobs)];
        ++coverage["spherical " + std::to_string(m.swcomm4.kspher)];
        ++coverage["repeating " + std::to_string(m.swcomm4.kreptx)];
        ++coverage["ONED " + std::to_string(static_cast<int>(c3.oned))];
        ++coverage["test point " + std::to_string(static_cast<int>(m.swcomm4.testfl))];
    }
    for (const auto& [name, n] : std::vector<std::pair<std::string, int>>{
             {"PROPSL 0", 10},    {"PROPSL 1", 40},    {"PROPSL 2", 10},
             {"PROPSL 3", 10},    {"computed", 250},   {"returned", 20},
             {"IWIND 0", 20},     {"IWIND 1", 20},     {"IWIND 2", 20},
             {"IWIND 3", 20},     {"IWIND 4", 20},     {"IWIND 5", 80},
             {"IWIND 8", 20},     {"ITRIAD 1", 30},    {"ITRIAD 2", 30},
             {"ITRIAD 5", 80},    {"ITRIAD 11", 30},   {"IQUAD 0", 60},
             {"IQUAD 1", 8},      {"IQUAD 3", 8},      {"IQUAD 4", 8},
             {"IQUAD 8", 8},      {"ISURF 0", 40},     {"ISURF 0 with the limiter", 30},
             {"PNUMS(8) 1", 80},  {"PNUMS(8) 2", 80},  {"PNUMS(8) 3", 80},
             {"obstacles 1", 80}, {"spherical 1", 50}, {"repeating 1", 30},
             {"ONED 1", 30},      {"test point 1", 60}}) {
        EXPECT_GE(coverage[name], n) << name;
    }
}

// SWOMPU's test output, with that of its callees, at ITEST up to 220 and at
// test points.
TEST(Swompu, TestOutputMatchesReference) {
    differential::PrintUnit print(kUnit, "swompu_test", "output");
    std::mt19937 rng(3841);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int sample = 0; sample < kPrintSamples; ++sample) {
        model::Modules m{};
        Case c;
        draw(m, rng, sample, c);
        // The point is a test point.
        auto& c4 = m.swcomm4;
        c4.nptst = 1;
        c4.nptsta = 1;
        c.grid.xytst = {c.point.ix, c.point.iy, 0};
        c.a.reals["SWTSDA"].resize(kBins * static_cast<std::size_t>(m.swcomm3.mtsvar));
        m.ocpcomm4.itest = pick(rng, std::array{10, 30, 70, 90, 120, 180, 220});
        // Some callees' test output holds values SWAN leaves undefined: from
        // ITEST 30 SWIND4's ZARG and ZLOG, from 60 WNDPAR's ETOTW and EDML, and
        // from 80 SWIND3's PLWNDS outside its directions, which those samples
        // do without wind; and from 40 BRKPAR's slope and mean direction but
        // for ISURF 2.
        auto& c3 = m.swcomm3;
        const int itest = m.ocpcomm4.itest;
        if ((c3.iwind == 4 && itest >= 30) || ((c3.iwind == 1 || c3.iwind == 2) && itest >= 60) ||
            (c3.iwind == 3 && itest >= 80)) {
            c3.iwind = 0;
        }
        if (itest >= 40 && c3.isurf != 2) {
            c3.isurf = 2;
            c3.psurf(1) = 1.5F;
            c3.psurf(4) = 0.55F;
            c3.psurf(5) = 0.81F;
            c3.psurf(6) = 0.73F;
            c3.psurf(7) = 0.88F;
            c3.psurf(8) = 0.012F;
        }
        m.ocpcomm4.ltrace = chance(rng, 0.5F);
        expect_same(m, print, c, describe(m, c, sample));
    }
}

// SWOMPU's update without refraction or a frequency shift divides by the
// diagonal, which it keeps 1.E-20 at least in size. A bin's diagonal is zero
// where the current at the point stops it and no process damps it, in a
// stationary computation: SPROXY's velocities, CGO times the direction's
// cosine and sine plus the current, are zero, and SWPSEL puts the bin in
// every sweep. CGO is KSCIP1's at the point's depth, as SWAPAR computes it.
TEST(Swompu, KeepsTheDiagonalOfAStoppedBinFromZero) {
    differential::PrintUnit print(kUnit, "swompu_test", "stopped");
    std::mt19937 rng(6173);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    // The bin of ID 5 and IS 8, by index from 0.
    constexpr std::size_t id = 4;
    constexpr std::size_t is = 7;
    constexpr std::size_t bin = id + (kDirections * is);
    int stopped = 0;
    for (int sample = 0; sample < 60; ++sample) {
        model::Modules m{};
        Case c;
        draw(m, rng, sample, c);
        auto& c3 = m.swcomm3;
        c3.igen = 3;
        c3.iwind = 0;
        c3.iwcap = 0;
        c3.iquad = 0;
        c3.itriad = 0;
        c3.isurf = 0;
        c3.ibot = 0;
        c3.irefr = 0;
        c3.itfre = 0;
        c3.icur = 1;
        c3.nstatc = 0;
        m.swcomm2.dyndep = false;
        // The schemes of a stationary computation, BSBT and SORDUP.
        m.swcomm4.propsc = 1 + (sample % 2);
        // KSCIP1 traces too.
        m.ocpcomm4.itest = 0;
        m.ocpcomm4.ltrace = false;
        // The matrix as an earlier point leaves it: SWOMPU zeroes the
        // diagonal and the right-hand side after its update, and without
        // refraction or a frequency shift nothing writes the other bands.
        std::vector<float>& swmatr = c.a.reals.at("SWMATR");
        for (const int plane : {c3.jmatd, c3.jmatr, c3.jmatl, c3.jmatu, c3.jmat5, c3.jmat6}) {
            std::fill_n(swmatr.begin() + static_cast<std::ptrdiff_t>(
                                             kBins * static_cast<std::size_t>(plane - 1)),
                        kBins, 0.F);
        }
        const int k = c.grid.point(c.point.ix, c.point.iy);
        std::vector<float>& compda = c.a.reals.at("COMPDA");
        const auto at = [&](int j) -> float& {
            return compda[static_cast<std::size_t>(k - 1) +
                          (static_cast<std::size_t>(c3.mcgrd) * static_cast<std::size_t>(j - 1))];
        };
        const float depth = at(c3.jdp2);
        if (k > 1 && depth > c3.depmin) {
            std::vector<float> kwave(kMsc);
            std::vector<float> cgo(kMsc);
            std::vector<float> n(kMsc);
            std::vector<float> nd(kMsc);
            const int msc = kMsc;
            differential::store(m);
            kscip1_(&msc, c.spcsig.data(), &depth, kwave.data(), cgo.data(), n.data(), nd.data());
            at(c3.jvx2) = -(cgo[is] * c.spcdir[id + kDirections]);
            at(c3.jvy2) = -(cgo[is] * c.spcdir[id + (2 * kDirections)]);
        }
        expect_same(m, print, c, describe(m, c, sample));
        if (computed(m, c) && c.a.reals.at("CAX")[bin] == 0.F && c.a.reals.at("CAY")[bin] == 0.F) {
            ++stopped;
        }
    }
    EXPECT_GE(stopped, 30);
}

}  // namespace
}  // namespace barracuda::swan
