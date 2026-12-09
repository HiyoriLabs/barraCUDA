// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanTranspAc against the reference, at random vertices of random
// unstructured grids, through one of their cells, with the stencil that
// SwanCompUnstruc makes there and the bins that the reference's SwanSweepSel
// selects: every combination of the garden-sprinkler correction,
// refraction, a depth that changes in time, a current, frequency shifting
// and its scheme (none, implicit or explicit), in stationary and
// nonstationary runs that take the old action density from AC2 (ITERMX 1)
// or from AC1, on a full circle and on a sector, on Cartesian and spherical
// coordinates, with and without obstacles; garbage in the matrix, the
// right-hand side, the leak and the transports, which SwanTranspAc clears,
// and in ANYBLK, which only the explicit scheme sets; and the test output of
// the schemes it calls, and the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swantranspac.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swantranspac_(float* amat, float* rhs, float* leakcf, const float* ac2, const float* ac1,
                   const float* cgo, const float* cax, const float* cay, const float* cad,
                   const float* cas, const int* anybin, const float* rdx, const float* rdy,
                   const float* spcsig, const float* spcdir, const float* obredf, const int* idcmin,
                   const int* idcmax, const int* iscmin, const int* iscmax, const int* iddlow,
                   const int* iddtop, const int* isslow, const int* isstop, int* anyblk,
                   float* trac0, float* trac1);
void swansweepsel_(int* idcmin, int* idcmax, int* anybin, int* iscmin, int* iscmax, int* iddlow,
                   int* iddtop, int* idtot, int* isslow, int* isstop, int* istot, const float* cax,
                   const float* cay, const float* rdx, const float* rdy, const float* spcsig);
}

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;
using G = model::SwanGridobjects;

constexpr float pi = std::numbers::pi_v<float>;
constexpr float degree = pi / 180.F;
// SwanCompUnstruc's stencil: the vertex and its two upwave vertices.
constexpr int icmax = 3;
constexpr int mtrnp = model::Swcomm3::mtrnp;
// The combinations of options, which options() numbers.
constexpr int combinations = 96;

// A grid, and the spectral space and settings of a run on it.
struct Setting {
    meshes::Spec spec{};
    int mdc = 24;
    int msc = 20;
    bool fulcir = true;
    // The first direction and the width of the directions (degrees).
    float dir1 = 0.F;
    float width = 360.F;
    int kspher = 0;
    // The latitude of the grid's origin, on spherical coordinates (degrees).
    float yoffs = 0.F;
    bool testfl = false;
    int itest = 0;
    int itrace = 0;
    // Each combination of options this many times, or only every every-th
    // combination.
    int repeats = 1;
    int every = 1;
};

// What SwanTranspAc sets or keeps.
struct Result {
    std::vector<float> amat{};  // (mdc, msc, 5)
    std::vector<float> rhs{};  // (mdc, msc)
    std::vector<float> leakcf{};  // (mdc, msc)
    std::vector<float> trac0{};  // (mdc, msc, mtrnp)
    std::vector<float> trac1{};
    std::vector<int> anyblk{};  // (mdc, msc), 0 or 1
};

// A call at one vertex through one of its cells.
struct Trial {
    // The options.
    float wavage = 0.F;
    int irefr = 0;
    bool dyndep = false;
    int icur = 0;
    int itfre = 0;
    float pnums8 = 0.F;
    int nstatc = 0;
    int itermx = 1;
    // The stencil, VS(1:3), and its geometry.
    std::array<int, 3> vs{};
    std::array<float, 3> coslat{};
    std::array<float, 2> rdx{};
    std::array<float, 2> rdy{};
    // The velocities.
    std::vector<float> cax{};  // (mdc, msc, icmax)
    std::vector<float> cay{};
    std::vector<float> cad{};  // (mdc, msc)
    std::vector<float> cas{};
    std::vector<float> cgo{};  // (msc, icmax)
    std::vector<float> obredf{};  // (mdc, msc, 2)
    // The bins of the sweep, from the reference's SwanSweepSel.
    std::vector<int> anybin{};
    std::vector<int> idcmin{};
    std::vector<int> idcmax{};
    std::vector<int> iscmin{};
    std::vector<int> iscmax{};
    int iddlow = 0;
    int iddtop = 0;
    int isslow = 0;
    int isstop = 0;
    // The arrays before the call.
    Result start{};
};

// The spectral space and the fields of a run.
struct Spectral {
    std::vector<float> spcsig{};  // (msc)
    std::vector<float> spcdir{};  // (mdc, 6)
    std::vector<float> ac2{};  // (mdc, msc, nverts)
    std::vector<float> ac1{};
    std::vector<float> depth{};  // (nverts)
    std::vector<float> ux{};
    std::vector<float> uy{};
};

// A LOGICAL array for the port, from the reference's 0 and 1.
std::unique_ptr<bool[]> logicals(const std::vector<int>& values) {
    auto out = std::make_unique<bool[]>(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = values[i] != 0;
    }
    return out;
}

// A JONSWAP spectrum's shape at sig, peaked at sigp, with a cos^2 spread
// about dir, as action density.
float jonswap(float sig, float sigp, float theta, float dir) {
    const auto s = static_cast<double>(sig);
    const auto p = static_cast<double>(sigp);
    const double width = s <= p ? 0.07 : 0.09;
    const double r = std::exp(-((s - p) * (s - p)) / (2. * width * width * p * p));
    const double shape =
        std::pow(s / p, -5.) * std::exp(-1.25 * std::pow(p / s, 4.)) * std::pow(3.3, r);
    const double spread =
        std::max(0., std::cos(static_cast<double>(theta) - static_cast<double>(dir)));
    return static_cast<float>((shape * spread * spread) / s);
}

// The group velocities at the frequencies sig in water d deep.
std::vector<float> group_velocities(const std::vector<float>& sig, float d) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;
    std::vector<float> k(sig.size());
    std::vector<float> cg(sig.size());
    std::vector<float> n(sig.size());
    std::vector<float> dnd(sig.size());
    kscip1(m, io, static_cast<int>(sig.size()), sig.data(), d, k.data(), cg.data(), n.data(),
           dnd.data());
    return cg;
}

// The module variables of the run, which SwanCompUnstruc and the commands
// before it set.
void set_modules(model::Modules& m, const Setting& st) {
    auto& c3 = m.swcomm3;
    c3.mdc = st.mdc;
    c3.msc = st.msc;
    c3.icmax = icmax;
    c3.mcgrd = m.swangriddata.nverts;
    c3.fulcir = st.fulcir;
    c3.ddir = (st.width * degree) / static_cast<float>(st.mdc);
    m.swcomm2.rdtim = 1. / 600.;
    m.swcomm2.yoffs = st.yoffs;
    m.swcomm4.kspher = st.kspher;
    m.swcomm4.testfl = st.testfl;
    m.ocpcomm4.itest = st.itest;
}

// The module variables of a trial, as SwanCompUnstruc has them at the call.
void apply(model::Modules& m, const Trial& t) {
    auto& c3 = m.swcomm3;
    c3.icur = t.icur;
    c3.irefr = t.irefr;
    c3.itfre = t.itfre;
    c3.pnums(8) = t.pnums8;
    c3.nstatc = t.nstatc;
    c3.itermx = t.itermx;
    for (int ic = 1; ic <= model::Swcomm3::micmax; ++ic) {
        const int vertex = ic <= 3 ? t.vs.at(static_cast<std::size_t>(ic - 1)) : 0;
        m.swancompdata.vs(ic) = vertex;
        c3.kcgrd(ic) = vertex;
    }
    for (int ic = 1; ic <= 3; ++ic) {
        c3.coslat(ic) = t.coslat.at(static_cast<std::size_t>(ic - 1));
    }
    m.swcomm2.dyndep = t.dyndep;
    m.swcomm4.wavage = t.wavage;
}

// Frequencies on SWAN's logarithmic grid from 0.04 to 1 Hz and the run's
// directions; at each vertex a noisy JONSWAP spectrum whose size and mean
// direction change across the grid, and the last time step's near it; the
// depth, 4 to 44 m, and a current of 1.5 m/s that turns across the grid.
Spectral spectral(const Setting& st, const model::Modules& m, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto& g = m.swangriddata;
    const auto ns = static_cast<std::size_t>(st.msc);
    const auto ndir = static_cast<std::size_t>(st.mdc);
    const auto nv = static_cast<std::size_t>(g.nverts);
    Spectral sp;
    sp.spcsig.resize(ns);
    const float frintf = math::log(1.F / 0.04F) / static_cast<float>(st.msc - 1);
    for (std::size_t is = 0; is < ns; ++is) {
        sp.spcsig[is] = ((2.F * pi) * 0.04F) * math::exp(frintf * static_cast<float>(is));
    }
    sp.spcdir.assign(ndir * 6, 0.F);
    for (std::size_t id = 0; id < ndir; ++id) {
        const float theta = (st.dir1 * degree) + ((static_cast<float>(id) + 0.5F) * m.swcomm3.ddir);
        const float cs = math::cos(theta);
        const float sn = math::sin(theta);
        sp.spcdir[id] = theta;
        sp.spcdir[id + ndir] = cs;
        sp.spcdir[id + (2 * ndir)] = sn;
        sp.spcdir[id + (3 * ndir)] = cs * cs;
        sp.spcdir[id + (4 * ndir)] = cs * sn;
        sp.spcdir[id + (5 * ndir)] = sn * sn;
    }

    float xmin = g.xcugrd(1);
    float xmax = xmin;
    float ymin = g.ycugrd(1);
    float ymax = ymin;
    for (int i = 1; i <= g.nverts; ++i) {
        xmin = std::min(xmin, g.xcugrd(i));
        xmax = std::max(xmax, g.xcugrd(i));
        ymin = std::min(ymin, g.ycugrd(i));
        ymax = std::max(ymax, g.ycugrd(i));
    }
    const float sigp = (2.F * pi) / (5.F + (6.F * unit(rng)));
    const std::size_t n = ndir * ns;
    sp.ac2.assign(n * nv, 0.F);
    sp.ac1.assign(n * nv, 0.F);
    sp.depth.resize(nv);
    sp.ux.resize(nv);
    sp.uy.resize(nv);
    for (std::size_t v = 0; v < nv; ++v) {
        const int i = static_cast<int>(v) + 1;
        const float fx = (g.xcugrd(i) - xmin) / (xmax - xmin);
        const float fy = (g.ycugrd(i) - ymin) / (ymax - ymin);
        const float size = 0.2F + fx + (0.5F * fy);
        const float dir = (st.dir1 * degree) + ((st.width * degree) * (0.3F + (0.4F * fx)));
        for (std::size_t is = 0; is < ns; ++is) {
            for (std::size_t id = 0; id < ndir; ++id) {
                const std::size_t at = id + (ndir * is) + (n * v);
                const float noise = 0.9F + (0.2F * unit(rng));
                sp.ac2[at] = (size * jonswap(sp.spcsig[is], sigp, sp.spcdir[id], dir)) * noise;
                const float change = 0.9F + (0.2F * unit(rng));
                sp.ac1[at] = sp.ac2[at] * change;
            }
        }
        sp.depth[v] = 4.F + (30.F * fx) + (10.F * fy);
        const float phi = (2.F * pi) * (fx + (0.5F * fy));
        sp.ux[v] = 1.5F * math::cos(phi);
        sp.uy[v] = 1.5F * math::sin(phi);
    }
    return sp;
}

// The options of combination k: in turn the scheme in frequency space,
// frequency shifting, the depth changing in time and the current,
// refraction and the garden-sprinkler correction; and stationary or not.
void options(Trial& t, int k) {
    const std::array<float, 3> schemes{0.F, 1.F, 2.F};
    t.pnums8 = schemes.at(static_cast<std::size_t>(k % 3));
    t.itfre = (k / 3) % 2;
    const int flow = (k / 6) % 4;
    t.dyndep = flow % 2 == 1;
    t.icur = flow / 2;
    t.irefr = (k / 24) % 2;
    t.wavage = (k / 48) % 2 == 0 ? 0.F : 43200.F;
    t.nstatc = (k / 5) % 2;
    t.itermx = 1 + ((k / 10) % 2);
}

// A random vertex, one of its cells and the stencil SwanCompUnstruc makes of
// them: the vertex and the cell's other two vertices, upwave; the
// contravariant base at the vertex, scaled on spherical coordinates; the
// velocities at the three vertices; and obstacles, sometimes.
void stencil(Trial& t, const Setting& st, const model::Modules& m, const Spectral& sp,
             std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const int ivert = std::uniform_int_distribution<int>(1, m.swangriddata.nverts)(rng);
    const int jc = std::uniform_int_distribution<int>(1, vert(ivert).noc)(rng);
    const int icell = vert(ivert).cell(jc).atti(G::cellid);
    const std::array<int, 3> v{cell(icell).atti(G::cellv1), cell(icell).atti(G::cellv2),
                               cell(icell).atti(G::cellv3)};
    std::size_t k = 0;
    while (v.at(k) != ivert) {
        ++k;
    }
    t.vs = {ivert, v.at((k + 1) % 3), v.at((k + 2) % 3)};
    const model::Geomtype& geom = cell(icell).geom(static_cast<int>(k) + 1);
    t.rdx = {geom.rdx1, geom.rdx2};
    t.rdy = {geom.rdy1, geom.rdy2};
    t.coslat = {1.F, 1.F, 1.F};
    if (st.kspher > 0) {
        for (std::size_t ic = 0; ic < 3; ++ic) {
            const float lat = vert(t.vs.at(ic)).attr(G::verty) + m.swcomm2.yoffs;
            t.coslat.at(ic) = math::cos(m.swcomm3.degrad * lat);
        }
        for (std::size_t j = 0; j < 2; ++j) {
            t.rdx.at(j) = t.rdx.at(j) / (t.coslat[0] * m.swcomm4.lendeg);
            t.rdy.at(j) = t.rdy.at(j) / m.swcomm4.lendeg;
        }
    }

    const auto ns = static_cast<std::size_t>(st.msc);
    const auto ndir = static_cast<std::size_t>(st.mdc);
    const std::size_t n = ns * ndir;
    t.cax.assign(n * icmax, 0.F);
    t.cay.assign(n * icmax, 0.F);
    t.cgo.assign(ns * icmax, 0.F);
    for (std::size_t ic = 0; ic < static_cast<std::size_t>(icmax); ++ic) {
        const auto vertex = static_cast<std::size_t>(t.vs.at(ic) - 1);
        const float ux = t.icur == 0 ? 0.F : sp.ux[vertex];
        const float uy = t.icur == 0 ? 0.F : sp.uy[vertex];
        const std::vector<float> cg = group_velocities(sp.spcsig, sp.depth[vertex]);
        for (std::size_t is = 0; is < ns; ++is) {
            t.cgo[is + (ns * ic)] = cg[is];
            for (std::size_t id = 0; id < ndir; ++id) {
                const std::size_t at = id + (ndir * is) + (n * ic);
                t.cax[at] = (cg[is] * sp.spcdir[id + ndir]) + ux;
                t.cay[at] = (cg[is] * sp.spcdir[id + (2 * ndir)]) + uy;
            }
        }
    }
    // Refraction up to 0.05 rad/s, and frequency shifts whose CFL numbers
    // spread about PNUMS(19).
    t.cad.resize(n);
    t.cas.resize(n);
    for (float& x : t.cad) {
        x = 0.1F * (unit(rng) - 0.5F);
    }
    for (float& x : t.cas) {
        x = 0.02F * (unit(rng) - 0.5F);
    }
    // An obstacle in two trials of five, whose transmission varies from bin
    // to bin, between none and all.
    t.obredf.assign(n * 2, 1.F);
    if (unit(rng) < 0.4F) {
        for (float& f : t.obredf) {
            const float u = unit(rng);
            f = u < 0.2F ? 0.F : (u < 0.4F ? 1.F : unit(rng));
        }
    }
}

// The bins the reference's SwanSweepSel selects for the trial, with the
// module variables of the trial stored; returns IDTOT.
int select_bins(Trial& t, const Setting& st, const Spectral& sp) {
    const auto ns = static_cast<std::size_t>(st.msc);
    const auto ndir = static_cast<std::size_t>(st.mdc);
    t.anybin.assign(ns * ndir, 0);
    t.idcmin.assign(ns, 0);
    t.idcmax.assign(ns, 0);
    t.iscmin.assign(ndir, 0);
    t.iscmax.assign(ndir, 0);
    int idtot = 0;
    int istot = 0;
    swansweepsel_(t.idcmin.data(), t.idcmax.data(), t.anybin.data(), t.iscmin.data(),
                  t.iscmax.data(), &t.iddlow, &t.iddtop, &idtot, &t.isslow, &t.isstop, &istot,
                  t.cax.data(), t.cay.data(), t.rdx.data(), t.rdy.data(), sp.spcsig.data());
    return idtot;
}

// Garbage in every array SwanTranspAc sets or keeps.
void garbage(Trial& t, const Setting& st, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(-1.F, 1.F);
    const std::size_t n = static_cast<std::size_t>(st.mdc) * static_cast<std::size_t>(st.msc);
    Result& r = t.start;
    r.amat.resize(n * 5);
    r.rhs.resize(n);
    r.leakcf.resize(n);
    r.trac0.resize(n * mtrnp);
    r.trac1.resize(n * mtrnp);
    for (std::vector<float>* a : {&r.amat, &r.rhs, &r.leakcf, &r.trac0, &r.trac1}) {
        for (float& x : *a) {
            x = value(rng);
        }
    }
    r.anyblk.resize(n);
    for (int& b : r.anyblk) {
        b = value(rng) < 0.F ? 1 : 0;
    }
}

// The trials of a run, in the reference's state m: each combination of
// options at a random vertex through a random cell, with the bins the
// sweep selects there, which must not be none.
std::vector<Trial> make_trials(const Setting& st, const model::Modules& m, const Spectral& sp,
                               std::mt19937& rng) {
    model::Modules selecting = m;
    std::vector<Trial> out;
    for (int k = 0; k < combinations * st.repeats; ++k) {
        if ((k % combinations) % st.every != 0) {
            continue;
        }
        Trial t;
        options(t, k % combinations);
        int idtot = 0;
        for (int attempt = 0; attempt < 100 && idtot == 0; ++attempt) {
            stencil(t, st, m, sp, rng);
            apply(selecting, t);
            differential::store(selecting);
            idtot = select_bins(t, st, sp);
        }
        if (idtot == 0) {
            continue;
        }
        garbage(t, st, rng);
        out.push_back(t);
    }
    return out;
}

void reference(const Spectral& sp, const Trial& t, Result& r) {
    swantranspac_(r.amat.data(), r.rhs.data(), r.leakcf.data(), sp.ac2.data(), sp.ac1.data(),
                  t.cgo.data(), t.cax.data(), t.cay.data(), t.cad.data(), t.cas.data(),
                  t.anybin.data(), t.rdx.data(), t.rdy.data(), sp.spcsig.data(), sp.spcdir.data(),
                  t.obredf.data(), t.idcmin.data(), t.idcmax.data(), t.iscmin.data(),
                  t.iscmax.data(), &t.iddlow, &t.iddtop, &t.isslow, &t.isstop, r.anyblk.data(),
                  r.trac0.data(), r.trac1.data());
}

void port(model::Modules& m, fortran::Io& io, const Spectral& sp, const Trial& t, Result& r) {
    const auto anybin = logicals(t.anybin);
    const auto anyblk = logicals(r.anyblk);
    swantranspac(m, io, r.amat.data(), r.rhs.data(), r.leakcf.data(), sp.ac2.data(), sp.ac1.data(),
                 t.cgo.data(), t.cax.data(), t.cay.data(), t.cad.data(), t.cas.data(), anybin.get(),
                 t.rdx.data(), t.rdy.data(), sp.spcsig.data(), sp.spcdir.data(), t.obredf.data(),
                 t.idcmin.data(), t.idcmax.data(), t.iscmin.data(), t.iscmax.data(), t.iddlow,
                 t.iddtop, t.isslow, t.isstop, anyblk.get(), r.trac0.data(), r.trac1.data());
    for (std::size_t i = 0; i < r.anyblk.size(); ++i) {
        r.anyblk[i] = anyblk[i] ? 1 : 0;
    }
}

template <typename T>
void check(std::string& out, const char* name, const std::vector<T>& p, const std::vector<T>& r) {
    const std::string diff = differential::mismatches<T>(p, r);
    if (!diff.empty()) {
        out += std::string(name) + ":" + diff + "\n";
    }
}

std::string differences(const Result& p, const Result& r) {
    std::string out;
    check(out, "AMAT", p.amat, r.amat);
    check(out, "RHS", p.rhs, r.rhs);
    check(out, "LEAKCF", p.leakcf, r.leakcf);
    check(out, "TRAC0", p.trac0, r.trac0);
    check(out, "TRAC1", p.trac1, r.trac1);
    check(out, "ANYBLK", p.anyblk, r.anyblk);
    return out;
}

std::string describe(const Trial& t) {
    std::ostringstream text;
    text << "vertex " << t.vs[0] << ", WAVAGE " << t.wavage << ", IREFR " << t.irefr << ", DYNDEP "
         << t.dyndep << ", ICUR " << t.icur << ", ITFRE " << t.itfre << ", PNUMS(8) " << t.pnums8
         << ", NSTATC " << t.nstatc << ", ITERMX " << t.itermx;
    return text.str();
}

std::string compare(const std::string& name, const Setting& st) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Spectral sp;
    std::vector<Trial> trials;
    std::vector<Result> port_results;
    std::vector<Result> ref_results;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, meshes::mesh(st.spec), st.spec.generator);
        meshes::reference_topology(m);
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        set_modules(m, st);
        // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp): the same samples every run
        std::mt19937 rng(st.spec.seed + 700);
        sp = spectral(st, m, rng);
        trials = make_trials(st, m, sp, rng);
        m.ocpcomm4.itrace = st.itrace;
        m.ocpcomm4.ltrace = st.itrace > 0;
    };
    c.reference = [&] {
        model::Modules ref_m = m;
        for (const Trial& t : trials) {
            apply(ref_m, t);
            differential::store(ref_m);
            Result r = t.start;
            reference(sp, t, r);
            ref_results.push_back(r);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (const Trial& t : trials) {
            apply(port_after, t);
            Result r = t.start;
            port(port_after, io, sp, t, r);
            port_results.push_back(r);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (trials.empty() || port_results.size() != trials.size() ||
            ref_results.size() != trials.size()) {
            out += "trials: " + std::to_string(trials.size()) + ", port " +
                   std::to_string(port_results.size()) + ", reference " +
                   std::to_string(ref_results.size()) + "\n";
            return out;
        }
        for (std::size_t k = 0; k < trials.size(); ++k) {
            const std::string diff = differences(port_results[k], ref_results[k]);
            if (!diff.empty()) {
                out += describe(trials[k]) + ":\n" + diff;
                break;
            }
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

TEST(SwanTranspAc, FullCircle) {
    Setting st;
    st.spec = {.nx = 7, .ny = 6, .spacing = 120.F, .seed = 41};
    st.mdc = 24;
    st.msc = 20;
    st.repeats = 2;
    EXPECT_EQ(compare("full-circle", st), "");
}

TEST(SwanTranspAc, Sector) {
    // Directions from 200 to 320 degrees, on a grid with an island.
    Setting st;
    st.spec = {.nx = 6, .ny = 6, .seed = 42, .holes = {{2, 4, 2, 3}}, .shuffled = true};
    st.mdc = 15;
    st.msc = 16;
    st.fulcir = false;
    st.dir1 = 200.F;
    st.width = 120.F;
    EXPECT_EQ(compare("sector", st), "");
}

TEST(SwanTranspAc, Spherical) {
    // A grid of 0.01 degrees at 40 degrees north.
    Setting st;
    st.spec = {.nx = 6, .ny = 5, .spacing = 0.01F, .seed = 43};
    st.mdc = 36;
    st.msc = 24;
    st.kspher = 1;
    st.yoffs = 40.F;
    EXPECT_EQ(compare("spherical", st), "");
}

TEST(SwanTranspAc, TestOutput) {
    // TESTFL and ITEST 120: the matrices of STRSD, STRSSI and STRSSB.
    Setting st;
    st.spec = {.nx = 3, .ny = 3, .seed = 44};
    st.mdc = 12;
    st.msc = 10;
    st.testfl = true;
    st.itest = 120;
    st.every = 5;
    EXPECT_EQ(compare("test-output", st), "");
}

TEST(SwanTranspAc, Trace) {
    // ITRACE 1 traces the first two calls of each routine.
    Setting st;
    st.spec = {.nx = 3, .ny = 3, .seed = 45};
    st.mdc = 12;
    st.msc = 10;
    st.itrace = 1;
    st.every = 5;
    EXPECT_EQ(compare("trace", st), "");
}

}  // namespace
}  // namespace barracuda::swan
