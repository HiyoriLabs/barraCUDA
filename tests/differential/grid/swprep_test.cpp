// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPREP against the reference on regular grids over the whole domain, over
// a subdomain and in one dimension, on curvilinear grids over the whole
// domain and over a subdomain, and on an unstructured grid, each over a full
// circle of directions and over a sector:
//
// - Settings: drawn input fields and physics options, with the arrays for
//   diffraction and triads unallocated or allocated beforehand;
// - Obstacles: lists with and without obstacles that radiate infragravity
//   energy, walked for NUMOBS one short of, equal to and one past their
//   length; on the structured grids SWOBST finds the links they cross,
//   unless that was done already (OBSTDONE), with corners around the grid,
//   on its points and halfway along its links;
// - BoundarySpectra: boundary spectra, an empty list and lists that end at a
//   node with NBS -999, and the boundary points SWPREP finds in FBGP inside
//   the grid or subdomain, or among the boundary vertices of the
//   unstructured grid;
// - Surfbeat: the checks of a surfbeat computation, with the west boundary
//   found in FBGP or given in BGRIDP.
//
// Those inputs avoid SWPREP's messages. Messages compares them, and the
// test output, with what each side prints: every check of the grids, the
// input fields, the friction, NEGATINP, the obstacles and a surfbeat
// computation, the links SWOBST finds crossed, and the boundary points of an
// unstructured grid.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "grid/ssfill.hpp"
#include "grid/swprep.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swprep_(float* bspecs, int* bgridp, int* cross, const float* xcgrid,
                        const float* ycgrid, const int* kgrpnt, const int* kgrbnd,
                        const float* spcdir, const float* spcsig);

namespace barracuda::swan {
namespace {

using Rng = std::mt19937;

constexpr float kPi = std::numbers::pi_v<float>;
constexpr int kMsc = 32;
constexpr int kNbspec = 3;
// Elements after the end of each array SWPREP writes, which it must leave
// alone.
constexpr std::size_t kGuard = 6;

template <typename T>
T pick(Rng& rng, std::initializer_list<T> values) {
    std::uniform_int_distribution<std::ptrdiff_t> index(
        0, static_cast<std::ptrdiff_t>(values.size()) - 1);
    return *std::next(values.begin(), index(rng));
}

bool coin(Rng& rng) {
    return std::bernoulli_distribution(0.5)(rng);
}

int integer(Rng& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

float real(Rng& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

struct Grid {
    const char* name;
    int optg;
    bool subdomain;
    bool oned;
    float alpc;
};

constexpr std::array<Grid, 6> kGrids = {{
    {"regular", 1, false, false, 0.F},
    {"regular subdomain", 1, true, false, -0.3F},
    {"one-dimensional", 1, false, true, 0.401F},
    {"curvilinear", 3, false, false, 0.2F},
    {"curvilinear subdomain", 3, true, false, 0.F},
    {"unstructured", 5, false, false, 0.F},
}};

// The modules and the arguments of one call.
struct Case {
    model::Modules m{};
    std::vector<float> spcsig;
    std::vector<float> spcdir;
    std::vector<int> kgrpnt;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<int> kgrbnd;
    std::vector<int> cross;
    std::vector<float> bspecs;
    std::vector<int> bgridp;
    // The global index of the unstructured grid that two rows of BVERTG
    // hold, or 0.
    int duplicated = 0;
};

// The bottom grid of the SPRCON test, 1000 m by 1200 m and turned by
// 0.4 rad, which holds every computational grid below.
void set_bottom(model::Modules& m, int igtype) {
    model::Swcomm2& c2 = m.swcomm2;
    c2.igtype(1) = igtype;
    c2.mxg(1) = 11;
    c2.myg(1) = 31;
    c2.dxg(1) = 100.F;
    c2.dyg(1) = 40.F;
    c2.xpg(1) = 500.F;
    c2.ypg(1) = -200.F;
    c2.alpg(1) = 0.4F;
    c2.cospg(1) = math::cos(0.4F);
    c2.sinpg(1) = math::sin(0.4F);
    c2.xoffs = 1000.F;
    c2.yoffs = 2000.F;
}

// The wet points in Fortran order, numbered from 2; the dry ones are 1.
std::vector<int> number(const std::vector<bool>& wet) {
    std::vector<int> k(wet.size(), 1);
    int next = 2;
    for (std::size_t i = 0; i < wet.size(); ++i) {
        if (wet[i]) {
            k[i] = next++;
        }
    }
    return k;
}

// A structured grid: the computational grid of the SPRCON test, KGRPGL,
// XGRDGL and YGRDGL of the whole grid, gently bent when curvilinear, and
// KGRPNT, XCGRID and YCGRID of the part this process computes, which is all
// of it or a subdomain. The west side of that part is wet.
void set_structured(Case& run, const Grid& grid, Rng& rng) {
    model::Swcomm3& c3 = run.m.swcomm3;
    model::MParall& p = run.m.m_parall;
    c3.xpc = 300.F;
    c3.ypc = 500.F;
    c3.xclen = grid.oned ? 800.F : 600.F;
    c3.yclen = grid.oned ? 0.F : 500.F;
    c3.oned = grid.oned;
    if (grid.subdomain) {
        p.mxcgl = 10;
        p.mycgl = 9;
        p.mxf = 3;
        p.mxl = 9;
        p.myf = 2;
        p.myl = 7;
    } else {
        p.mxcgl = grid.oned ? 9 : 7;
        p.mycgl = grid.oned ? 1 : 6;
        p.mxf = 1;
        p.mxl = p.mxcgl;
        p.myf = 1;
        p.myl = p.mycgl;
    }
    c3.mxc = p.mxl - p.mxf + 1;
    c3.myc = p.myl - p.myf + 1;

    const auto at = [&p](int ix, int iy) {
        return static_cast<std::size_t>(((iy - 1) * p.mxcgl) + ix - 1);
    };
    std::bernoulli_distribution is_wet(0.8);
    std::vector<bool> wet(static_cast<std::size_t>(p.mxcgl) * static_cast<std::size_t>(p.mycgl));
    for (std::size_t i = 0; i < wet.size(); ++i) {
        wet[i] = is_wet(rng);
    }
    for (int iy = p.myf; iy <= p.myl; ++iy) {
        wet[at(p.mxf, iy)] = true;
    }
    const std::vector<int> global = number(wet);
    p.kgrpgl.allocate({p.mxcgl, p.mycgl});
    std::copy(global.begin(), global.end(), p.kgrpgl.data());
    p.mcgrdgl = *std::max_element(global.begin(), global.end());

    std::vector<bool> local;
    for (int iy = p.myf; iy <= p.myl; ++iy) {
        for (int ix = p.mxf; ix <= p.mxl; ++ix) {
            local.push_back(wet[at(ix, iy)]);
        }
    }
    run.kgrpnt = number(local);
    c3.mcgrd = *std::max_element(run.kgrpnt.begin(), run.kgrpnt.end());

    p.xgrdgl.allocate({p.mxcgl, p.mycgl});
    p.ygrdgl.allocate({p.mxcgl, p.mycgl});
    for (int iy = 1; iy <= p.mycgl; ++iy) {
        for (int ix = 1; ix <= p.mxcgl; ++ix) {
            const auto fx = static_cast<float>(ix - p.mxf);
            const auto fy = static_cast<float>(iy - p.myf);
            p.xgrdgl(ix, iy) = c3.xpc + (100.F * fx);
            p.ygrdgl(ix, iy) = c3.ypc + (100.F * fy);
            if (grid.optg == 3) {
                p.xgrdgl(ix, iy) += 4.F * fy * fy;
                p.ygrdgl(ix, iy) += 3.F * fx * fx;
            }
        }
    }
    for (int iy = p.myf; iy <= p.myl; ++iy) {
        for (int ix = p.mxf; ix <= p.mxl; ++ix) {
            run.xcgrid.push_back(p.xgrdgl(ix, iy));
            run.ycgrid.push_back(p.ygrdgl(ix, iy));
        }
    }
}

// An unstructured grid of 30 vertices, all inside the bottom grid, with
// global indices drawn from 1 to 60 as in a subdomain. BVERTG lists the
// boundary vertices, sometimes with a second row for the global index of the
// first.
void set_unstructured(Case& run, Rng& rng) {
    model::Modules& m = run.m;
    const model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MParall& p = m.m_parall;
    model::SwanGriddata& gd = m.swangriddata;
    gd.nverts = 30;
    gd.nvertsg = 60;
    c3.mxc = 0;
    c3.myc = 0;
    c3.mcgrd = gd.nverts;
    p.mcgrdgl = gd.nvertsg;
    p.mxcgl = gd.nvertsg;
    p.mycgl = 1;

    std::vector<int> global(static_cast<std::size_t>(gd.nvertsg));
    std::iota(global.begin(), global.end(), 1);
    std::shuffle(global.begin(), global.end(), rng);
    gd.ivertg.allocate({gd.nverts});
    gd.vmark.allocate({gd.nverts});
    gd.xcugrd.allocate({gd.nverts});
    gd.ycugrd.allocate({gd.nverts});
    std::vector<std::array<int, 2>> rows;
    for (int ip = 1; ip <= gd.nverts; ++ip) {
        gd.ivertg(ip) = global[static_cast<std::size_t>(ip - 1)];
        gd.vmark(ip) = ip == 1 || coin(rng) ? integer(rng, 1, 3) : 0;
        const float xb = real(rng, 0.02F, 0.98F) * static_cast<float>(c2.mxg(1) - 1) * c2.dxg(1);
        const float yb = real(rng, 0.02F, 0.98F) * static_cast<float>(c2.myg(1) - 1) * c2.dyg(1);
        gd.xcugrd(ip) = c2.xpg(1) + ((xb * c2.cospg(1)) - (yb * c2.sinpg(1)));
        gd.ycugrd(ip) = c2.ypg(1) + ((xb * c2.sinpg(1)) + (yb * c2.cospg(1)));
        if (gd.vmark(ip) != 0) {
            rows.push_back({ip, gd.ivertg(ip)});
        }
    }
    if (rows.size() >= 2 && coin(rng)) {
        run.duplicated = rows.front()[1];
        rows.push_back({rows.back()[0], run.duplicated});
    }
    fortran::Array<int, 2>& bvertg = m.swancompdata.bvertg;
    const int nb = static_cast<int>(rows.size());
    bvertg.allocate({nb, 2});
    for (int r = 1; r <= nb; ++r) {
        bvertg(r, 1) = rows[static_cast<std::size_t>(r - 1)][0];
        bvertg(r, 2) = rows[static_cast<std::size_t>(r - 1)][1];
    }
    run.kgrpnt.assign(1, 0);
    run.xcgrid.assign(1, 0.F);
    run.ycgrid.assign(1, 0.F);
}

// NBGRPT on entry and a BGRIDP of that length, with values SWPREP replaces.
void set_bgridp(Case& run, int nbgrpt, Rng& rng) {
    run.m.swcomm2.nbgrpt = nbgrpt;
    run.bgridp.resize((6 * static_cast<std::size_t>(nbgrpt)) + kGuard);
    for (int& b : run.bgridp) {
        b = integer(rng, -5, 50);
    }
}

// A grid with the spectral grid of the SSHAPE test, the arguments SWPREP
// reads, and BSPECS, BGRIDP and CROSS filled with values it should keep.
Case make(const Grid& grid, bool fulcir, Rng& rng) {
    Case run;
    model::Modules& m = run.m;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    c2.optg = grid.optg;
    c3.alpc = grid.alpc;
    c3.pi = kPi;
    c3.pi2 = 2.F * kPi;
    c3.grav = 9.81F;
    c3.dnorth = 90.F;
    c3.fulcir = fulcir;
    c3.msc = kMsc;
    c3.slow = 2.F * kPi * 0.04F;
    c3.shig = 2.F * kPi * 1.F;
    c3.mdc = fulcir ? 36 : 19;
    c3.spdir1 = 0.F;
    c3.ddir = fulcir ? (2.F * kPi) / 36.F : (0.5F * kPi) / 18.F;
    c3.pwtail(1) = 4.F;
    c3.pshape(1) = 3.3F;
    c3.pshape(2) = 2.F * kPi * 0.01F;
    c3.pshape(3) = 15.F;
    fortran::Io io;
    run.spcsig.assign(kMsc, 0.F);
    run.spcdir.assign(static_cast<std::size_t>(c3.mdc) * 6, 0.F);
    ssfill(m, io, run.spcsig.data(), run.spcdir.data());

    set_bottom(m, pick(rng, {1, 2}));
    if (grid.optg == 5) {
        set_unstructured(run, rng);
    } else {
        set_structured(run, grid, rng);
    }
    run.kgrbnd.assign(4, 0);
    run.cross.resize((2 * static_cast<std::size_t>(c3.mcgrd)) + kGuard);
    for (int& c : run.cross) {
        c = integer(rng, 0, 3);
    }
    c2.nbspec = kNbspec;
    run.bspecs.resize((static_cast<std::size_t>(c3.mdc) * kMsc * kNbspec * 2) + kGuard);
    for (float& b : run.bspecs) {
        b = real(rng, 0.F, 1.F);
    }
    set_bgridp(run, 2, rng);
    return run;
}

// Input fields and physics options, among the values for which SWPREP has
// nothing to report.
void draw_settings(model::Modules& m, Rng& rng) {
    model::Swcomm1& c1 = m.swcomm1;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MSnl3& s3 = m.m_snl3;
    model::MDiffr& df = m.m_diffr;
    model::SwanGriddata& gd = m.swangriddata;

    // The bottom is read, and the second component of a vector field is read
    // with the first.
    c2.leds(1) = 2;
    for (int i = 2; i <= model::Swcomm2::numgrd; ++i) {
        c2.leds(i) = integer(rng, 0, 2);
    }
    if (c2.leds(2) == 2) {
        c2.leds(3) = 2;
    }
    if (c2.leds(5) == 2) {
        c2.leds(6) = 2;
    }
    c2.alpg(2) = real(rng, -7.F, 7.F);
    c2.alpg(5) = real(rng, -7.F, 7.F);
    c2.cosvc = real(rng, -1.F, 1.F);
    c2.sinvc = real(rng, -1.F, 1.F);
    c2.coswc = real(rng, -1.F, 1.F);
    c2.sinwc = real(rng, -1.F, 1.F);
    c2.varfr = coin(rng);
    c2.varwi = coin(rng);
    c2.varwlv = coin(rng);
    c2.dyndep = coin(rng);
    for (int i = 1; i <= model::Swcomm2::numgrd; ++i) {
        c2.ifldyn(i) = integer(rng, 0, 1);
        // The file of a stationary field would be closed, which needs the
        // I/O runtime.
        c2.iflnds(i) = c2.ifldyn(i) == 0 ? 0 : pick(rng, {0, 31, 47});
    }

    // The ripple model takes no friction field.
    c3.ibot = integer(rng, 0, 5);
    if (c3.ibot == 5) {
        c2.varfr = false;
        if (c2.leds(4) == 2) {
            c2.leds(4) = 1;
        }
    }
    c1.iubotr = c3.ibot == 0 ? 0 : integer(rng, 0, 1);

    gd.nsweep = pick(rng, {-999, 1, 2, 3, 4});
    c3.irefr = integer(rng, 0, 1);
    c3.iquad = integer(rng, 0, 3);
    c3.iwcap = pick(rng, {0, 1, 8});
    c3.isurf = pick(rng, {0, 1, 7});
    c3.offsrc = coin(rng);
    c3.igen = integer(rng, 1, 4);
    c3.iqcm = integer(rng, 0, 2);
    c1.inrhog = integer(rng, 0, 1);
    for (int i = 1; i <= model::Swcomm1::nmovar; ++i) {
        c1.ovunit(i) = "m2/s";
    }
    c3.iwind = integer(rng, 0, 8);
    c3.idrag = integer(rng, 0, 6);
    c3.rdfsin.fill(0.7F);
    c3.zieger = coin(rng);
    c3.rogers = coin(rng);
    c3.ardhuin = coin(rng);
    if (c3.zieger) {
        c3.rdcoef = real(rng, 0.F, 1.F);
    } else if (c3.rogers || c3.ardhuin) {
        c3.rdcoef = 0.F;
    } else {
        c3.rdcoef = real(rng, -0.5F, 1.5F);
    }
    c3.jpswel = integer(rng, 3, 6);
    c3.itfre = integer(rng, 0, 1);
    c3.brescl = coin(rng);
    c3.bndchk = coin(rng);
    c3.pwtail(1) = pick(rng, {3.5F, 4.F, 5.F});
    for (int i = 5; i <= 8; ++i) {
        c3.pwtail(i) = real(rng, 0.F, 1.F);
    }
    c3.wdip = real(rng, -7.F, 7.F);
    gd.asort = real(rng, -3.F, 3.F);

    c3.idiffr = integer(rng, 0, 1);
    for (fortran::Array<float, 1>* a : {&df.difparam, &df.difpardx, &df.difpardy}) {
        if (coin(rng)) {
            a->allocate({integer(rng, 0, 3)}, 0.25F);
        }
    }
    m.swcomm4.propsn = pick(rng, {2, 3});
    m.swcomm4.propss = pick(rng, {2, 3});

    // The triad formulations whose arrays SWPREP allocates; for others it
    // tests an undefined status.
    c3.itriad = pick(rng, {0, 1, 11, 2, 3, 5});
    s3.tcoll = coin(rng);
    s3.msc4d = 7;
    if (coin(rng)) {
        s3.qtri1.allocate({3, 2}, 0.5F);
    }
    if (coin(rng)) {
        s3.qtri2.allocate({3, 4, 2}, 1.5F);
    }
    c3.ibiph = integer(rng, 0, 3);
    if (coin(rng)) {
        s3.bphtmp.allocate({5}, 2.5F);
    }
    // Widths in degrees on either side of the full circle and of the sector
    // of 90 degrees.
    c3.ptriad(8) = pick(rng, {-1.F, 30.F, 89.9F, 90.F, 100.F, 359.9F, 360.F, 720.F});
    c3.ptriad(9) = real(rng, 0.F, 1.F);
}

// An obstacle. One that radiates infragravity energy transmits nothing, and
// one whose transmission depends on the freeboard has constant
// coefficients, as SWPREP requires.
model::Obstdat obstacle(Rng& rng, bool radiating) {
    model::Obstdat o{};
    if (radiating) {
        o.igtyp = 1;
        o.trtype = 0;
        o.trcoef(1) = pick(rng, {0.F, -0.F});
        o.fbtyp1 = 0;
        o.rftyp3 = integer(rng, 0, 2);
    } else {
        o.igtyp = pick(rng, {0, 2});
        o.fbtyp1 = integer(rng, 0, 1);
        if (o.fbtyp1 == 1) {
            o.trtype = 0;
            o.rftyp3 = pick(rng, {0, 2});
        } else {
            o.trtype = integer(rng, 0, 2);
            o.rftyp3 = integer(rng, 0, 2);
        }
        o.trcoef(1) = real(rng, 0.F, 1.F);
    }
    o.trcoef(2) = real(rng, 0.F, 1.F);
    o.trcoef(3) = real(rng, 0.F, 1.F);
    o.rftyp1 = integer(rng, 0, 2);
    o.rftyp2 = integer(rng, 0, 2);
    for (int i = 1; i <= 6; ++i) {
        o.rfcoef(i) = real(rng, 0.F, 1.F);
    }
    o.fbtyp2 = integer(rng, 0, 2);
    for (int i = 1; i <= 3; ++i) {
        o.fbcoef(i) = real(rng, 0.F, 2.F);
    }
    for (int i = 1; i <= 5; ++i) {
        o.igcoef(i) = real(rng, 0.F, 1.F);
    }
    // The frequency (Hz) below which the source radiates fully, and the
    // power of its decay above.
    // NaN for some obstacles, which MIN(1.,2.*PI*MFR/SPCSIG(JJ)) drops.
    const float mfr = real(rng, 0.05F, 0.5F);
    o.igcoef(6) = mfr < 0.1F ? differential::kNaN : mfr;
    o.igcoef(7) = real(rng, 1.F, 4.F);
    if (coin(rng)) {
        o.igfrqd.allocate({5}, 3.F);
    }
    return o;
}

// The corners of an obstacle on a structured grid: two to five, each
// anywhere around the grid, on one of its points or halfway along one of its
// links, so that obstacles cross links, run along them and end on them.
void add_corners(model::Obstdat& o, const model::MParall& p, Rng& rng) {
    const fortran::Array<float, 2>& x = p.xgrdgl;
    const fortran::Array<float, 2>& y = p.ygrdgl;
    const auto [xmin, xmax] = std::minmax_element(x.data(), x.data() + x.size());
    const auto [ymin, ymax] = std::minmax_element(y.data(), y.data() + y.size());
    o.ncrpts = integer(rng, 2, 5);
    o.xcrp.allocate({o.ncrpts});
    o.ycrp.allocate({o.ncrpts});
    for (int jp = 1; jp <= o.ncrpts; ++jp) {
        const int ix = integer(rng, 1, p.mxcgl);
        const int iy = integer(rng, 1, p.mycgl);
        switch (integer(rng, 0, 3)) {
            case 0:
                o.xcrp(jp) = x(ix, iy);
                o.ycrp(jp) = y(ix, iy);
                break;
            case 1: {
                const int jx = ix < p.mxcgl ? ix + 1 : ix - 1;
                o.xcrp(jp) = 0.5F * (x(ix, iy) + x(jx, iy));
                o.ycrp(jp) = 0.5F * (y(ix, iy) + y(jx, iy));
                break;
            }
            default:
                o.xcrp(jp) = real(rng, *xmin - 100.F, *xmax + 100.F);
                o.ycrp(jp) = real(rng, *ymin - 100.F, *ymax + 100.F);
                break;
        }
    }
}

struct Spreading {
    int dshape;
    float value;
};

struct Sea {
    float hs;
    float period;
};

// A boundary spectrum, with a spreading whose power is at least 12 or, for
// GAMMAF, less. Its peak lies inside the sector, at 30, 60 or 75 degrees
// Cartesian.
model::Bsdat boundary_spectrum(const model::Swcomm3& c3, const std::vector<float>& spcsig,
                               Rng& rng) {
    model::Bsdat node{};
    node.nbs = integer(rng, 1, kNbspec);
    node.fshape = pick(rng, {1, -1, 2, -2, 3, -3, 4, -4, 5, -5});
    const Spreading spreading =
        pick<Spreading>(rng, {{1, 5.F}, {1, 15.F}, {1, 30.F}, {2, 12.F}, {2, 37.5F}, {2, 4.F}});
    node.dshape = spreading.dshape;
    const Sea sea = pick<Sea>(rng, {{0.8F, 4.F}, {3.F, 11.F}});
    node.spparm(1) = sea.hs;
    // A mean period converges only on the period of a bin.
    node.spparm(2) = node.fshape == -3 ? c3.pi2 / spcsig[10] : sea.period;
    node.spparm(3) = c3.bnaut ? pick(rng, {240.F, -120.F, 600.F, 210.F, 195.F})
                              : pick(rng, {30.F, 390.F, -330.F, 60.F, 75.F});
    node.spparm(4) = spreading.value;
    return node;
}

// Up to three boundary spectra. A node with NBS -999 heads an empty list,
// and sometimes ends a full one, before a node SWPREP must not read.
void add_boundary_spectra(Case& run, Rng& rng) {
    model::MBndspec& b = run.m.m_bndspec;
    const int count = integer(rng, 0, 3);
    b.fbs.clear();
    for (int n = 0; n < count; ++n) {
        b.fbs.push_back(boundary_spectrum(run.m.swcomm3, run.spcsig, rng));
    }
    b.lbs = count > 0;
    if (count == 0 || coin(rng)) {
        model::Bsdat end{};
        end.nbs = -999;
        b.fbs.push_back(end);
        b.fbs.push_back(boundary_spectrum(run.m.swcomm3, run.spcsig, rng));
    }
}

// Up to eight boundary points in FBGP, by global index: wet points of the
// grid, inside the subdomain or not, or vertices of the unstructured grid,
// on the boundary or not, and an index no point has. NBGGL is unset, the
// length of the list, or shorter or longer than it.
void add_boundary_points(Case& run, Rng& rng) {
    model::Modules& m = run.m;
    model::MParall& p = m.m_parall;
    std::vector<int> candidates;
    if (m.swcomm2.optg == 5) {
        const fortran::Array<int, 2>& bvertg = m.swancompdata.bvertg;
        for (fortran::Index i = bvertg.lbound(0); i <= bvertg.ubound(0); ++i) {
            candidates.push_back(bvertg(i, 2));
        }
        const model::SwanGriddata& gd = m.swangriddata;
        for (int ip = 1; ip <= gd.nverts; ++ip) {
            if (gd.vmark(ip) == 0) {
                candidates.push_back(gd.ivertg(ip));
            }
        }
    } else {
        for (fortran::Index i = 0; i < p.kgrpgl.size(); ++i) {
            if (p.kgrpgl.data()[i] > 1) {
                candidates.push_back(p.kgrpgl.data()[i]);
            }
        }
    }
    candidates.push_back(p.mcgrdgl + 3);
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    std::shuffle(candidates.begin(), candidates.end(), rng);

    const int count = integer(rng, 0, std::min(8, static_cast<int>(candidates.size())));
    std::vector<model::Bgpdat>& fbgp = m.m_bndspec.fbgp;
    fbgp.assign(1, {});
    for (int n = 0; n < count; ++n) {
        model::Bgpdat node{};
        node.bgp(1) = candidates[static_cast<std::size_t>(n)];
        node.bgp(2) = integer(rng, 0, 1);
        for (int k = 3; k <= 6; ++k) {
            node.bgp(k) = integer(rng, 0, 999);
        }
        if (n == 0) {
            fbgp[0] = node;
        } else {
            fbgp.push_back(node);
        }
    }
    // The global index in two rows of BVERTG, where the first row counts.
    if (run.duplicated != 0 && count > 0 && coin(rng)) {
        fbgp[0].bgp(1) = run.duplicated;
    }
    m.m_bndspec.lbgp = count > 0;
    p.nbggl = pick(rng, {0, 0, count, std::max(count - 1, 0), count + 2});
    set_bgridp(run, count + pick(rng, {0, 0, 1}), rng);
}

// Boundary conditions: the spectra and the points they apply to.
void set_boundaries(Case& run, Rng& rng) {
    model::Swcomm3& c3 = run.m.swcomm3;
    run.m.m_bndspec.alobnd = true;
    c3.pwtail(1) = 4.F;
    c3.bnaut = coin(rng);
    add_boundary_spectra(run, rng);
    run.m.swangriddata.asort = coin(rng) ? -999.F : real(rng, -3.F, 3.F);
    run.m.swcomm2.nbfils = pick(rng, {0, 2});
    add_boundary_points(run, rng);
}

// SWAN allocates the arrays for diffraction and triads without defining
// them, so where SWPREP allocated one the reference's holds whatever malloc
// returned. Once the bounds agree, the port's values stand in for it.
template <typename T, std::size_t Rank>
void adopt(const fortran::Array<T, Rank>& before, const fortran::Array<T, Rank>& port,
           fortran::Array<T, Rank>& reference) {
    if (before.allocated() || !port.allocated() || !reference.allocated()) {
        return;
    }
    for (std::size_t d = 0; d < Rank; ++d) {
        if (port.lbound(d) != reference.lbound(d) || port.ubound(d) != reference.ubound(d)) {
            return;
        }
    }
    reference = port;
}

// Runs SWPREP in the port and the reference and compares what they leave,
// returning the port's CROSS. The port's units are io's, if given.
std::vector<int> compare(const Case& run, const std::string& label, fortran::Io* given = nullptr) {
    model::Modules m = run.m;
    differential::store(m);
    std::vector<float> bspecs = run.bspecs;
    std::vector<int> bgridp = run.bgridp;
    std::vector<int> cross = run.cross;
    std::vector<float> bspecs_ref = run.bspecs;
    std::vector<int> bgridp_ref = run.bgridp;
    std::vector<int> cross_ref = run.cross;
    fortran::Io local;
    fortran::Io& io = given != nullptr ? *given : local;
    swprep(m, io, bspecs.data(), bgridp.data(), cross.data(), run.xcgrid.data(), run.ycgrid.data(),
           run.kgrpnt.data(), run.kgrbnd.data(), run.spcdir.data(), run.spcsig.data());
    swprep_(bspecs_ref.data(), bgridp_ref.data(), cross_ref.data(), run.xcgrid.data(),
            run.ycgrid.data(), run.kgrpnt.data(), run.kgrbnd.data(), run.spcdir.data(),
            run.spcsig.data());
    EXPECT_EQ(differential::mismatches<float>(bspecs, bspecs_ref), "") << label << ": BSPECS";
    EXPECT_EQ(differential::mismatches<int>(bgridp, bgridp_ref), "") << label << ": BGRIDP";
    EXPECT_EQ(differential::mismatches<int>(cross, cross_ref), "") << label << ": CROSS";

    model::Modules after{};
    differential::load(after);
    adopt(run.m.m_diffr.difparam, m.m_diffr.difparam, after.m_diffr.difparam);
    adopt(run.m.m_diffr.difpardx, m.m_diffr.difpardx, after.m_diffr.difpardx);
    adopt(run.m.m_diffr.difpardy, m.m_diffr.difpardy, after.m_diffr.difpardy);
    adopt(run.m.m_snl3.qtri1, m.m_snl3.qtri1, after.m_snl3.qtri1);
    adopt(run.m.m_snl3.qtri2, m.m_snl3.qtri2, after.m_snl3.qtri2);
    const std::vector<std::string> differences = differential::differences(m, after);
    std::string named;
    for (const std::string& difference : differences) {
        named += (named.empty() ? "" : "; ") + difference;
    }
    EXPECT_TRUE(differences.empty()) << label << ": " << named;
    return cross;
}

std::string describe(const Grid& grid, bool fulcir, int draw) {
    return std::string(grid.name) + (fulcir ? ", circle" : ", sector") + ", draw " +
           std::to_string(draw);
}

TEST(Swprep, Settings) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const Grid& grid : kGrids) {
        for (const bool fulcir : {true, false}) {
            for (int draw = 0; draw < 16; ++draw) {
                Case run = make(grid, fulcir, rng);
                draw_settings(run.m, rng);
                compare(run, describe(grid, fulcir, draw));
            }
        }
    }
}

TEST(Swprep, Obstacles) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    // The calls of SWOBST, and the links whose CROSS names each obstacle of
    // a list, the last one SWOBST found crossing them.
    int searches = 0;
    std::array<int, 4> crossed{};
    for (const Grid& grid : kGrids) {
        for (const bool fulcir : {true, false}) {
            for (int draw = 0; draw < 12; ++draw) {
                Case run = make(grid, fulcir, rng);
                draw_settings(run.m, rng);
                const int count = integer(rng, 1, 4);
                std::vector<model::Obstdat>& fobstac = run.m.m_obsta.fobstac;
                fobstac.clear();
                for (int n = 0; n < count; ++n) {
                    // In every other list the last obstacle radiates, so a
                    // walk past NUMOBS would allocate its IGFRQD.
                    const bool radiating = (n == count - 1 && draw % 2 == 0) || coin(rng);
                    fobstac.push_back(obstacle(rng, radiating));
                    if (grid.optg != 5) {
                        add_corners(fobstac.back(), run.m.m_parall, rng);
                    }
                }
                run.m.swcomm3.numobs = count + pick(rng, {-1, 0, 1});
                run.m.m_obsta.obstdone = pick(rng, {false, false, true});
                const std::vector<int> cross =
                    compare(run, describe(grid, fulcir, draw) + ", " + std::to_string(count) +
                                     " obstacles, NUMOBS " + std::to_string(run.m.swcomm3.numobs) +
                                     (run.m.m_obsta.obstdone ? ", found already" : ""));
                if (grid.optg != 5 && run.m.swcomm3.numobs > 0 && !run.m.m_obsta.obstdone) {
                    ++searches;
                    for (std::size_t i = 0; i < 2 * static_cast<std::size_t>(run.m.swcomm3.mcgrd);
                         ++i) {
                        if (cross[i] > 0) {
                            ++crossed[static_cast<std::size_t>(cross[i] - 1)];
                        }
                    }
                }
            }
        }
    }
    EXPECT_GE(searches, 60);
    for (const int links : crossed) {
        EXPECT_GT(links, 0);
    }
}

TEST(Swprep, BoundarySpectra) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const Grid& grid : kGrids) {
        for (const bool fulcir : {true, false}) {
            for (int draw = 0; draw < 16; ++draw) {
                Case run = make(grid, fulcir, rng);
                draw_settings(run.m, rng);
                set_boundaries(run, rng);
                run.m.swcomm3.nstatm = integer(rng, 0, 1);
                compare(run, describe(grid, fulcir, draw) + ", " +
                                 std::to_string(run.m.m_bndspec.fbs.size()) + " FBS nodes, " +
                                 std::to_string(run.m.m_bndspec.fbgp.size()) + " FBGP nodes");
            }
        }
    }
}

// The west side as the boundary of a first surfbeat COMPUTE: found in FBGP,
// which also holds points outside a subdomain, or given in BGRIDP when there
// are no boundary conditions to find it from. BGRIDP's entries with a second
// value other than 1 may point anywhere.
void set_west_boundary(Case& run, Rng& rng) {
    model::Modules& m = run.m;
    const model::Swcomm3& c3 = m.swcomm3;
    model::MParall& p = m.m_parall;
    if (coin(rng)) {
        set_boundaries(run, rng);
        std::vector<model::Bgpdat> nodes;
        const auto add = [&nodes, &rng](int indx) {
            model::Bgpdat node{};
            node.bgp(1) = indx;
            node.bgp(2) = integer(rng, 0, 1);
            for (int k = 3; k <= 6; ++k) {
                node.bgp(k) = integer(rng, 0, 999);
            }
            nodes.push_back(node);
        };
        for (int iy = p.myf; iy <= p.myl; ++iy) {
            add(p.kgrpgl(p.mxf, iy));
        }
        if (p.mxf > 1) {
            for (int iy = 1; iy <= p.mycgl; ++iy) {
                if (p.kgrpgl(1, iy) > 1) {
                    add(p.kgrpgl(1, iy));
                }
            }
        }
        std::shuffle(nodes.begin(), nodes.end(), rng);
        const int count = static_cast<int>(nodes.size());
        m.m_bndspec.fbgp = nodes;
        m.m_bndspec.lbgp = true;
        p.nbggl = pick(rng, {0, count});
        set_bgridp(run, count, rng);
    } else {
        m.m_bndspec.alobnd = false;
        set_bgridp(run, c3.myc, rng);
        for (int ii = 1; ii <= c3.myc; ++ii) {
            const std::size_t entry = 6 * static_cast<std::size_t>(ii - 1);
            run.bgridp[entry + 1] = integer(rng, 0, 1);
            run.bgridp[entry] = run.bgridp[entry + 1] == 1
                                    ? run.kgrpnt[static_cast<std::size_t>(ii - 1) *
                                                 static_cast<std::size_t>(c3.mxc)]
                                    : integer(rng, 2, c3.mcgrd);
        }
    }
}

// One case of Messages: what it changes in a drawn case, on which grid.
struct Message {
    const char* what;
    std::size_t grid;
    std::function<void(Case&, Rng&)> change;
};

TEST(Swprep, Messages) {
    constexpr int kPrintUnit = 43;
    differential::PrintUnit print(kPrintUnit, "swprep_test", "messages");
    Rng rng(5323);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto obstacles = [](Case& run, Rng& r, int count, bool radiating) {
        std::vector<model::Obstdat>& fobstac = run.m.m_obsta.fobstac;
        fobstac.clear();
        for (int n = 0; n < count; ++n) {
            fobstac.push_back(obstacle(r, radiating));
            if (run.m.swcomm2.optg != 5) {
                add_corners(fobstac.back(), run.m.m_parall, r);
            }
        }
        run.m.swcomm3.numobs = count;
    };
    // A first surfbeat COMPUTE on a regular grid, which passes every check.
    const auto surfbeat = [](Case& run, Rng& r) {
        model::Swcomm3& c3 = run.m.swcomm3;
        c3.lsrfb = true;
        c3.ncompt = 1;
        c3.nstatc = 0;
        c3.nstatm = 0;
        run.m.swaniem.ntf = 3;
        (void)r;
    };
    const std::vector<Message> messages = {
        {"no grid", 0, [](Case& run, Rng&) { run.m.swcomm3.mxc = 0; }},
        {"no unstructured grid", 5,
         [](Case& run, Rng&) {
             run.m.swcomm3.mcgrd = 1;
             run.m.swangriddata.nverts = 0;
         }},
        {"no bottom grid", 0, [](Case& run, Rng&) { run.m.swcomm2.leds(1) = 0; }},
        {"no bottom levels", 3, [](Case& run, Rng&) { run.m.swcomm2.leds(1) = 1; }},
        {"UBOT without friction", 0,
         [](Case& run, Rng&) {
             run.m.swcomm1.iubotr = 1;
             run.m.swcomm3.ibot = 0;
         }},
        {"VX without VY", 1,
         [](Case& run, Rng&) {
             run.m.swcomm2.leds(2) = 2;
             run.m.swcomm2.leds(3) = 0;
         }},
        {"friction field with ripples", 0,
         [](Case& run, Rng&) {
             run.m.swcomm2.leds(4) = 2;
             run.m.swcomm3.ibot = 5;
         }},
        {"WX without WY", 4,
         [](Case& run, Rng&) {
             run.m.swcomm2.leds(5) = 2;
             run.m.swcomm2.leds(6) = 1;
         }},
        {"NEGATINP below 0", 0,
         [](Case& run, Rng&) {
             run.m.swcomm3.zieger = true;
             run.m.swcomm3.rdcoef = -0.2F;
         }},
        {"NEGATINP above 1", 2,
         [](Case& run, Rng&) {
             run.m.swcomm3.zieger = true;
             run.m.swcomm3.rdcoef = 1.5F;
         }},
        {"NEGATINP with ROGERS", 0,
         [](Case& run, Rng&) {
             run.m.swcomm3.zieger = false;
             run.m.swcomm3.rogers = true;
             run.m.swcomm3.rdcoef = 0.3F;
         }},
        {"NEGATINP with ARDHUIN", 0,
         [](Case& run, Rng&) {
             run.m.swcomm3.zieger = false;
             run.m.swcomm3.rogers = false;
             run.m.swcomm3.ardhuin = true;
             run.m.swcomm3.rdcoef = 0.3F;
         }},
        {"test output", 0, [](Case& run, Rng&) { run.m.ocpcomm4.itest = 100; }},
        {"links crossed", 0,
         [&obstacles](Case& run, Rng& r) {
             obstacles(run, r, 3, false);
             run.m.m_obsta.obstdone = false;
             run.m.ocpcomm4.itest = 120;
         }},
        {"links crossed, curvilinear", 3,
         [&obstacles](Case& run, Rng& r) {
             obstacles(run, r, 2, false);
             run.m.m_obsta.obstdone = false;
             run.m.ocpcomm4.itest = 120;
         }},
        {"freeboard with other coefficients", 0,
         [&obstacles](Case& run, Rng& r) {
             obstacles(run, r, 3, false);
             run.m.m_obsta.obstdone = true;
             std::vector<model::Obstdat>& fobstac = run.m.m_obsta.fobstac;
             fobstac[0].fbtyp1 = 1;
             fobstac[0].trtype = 1;
             fobstac[1].fbtyp1 = 1;
             fobstac[1].trtype = 0;
             fobstac[1].rftyp3 = 1;
         }},
        {"transmission with radiated FIG energy", 0,
         [&obstacles](Case& run, Rng& r) {
             obstacles(run, r, 3, true);
             run.m.m_obsta.obstdone = true;
             std::vector<model::Obstdat>& fobstac = run.m.m_obsta.fobstac;
             fobstac[0].trtype = 2;
             fobstac[1].trcoef(1) = 0.4F;
             fobstac[2].fbtyp1 = 1;
         }},
        {"boundary points of an unstructured grid", 5,
         [](Case& run, Rng& r) {
             set_boundaries(run, r);
             run.m.ocpcomm4.itest = 50;
         }},
        {"boundary points of an unstructured subdomain", 5,
         [](Case& run, Rng& r) {
             set_boundaries(run, r);
             run.m.m_parall.parll = true;
             run.m.ocpcomm4.itest = 60;
         }},
        {"surfbeat in one dimension", 2,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swcomm3.alpc = 0.F;
         }},
        {"surfbeat, nonstationary", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swcomm3.nstatc = 1;
         }},
        {"surfbeat, first COMPUTE", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swaniem.ntf = -1;
             set_west_boundary(run, r);
         }},
        {"surfbeat, second COMPUTE", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swcomm3.ncompt = 2;
         }},
        {"surfbeat, third COMPUTE", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swcomm3.ncompt = 3;
         }},
        {"surfbeat on a curvilinear grid", 3, surfbeat},
        {"surfbeat on a turned grid", 1,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swcomm3.alpc = 0.25F;
         }},
        {"surfbeat with radiated FIG energy", 0,
         [&surfbeat, &obstacles](Case& run, Rng& r) {
             surfbeat(run, r);
             obstacles(run, r, 2, true);
             run.m.m_obsta.obstdone = true;
         }},
        {"surfbeat, boundary not west only", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swaniem.ntf = -1;
             set_bgridp(run, run.m.swcomm3.myc + 1, r);
         }},
        {"surfbeat, boundary not west", 0,
         [&surfbeat](Case& run, Rng& r) {
             surfbeat(run, r);
             run.m.swaniem.ntf = -1;
             run.m.m_bndspec.alobnd = false;
             const int myc = run.m.swcomm3.myc;
             set_bgridp(run, myc, r);
             for (int ii = 1; ii <= myc; ++ii) {
                 const std::size_t entry = 6 * static_cast<std::size_t>(ii - 1);
                 run.bgridp[entry] = run.kgrpnt[(static_cast<std::size_t>(ii) *
                                                 static_cast<std::size_t>(run.m.swcomm3.mxc)) -
                                                1];
                 run.bgridp[entry + 1] = 1;
             }
         }},
    };
    for (const Message& message : messages) {
        const Grid& grid = kGrids.at(message.grid);
        Case run = make(grid, coin(rng), rng);
        draw_settings(run.m, rng);
        model::Ocpcomm4& o4 = run.m.ocpcomm4;
        o4.printf = kPrintUnit;
        o4.prtest = kPrintUnit;
        o4.screen = kPrintUnit;
        // Errors up to level 3 go to PRINT alone.
        o4.maxerr = 3;
        message.change(run, rng);
        compare(run, message.what, &print.io());
        const auto [port, reference] = print.appended();
        EXPECT_EQ(port, reference) << message.what;
        EXPECT_FALSE(port.empty()) << message.what;
    }
}

TEST(Swprep, Surfbeat) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::array<Grid, 2> grids = {{
        {"regular", 1, false, false, 0.F},
        {"regular subdomain", 1, true, false, 0.F},
    }};
    for (const Grid& grid : grids) {
        for (int draw = 0; draw < 24; ++draw) {
            const bool fulcir = coin(rng);
            Case run = make(grid, fulcir, rng);
            model::Modules& m = run.m;
            model::Swcomm3& c3 = m.swcomm3;
            draw_settings(m, rng);
            c3.lsrfb = true;
            // Without the notes on the first and second COMPUTE, which need
            // the I/O runtime.
            c3.ncompt = integer(rng, 0, 2);
            if (c3.ncompt == 1) {
                m.swaniem.ntf = pick(rng, {0, 1, 5});
            } else if (c3.ncompt == 2) {
                m.swaniem.ntf = pick(rng, {-9, -1, 0});
            } else {
                m.swaniem.ntf = pick(rng, {-9, -1, 0, 3});
            }
            const int count = integer(rng, 0, 2);
            if (count > 0) {
                m.m_obsta.fobstac.clear();
                for (int n = 0; n < count; ++n) {
                    m.m_obsta.fobstac.push_back(obstacle(rng, false));
                }
                c3.numobs = count;
                m.m_obsta.obstdone = true;
            }
            if (m.swaniem.ntf < 0) {
                set_west_boundary(run, rng);
            } else if (coin(rng)) {
                set_boundaries(run, rng);
            }
            c3.nstatc = 0;
            c3.nstatm = 0;
            compare(run, describe(grid, fulcir, draw) + ", NCOMPT " + std::to_string(c3.ncompt) +
                             ", NTF " + std::to_string(m.swaniem.ntf));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
