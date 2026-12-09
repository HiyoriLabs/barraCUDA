// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPRSET against the reference: the settings it prints on PRINTF for
// regular, curvilinear and unstructured grids with each propagation scheme,
// in one and two dimensions, with either direction convention and with the
// bins of the surfbeat model; the SIP solver; each option of the
// quadruplets, and of the triads with their biphase, directional width and
// transfer function; Bragg and QC scattering; each option of bottom
// friction, vegetation, turbulence, mud and sea ice; each whitecapping
// option, in the third and fourth generation; each wind drag and wind input;
// each surf breaking option with set-up and diffraction; and the frequencies
// that ITEST adds, and the trace. The values it prints are random: either
// sign, zero, whole, tiny, huge, subnormal, infinite, not a number, or too
// wide for their field. Those it computes are also at the midpoints where
// E12.4 rounds, which show their last bits.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "output/writers.hpp"
#include "solver/swprset.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swprset_(const float* spcsig, const float* spcdir);

namespace barracuda::swan {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// SWPRSET writes list-directed records, and list-directed WRITE aborts in
// an I/O runtime that does not have it yet. The tests skip until it does.
bool list_write_available() {
    static const bool available = differential::io::run_child([] {
                                      std::array<char, 16> record{};
                                      fortran::write_internal(record, "*") << 1;
                                  }).status == 0;
    return available;
}

class Swprset : public ::testing::Test {
protected:
    void SetUp() override {
        if (!list_write_available()) {
            GTEST_SKIP() << "list-directed WRITE is not available yet";
        }
    }
};

// Random values for SWPRSET to print.
class Values {
public:
    explicit Values(unsigned seed) : rng_(seed) {}

    int pick(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng_); }
    bool logical() { return pick(2) == 1; }
    float between(float low, float high) {
        return std::uniform_real_distribution<float>(low, high)(rng_);
    }

    // Zero of either sign, whole, moderate, infinite or not a number, or
    // any bit pattern: tiny, huge or subnormal.
    float real() {
        switch (pick(12)) {
            case 0:
                return logical() ? 0.F : -0.F;
            case 1:
                return static_cast<float>(pick(2001) - 1000);
            case 2:
                return pick(3) == 0 ? kNaN : (logical() ? kInf : -kInf);
            case 3:
            case 4:
            case 5:
                return between(-100.F, 100.F);
            default:
                return std::bit_cast<float>(bits());
        }
    }

    // Small, or of any size.
    int integer() { return logical() ? pick(2001) - 1000 : std::bit_cast<int>(bits()); }

private:
    std::uint32_t bits() { return static_cast<std::uint32_t>(rng_()); }

    std::mt19937 rng_;
};

// SWPRSET's inputs.
struct Config {
    model::Modules m{};
    std::vector<float> spcsig;
    std::vector<float> spcdir;
};

template <typename A>
void fill(A& a, Values& v) {
    for (fortran::Index k = 1; k <= A::kSize; ++k) {
        a(k) = v.real();
    }
}

// MSC bins with random frequencies.
void set_msc(Config& c, int msc, Values& v) {
    c.m.swcomm3.msc = msc;
    c.spcsig.resize(static_cast<std::size_t>(msc));
    for (float& sigma : c.spcsig) {
        sigma = v.real();
    }
}

// A run whose printed values are random and whose processes are all off.
// Tests switch on what they cover.
Config random_config(Values& v) {
    Config c;
    model::Modules& m = c.m;
    auto& c4 = m.ocpcomm4;
    c4.prtest = 32;
    c4.printf = 33;
    // Not 6: neither side may write to standard output.
    c4.screen = 34;
    c4.itest = 1;
    m.m_parall.iammaster = true;
    m.swcomm2.optg = 1;
    m.swcomm4.propsc = 1;
    auto& c3 = m.swcomm3;
    c3.igen = 3;
    for (int* k : {&c3.mxc, &c3.myc, &c3.mcgrd, &c3.mtc, &c3.nstatc, &c3.itermx, &c3.itfre,
                   &c3.irefr, &m.swaniem.ntf}) {
        *k = v.integer();
    }
    for (float* x :
         {&c3.dx,    &c3.dy,    &c3.ddir,  &c3.degrad,  &c3.slow,   &c3.shig,   &c3.grav,
          &c3.rho,   &c3.u10,   &c3.wdic,  &c3.icewind, &c3.wlev,   &c3.depmin, &c3.a1sds,
          &c3.a2sds, &c3.p1sds, &c3.p2sds, &c3.cdsv,    &c3.wndscl, &c3.cdfac,  &m.swaniem.dfiem}) {
        *x = v.real();
    }
    fill(c3.pwtail, v);
    fill(c3.pnums, v);
    fill(c3.pquad, v);
    fill(c3.ptriad, v);
    fill(c3.pbrag, v);
    fill(c3.pscat, v);
    fill(c3.pbot, v);
    fill(c3.pturbv, v);
    fill(c3.pmud, v);
    fill(c3.psice, v);
    fill(c3.pwcap, v);
    fill(c3.psurf, v);
    fill(c3.psetup, v);
    fill(c3.pdiffr, v);
    fill(c3.pwind, v);
    // What SWPRSET converts to INTEGER: within range, and halves for NINT.
    c3.pnums(8) = 2.F;
    c3.pnums(13) = static_cast<float>(v.pick(2001) - 1000);
    c3.pnums(14) = static_cast<float>(v.pick(2001) - 1000);
    c3.pdiffr(2) = static_cast<float>(v.pick(4001) - 2000) / 2.F;
    c3.bnaut = v.logical();
    c3.fulcir = v.logical();
    c3.upwards = v.logical();
    c3.vector_tau = v.logical();
    c3.true_u10 = v.logical();
    m.swaniem.sflog = v.logical();
    m.m_snl3.tcoll = v.logical();
    set_msc(c, 1 + v.pick(40), v);
    c3.mdc = 1 + v.pick(72);
    c.spcdir.resize(static_cast<std::size_t>(c3.mdc) * 6);
    for (float& x : c.spcdir) {
        x = v.real();
    }
    return c;
}

// Runs SWPRSET for each configuration in turn, the reference's and then the
// port's in one child, expects the same files and modules, and returns what
// the reference wrote.
testing::Written expect_same(std::vector<Config>& configs, const std::string& name) {
    std::vector<model::Modules> after(configs.size());
    testing::Written written = testing::compare_writers(
        name,
        [&] {
            for (std::size_t i = 0; i < configs.size(); ++i) {
                differential::store(configs[i].m);
                swprset_(configs[i].spcsig.data(), configs[i].spcdir.data());
                differential::load(after[i]);
            }
        },
        [&](fortran::Io& io) {
            for (Config& c : configs) {
                swprset(c.m, io, c.spcsig.data(), c.spcdir.data());
            }
        },
        [&] {
            std::string text;
            for (std::size_t i = 0; i < configs.size(); ++i) {
                text += testing::joined(differential::differences(configs[i].m, after[i]));
            }
            return text;
        });
    EXPECT_EQ(written.differences, "");
    return written;
}

// What the reference wrote on unit n.
std::string unit(const testing::Written& written, int n) {
    const auto file = written.files.find("fort." + std::to_string(n));
    return file == written.files.end() ? std::string() : file->second;
}

// Expects text to have each of the parts.
void expect_text(const std::string& text, std::initializer_list<std::string_view> parts) {
    for (const std::string_view part : parts) {
        EXPECT_NE(text.find(part), std::string::npos) << part;
    }
}

// Expects text to have a line of start and a field of 12 characters, E12.4
// or I12, or of start, a field, after and another field: one FORMAT of
// SWPRSET, which tests tell apart by the fields that follow start.
void expect_line(const std::string& text, std::string_view start, std::string_view after = {}) {
    const std::size_t field = 12;
    const std::size_t length = start.size() + field + (after.empty() ? 0 : after.size() + field);
    std::size_t begin = 0;
    while (begin < text.size()) {
        std::size_t end = text.find('\n', begin);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string_view line = std::string_view(text).substr(begin, end - begin);
        if (line.size() == length && line.starts_with(start) &&
            line.substr(start.size() + field, after.size()) == after) {
            return;
        }
        begin = end + 1;
    }
    ADD_FAILURE() << "no line of '" << start << "' and '" << after << "'";
}

// The number of times part is in text.
int count(const std::string& text, std::string_view part) {
    int n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos;
         at = text.find(part, at + part.size())) {
        ++n;
    }
    return n;
}

// The surfbeat model: off; reflected waves in bins of a constant df, or of
// a constant df/f; bound waves; reflected waves without bins.
void set_surfbeat(model::Modules& m, int mode, Values& v) {
    m.swcomm3.lsrfb = mode > 0;
    m.swaniem.sflog = mode == 2;
    if (mode == 1 || mode == 2) {
        m.swaniem.ntf = 1 + v.pick(100);
    } else if (mode == 3) {
        m.swaniem.ntf = -1 - v.pick(100);
    } else if (mode == 4) {
        m.swaniem.ntf = 0;
    }
}

// The grid sizes and spatial steps of regular and curvilinear grids, or
// none for unstructured ones; each scheme; one and two dimensions; either
// convention; the bins of the surfbeat model or df/f, also of typical
// frequencies; and the accuracy criteria of each kind.
TEST_F(Swprset, Grids) {
    Values v(1);
    std::vector<Config> configs;
    int n = 0;
    for (const int optg : {1, 3, 5}) {
        for (const int propsc : {0, 1, 2, 3}) {
            for (int surfbeat = 0; surfbeat < 5; ++surfbeat, ++n) {
                Config c = random_config(v);
                auto& c3 = c.m.swcomm3;
                c.m.swcomm2.optg = optg;
                c.m.swcomm4.propsc = propsc;
                set_surfbeat(c.m, surfbeat, v);
                c3.oned = n % 2 == 1;
                c3.bnaut = n % 3 == 1;
                c3.pnums(21) = std::array{0.F, 1.F, 2.F, kNaN}[static_cast<std::size_t>(n % 4)];
                if (n % 3 == 0) {
                    c3.slow = v.between(0.1F, 0.5F);
                    c3.shig = v.between(3.F, 10.F);
                    c3.degrad = 0.017453292F;
                    c3.ddir = 0.17453292F;
                }
                configs.push_back(std::move(c));
            }
        }
    }
    const std::string printed = unit(expect_same(configs, "grids"), 33);
    expect_text(printed,
                {"One-dimensional mode of SWAN is activated",
                 " The nautical  convention for wind and wave directions is used",
                 " The Cartesian convention for wind and wave directions is used",
                 " Scheme for geographic propagation is BSBT  \n",
                 " Scheme for geographic propagation is SORDUP\n",
                 " Scheme for geographic propagation is S&L   \n", "Surfbeat (IEM) is off"});
    expect_line(printed, " Gridresolution       : MXC    ", " MYC   ");
    expect_line(printed, " Gridresolution       : MSC    ", " MDC   ");
    expect_line(printed, " Spatial step         : DX     ", " DY    ");
    expect_line(printed, " Spectral bin         : df     ", " DDIR  ");
    expect_line(printed, " Spectral bin         : df/f   ", " DDIR  ");
    expect_line(printed, " Scheme geogr. space  : PROPSC ", " ICMAX ");
    expect_line(printed, "                      : DHOVAL ", " DTOVAL");
    expect_line(printed, "                      : DHABS  ", " CURVAT");
    expect_line(printed, " Surfbeat (bound)     : DF     ");
    expect_line(printed, " Surfbeat (reflected) : DF     ", " NTF   ");
}

// The SIP solver, for depths that change in time or a current, when
// INT(PNUMS(8)) is 1; the current on and off.
TEST_F(Swprset, Solver) {
    Values v(2);
    std::vector<Config> configs;
    for (const bool dyndep : {false, true}) {
        for (const int icur : {-1, 0, 1, 2}) {
            for (const float solver : {1.F, 1.9F, 0.9F, 2.F, -1.F}) {
                Config c = random_config(v);
                c.m.swcomm2.dyndep = dyndep;
                c.m.swcomm3.icur = icur;
                c.m.swcomm3.pnums(8) = solver;
                configs.push_back(std::move(c));
            }
        }
    }
    const std::string printed = unit(expect_same(configs, "solver"), 33);
    expect_text(printed, {" Solver is SIP", " Current is  on\n", " Current is off\n"});
    expect_line(printed, "                      : EPS2   ", " OUTPUT");
    expect_line(printed, "                      : NITER  ");
    EXPECT_EQ(count(printed, "Solver is SIP"), 10);
}

// Each quadruplet option, with its parameters or without, and off in each
// generation.
TEST_F(Swprset, Quadruplets) {
    Values v(3);
    std::vector<Config> configs;
    for (const int iquad : {0, 1, 2, 3, 4, 6, 8, 51}) {
        for (const int igen : {1, 2, 3, 4}) {
            Config c = random_config(v);
            c.m.swcomm3.iquad = iquad;
            c.m.swcomm3.igen = igen;
            configs.push_back(std::move(c));
        }
    }
    const std::string printed = unit(expect_same(configs, "quadruplets"), 33);
    expect_text(printed, {"Quadruplets is off"});
    expect_line(printed, " Quadruplets          : IQUAD  ");
    expect_line(printed, "                      : LAMBDA ", " CNL4  ");
    expect_line(printed, "                      : CSH1   ", " CSH2  ");
    expect_line(printed, "                      : CSH3   ");
    expect_line(printed, " Maximum Ursell nr for Snl4 :  ");
    EXPECT_EQ(count(printed, " Quadruplets          : IQUAD  "), 28);
    EXPECT_EQ(count(printed, "                      : LAMBDA "), 16);
    EXPECT_EQ(count(printed, "Quadruplets is off"), 3);
}

// Each triad option with each biphase: the parameters of each, the
// directional integration width of a full circle, of a sector, given or
// not a number, the collinear approximation, the noncollinear effects of
// DCTA, and each transfer function.
TEST_F(Swprset, Triads) {
    Values v(4);
    std::vector<Config> configs;
    int n = 0;
    for (const int itriad : {0, 1, 2, 3, 4, 5, 11}) {
        for (const int ibiph : {0, 1, 2, 3}) {
            for (int width = 0; width < 5; ++width, ++n) {
                Config c = random_config(v);
                auto& c3 = c.m.swcomm3;
                c3.itriad = itriad;
                c3.ibiph = ibiph;
                c3.fulcir = width == 0;
                c3.ptriad(8) =
                    std::array{-1.F, -1.F, v.real(), 0.F, kNaN}[static_cast<std::size_t>(width)];
                c3.ptriad(10) = static_cast<float>(n % 6);
                c.m.m_snl3.tcoll = n % 2 == 1;
                configs.push_back(std::move(c));
            }
        }
    }
    const std::string printed = unit(expect_same(configs, "triads"), 33);
    expect_text(
        printed,
        {"extended LTA is employed", "SPB (Becq-Girard et al, 1999) is employed",
         "FTIM is employed with parametrized biphase", "DCTA (Booij et al, 2009) is employed",
         "LTA (Eldeberky, 1996) is employed", " Directional integration width:  0.3600E+03\n",
         "Original collinear approximation is used", "Noncollinear effects are included",
         "Triads is off", "Biphase based on Eldeberky (1996)",
         "Biphase based on Saprykina et al. (2017)", "Biphase based on De Wit (2022)",
         " Transfer function based on Freilich and Guza (1984)\n",
         " Transfer function based on Madsen and Sorensen (1993)\n",
         " Transfer function based on Bredmose et al (2005)\n",
         " Transfer function based on Akrish et al (2024)\n"});
    expect_line(printed, " Triads               : ITRIAD ", " TRFAC ");
    expect_line(printed, "                      : CUTFR  ", " URCRI ");
    expect_line(printed, "                      : URCRI  ");
    expect_line(printed, "                      : POWER  ", " URCRI ");
    expect_line(printed, "                      : CUTFR  ", " LPAR  ");
    expect_line(printed, "                      : LPAR   ");
    expect_line(printed, "                      : POWER  ", " LPAR  ");
    expect_line(printed, "                      : CUTFR  ");
    expect_line(printed, "                      : POWER  ");
    expect_line(printed, " Minimum Ursell nr for Snl3 :  ");
    expect_line(printed, " Directional integration width:");
    EXPECT_EQ(count(printed, "Noncollinear effects are included"), 10);
}

// Bragg scattering on and off, each QC scattering, and QMAX, the minimum of
// PSCAT(1) and PSCAT(2) as the reference computes it for zeros of either
// sign and for not a number.
TEST_F(Swprset, Scattering) {
    Values v(5);
    std::vector<Config> configs;
    for (const int ibrag : {0, 1, 2}) {
        for (const int iqcm : {0, 1, 2, 3}) {
            Config c = random_config(v);
            c.m.swcomm3.ibrag = ibrag;
            c.m.swcomm3.iqcm = iqcm;
            configs.push_back(std::move(c));
        }
    }
    for (const auto& [first, second] :
         std::initializer_list<std::pair<float, float>>{{0.F, -0.F},
                                                        {-0.F, 0.F},
                                                        {kNaN, 1.F},
                                                        {1.F, kNaN},
                                                        {1.F, 2.F},
                                                        {2.F, 1.F},
                                                        {-kInf, kInf}}) {
        Config c = random_config(v);
        c.m.swcomm3.iqcm = 1;
        c.m.swcomm3.pscat(1) = first;
        c.m.swcomm3.pscat(2) = second;
        configs.push_back(std::move(c));
    }
    const std::string printed = unit(expect_same(configs, "scattering"), 33);
    expect_text(printed, {"Bragg scattering is off", "QC scattering due to medium variations",
                          "Wave-current interaction", "QC scattering is off"});
    expect_line(printed, " Bragg scattering     : IBRAG  ", " CUTOFF");
    expect_line(printed, " QC source term       : QMAX   ");
}

// Each option of bottom friction and vegetation, turbulence and mud on and
// off, and each option of sea ice.
TEST_F(Swprset, Dissipation) {
    Values v(6);
    std::vector<Config> configs;
    int n = 0;
    for (int ibot = 0; ibot <= 6; ++ibot) {
        for (int iveg = 0; iveg <= 2; ++iveg, ++n) {
            Config c = random_config(v);
            auto& c3 = c.m.swcomm3;
            c3.ibot = ibot;
            c3.iveg = iveg;
            c3.iturbv = n % 3;
            c3.imud = (n / 3) % 3;
            c3.iice = n % 8;
            configs.push_back(std::move(c));
        }
    }
    const std::string printed = unit(expect_same(configs, "dissipation"), 33);
    expect_text(printed, {"Bottom friction is off", " Vegetation due to Dalrymple (1984)\n",
                          " Vegetation due to Jacobsen et al. (2019)\n", "Vegetation is off",
                          "Turbulence is off", "Fluid mud is off", "Sea ice: CTGA with CICE\n",
                          "Sea ice: CTGA with CICE ADCICE\n", "Sea ice: R19 with parameters:\n",
                          "C0 :: ", "C6 :: ", "Sea ice: D15 with parameter:\n",
                          "Sea ice: M18 with parameter:\n", "Sea ice: R21B with parameters:\n",
                          " Chf=", " npf=", "Dissipation by sea ice is off"});
    expect_line(printed, " Collins (`72)        : CFW    ", " CFC   ");
    expect_line(printed, " Madsen et al. (`84)  : MF     ", " KN    ");
    expect_line(printed, " JONSWAP (`73)        : GAMMA  ");
    expect_line(printed, " JONSWAP (`73)        : GAMMA1 ", " GAMMA2");
    expect_line(printed, "                      : DSPR1  ", " DSPR2 ");
    expect_line(printed, " RIPPLES (`07)        : CF     ");
    expect_line(printed, " Turbulent viscosity  : CTB    ", " TBCUR ");
    expect_line(printed, " Mud Ng (2000)        : RHOM   ", " KINVIS");
}

// Each whitecapping option, with the current-induced whitecapping of
// Alves-Banner on and off, and whitecapping off in each generation.
TEST_F(Swprset, Whitecapping) {
    Values v(7);
    std::vector<Config> configs;
    for (int iwcap = 0; iwcap <= 8; ++iwcap) {
        for (const int igen : {3, 4}) {
            for (const int iwccur : {0, 1}) {
                Config c = random_config(v);
                auto& c3 = c.m.swcomm3;
                c3.iwcap = iwcap;
                c3.igen = igen;
                c3.iwccur = iwccur;
                if (iwccur == 1) {
                    c3.wndscl = v.between(-999.F, 9999.F);
                    c3.cdfac = v.between(-9.F, 99.F);
                }
                configs.push_back(std::move(c));
            }
        }
    }
    const std::string printed = unit(expect_same(configs, "whitecapping"), 33);
    expect_text(
        printed,
        {" W-cap Komen (`84)    : EMPCOF (CDS2): ", " W-cap Komen (`84)    : APM (STPM)   : ",
         " W-cap Komen (`84)    : POWST        : ", " W-cap Komen (`84)    : DELTA        : ",
         " W-cap Komen (`84)    : POWK         : ", " Babanin Sds:  concave up behavior   : ",
         " DBYB Sin: tau calculated from vector: ", " DBYB Sin: true U10 used             : ",
         " DBYB Sin: U10PROXY = ", " DBYB Sin: factor on Cdrag to counter wind bias:",
         "Whitecapping is off"});
    expect_line(printed, " W-cap Janssen (`90)  : CFJANS ", " DELTA ");
    expect_line(printed, " W-cap Longuet-Higgins: CFLHIG ");
    expect_line(printed, " W-cap Battjes/Janssen: BJSTP  ", " BJALF ");
    expect_line(printed, "                      : KCONV  ");
    expect_line(printed, " W-cap Alves-Banner   : CDS2   ", " BR    ");
    expect_line(printed, " current-induced W-cap: CDS3   ");
    expect_line(printed, " W-cap Babanin        : A1     ", " A2    ");
    expect_line(printed, "                      : P1     ", " P2    ");
    expect_line(printed, "                      : CDSV   ");
    EXPECT_EQ(count(printed, " current-induced W-cap: CDS3   "), 2);
    EXPECT_EQ(count(printed, "Whitecapping is off"), 4);
}

// Each wind drag and each wind input, with wind and without.
TEST_F(Swprset, Wind) {
    Values v(8);
    std::vector<Config> configs;
    for (const int iwind : {0, 1, 2, 3, 4, 5, 8}) {
        for (int idrag = 0; idrag <= 7; ++idrag) {
            Config c = random_config(v);
            c.m.swcomm3.iwind = iwind;
            c.m.swcomm3.idrag = idrag;
            configs.push_back(std::move(c));
        }
    }
    const std::string printed = unit(expect_same(configs, "wind"), 33);
    expect_text(printed, {"Wind drag is Wu", "Wind drag is fit", "Wind drag is swell",
                          "Wind drag is Hwang", "Wind drag is Fan", "Wind drag is ECMWF",
                          "Snyder/Komen wind input", "Janssen wind input",
                          "Yan/Westhuysen wind input", "DBYB/Tsagareli/Rogers wind input"});
    EXPECT_EQ(count(printed, "Wind drag is Wu"), 6);
}

// Each surf breaking option, set-up and diffraction on and off, in the
// third and fourth generation, with the wind parameters of the third.
TEST_F(Swprset, Breaking) {
    Values v(9);
    std::vector<Config> configs;
    for (int isurf = 0; isurf <= 8; ++isurf) {
        for (const int lsetup : {0, 1}) {
            for (const int idiffr : {0, 1}) {
                for (const int igen : {3, 4}) {
                    Config c = random_config(v);
                    auto& c3 = c.m.swcomm3;
                    c3.isurf = isurf;
                    c3.lsetup = lsetup;
                    c3.idiffr = idiffr;
                    c3.igen = igen;
                    configs.push_back(std::move(c));
                }
            }
        }
    }
    const std::string printed = unit(expect_same(configs, "breaking"), 33);
    expect_text(printed, {"Surf breaking is off", "Set-up is off", "Diffraction is off"});
    expect_line(printed, " Battjes&Janssen (`78): ALPHA  ", " GAMMA ");
    expect_line(printed, " Nelson (`94)         : ALPHA  ", " GAMmin");
    expect_line(printed, "                        GAMmax ");
    expect_line(printed, " Ruessink et al (2003): ALPHA  ", " A     ");
    expect_line(printed, "                        B      ");
    expect_line(printed, " Thornton&Guza (`83)  : ALPHA  ", " GAMMA ");
    expect_line(printed, "                        N      ");
    expect_line(printed, " beta-kd (2013)       : ALPHA  ", " GAMMA0");
    expect_line(printed, "                        A1     ", " A2    ");
    expect_line(printed, "                        A3     ");
    expect_line(printed, " Surf asymmetry       : ALPHA  ", " GAMMA0");
    expect_line(printed, "                        A      ");
    expect_line(printed, " Set-up               : SUPCOR ");
    expect_line(printed, " Diffraction          : SMPAR  ", " SMNUM ");
    expect_line(printed, " Janssen (`89,`90)    : ALPHA  ", " KAPPA ");
    expect_line(printed, " Janssen (`89,`90)    : RHOA   ", " RHOW  ");
    expect_line(printed, " 1st and 2nd gen. wind: CF10   ", " CF20  ");
    expect_line(printed, "                      : LIM_PM ");
    EXPECT_EQ(count(printed, "Set-up is off"), 18);
    EXPECT_EQ(count(printed, " 1st and 2nd gen. wind: CF10   "), 36);
}

// The frequencies that ITEST above 2 lists, also of one bin, whose df/f
// divides by zero; and the trace, on PRTEST and on SCREEN unless that is
// PRINTF or this is not the master, which ends after ITRACE calls.
TEST_F(Swprset, TestOutput) {
    Values v(10);
    std::vector<Config> configs;
    for (const int itest : {0, 1, 2, 3, 30}) {
        for (const int msc : {1, 2, 36}) {
            Config c = random_config(v);
            c.m.ocpcomm4.itest = itest;
            set_msc(c, msc, v);
            configs.push_back(std::move(c));
        }
    }
    for (int call = 0; call < 6; ++call) {
        Config c = random_config(v);
        auto& c4 = c.m.ocpcomm4;
        c4.ltrace = true;
        c4.itrace = call == 0 ? 0 : 3;
        if (call == 2) {
            c4.screen = c4.printf;
        }
        c.m.m_parall.iammaster = call != 3;
        configs.push_back(std::move(c));
    }
    const testing::Written written = expect_same(configs, "test_output");
    const std::string printed = unit(written, 33);
    EXPECT_EQ(count(printed, " IS and SPCSIG(IS)    :"), 2 * (1 + 2 + 36));
    EXPECT_EQ(count(unit(written, 32), " ++ trace subr: SWPRSET\n"), 4);
    EXPECT_EQ(count(unit(written, 34), " ++ trace subr: SWPRSET\n"), 2);
}

// One of the values halfway between two of E12.4's, d.ddd5 times a power of
// ten from 10^low to 10^high. A result computed to be there prints its last
// bit in its fourth digit.
double midpoint(Values& v, int low, int high) {
    return (1000.5 + v.pick(9000)) * std::pow(10., low - 4 + v.pick(high - low + 1));
}

// What SWPRSET computes, DDIR and the wind direction in degrees, the
// directional integration width of the triads and df/f, each at a midpoint
// of E12.4, where any other order or precision of its operations shows.
TEST_F(Swprset, Rounding) {
    Values v(11);
    std::vector<Config> configs;
    for (int n = 0; n < 128; ++n) {
        Config c = random_config(v);
        auto& c3 = c.m.swcomm3;
        set_surfbeat(c.m, 0, v);
        c3.degrad = v.between(0.001F, 1.F);
        const auto radians = [&](double degrees) {
            return degrees * static_cast<double>(c3.degrad);
        };
        c3.ddir = static_cast<float>(radians(midpoint(v, -2, 3)));
        c3.wdic = static_cast<float>(radians(midpoint(v, -2, 3)));
        c3.itriad = 1;
        c3.ptriad(8) = -1.F;
        c3.fulcir = false;
        c3.mdc = 2 + v.pick(71);
        c.spcdir.resize(static_cast<std::size_t>(c3.mdc) * 6);
        const float first = v.between(-3.F, 3.F);
        c.spcdir.front() = first;
        c.spcdir[static_cast<std::size_t>(c3.mdc) - 1] =
            static_cast<float>(static_cast<double>(first) + radians(midpoint(v, -2, 3)));
        set_msc(c, 6 + v.pick(25), v);
        c3.slow = v.between(0.01F, 1.F);
        c3.shig = static_cast<float>(static_cast<double>(c3.slow) *
                                     std::pow(1. + midpoint(v, 0, 1), c3.msc - 1));
        configs.push_back(std::move(c));
    }
    const std::string printed = unit(expect_same(configs, "rounding"), 33);
    EXPECT_EQ(count(printed, " Spectral bin         : df/f   "), 128);
    EXPECT_EQ(count(printed, " Directional integration width: "), 128);
}

}  // namespace
}  // namespace barracuda::swan
