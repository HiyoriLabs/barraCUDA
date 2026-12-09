// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ERRCHK against the reference: every branch, every message it can issue and
// every setting it changes, from settings set directly, from drawn
// combinations of them, and from the state the reference's SWINIT and SWREAD
// leave after reading each corpus case. MSGERR opens Errfile once in a
// process, so each test runs in a fresh process and each case in a child of
// it. There the reference runs in ref/ and the port in port/, from the same
// state, and they must leave the same module state and the same files, byte
// for byte: the unit of PRINTF and PRTEST, which is not connected, and
// Errfile.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "corpus.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "lists.hpp"
#include "model/modules.hpp"
#include "program/errchk.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void errchk_();
void swinitmpi_();
void swinit_(int* inerr);
void swread_(char* comput, std::size_t comput_len);
// tests/differential/command/swread_scrub.f90.
void swread_scrub();
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp): gfortran's name
extern int __ocpcomm4_MOD_printf;
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp): gfortran's name
extern int __ocpcomm4_MOD_prtest;
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;
using differential::program::join;
using differential::program::kReport;
using differential::program::kUnread;
using differential::program::Rng;

// PRINTF and PRTEST of both sides. The unit is not connected, so the first
// WRITE to it opens fort.9999 in the working directory. SWAN connects the
// files a case keeps open, such as its input fields in time, to free units
// from 21 up (FOR), so a unit such as 30 could be one of them.
constexpr int kPrintf = 9999;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

std::map<std::string, std::string> files(const fs::path& dir) {
    std::map<std::string, std::string> found;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
        found[entry.path().filename().string()] =
            differential::io::file_bytes(entry.path().string());
    }
    return found;
}

std::vector<std::string> names(const std::map<std::string, std::string>& found) {
    std::vector<std::string> list;
    list.reserve(found.size());
    for (const auto& [name, bytes] : found) {
        list.push_back(name);
    }
    return list;
}

// Removes a test's directory. errchk_test/ stays: tests in other processes
// may be creating their directories in it.
void remove_scratch(const fs::path& root) {
    fs::remove_all(root);
}

// Runs ERRCHK of the reference in dir/ref and of the port in dir/port, in a
// child process, from the state prepare leaves in the reference and returns.
void expect_same(const fs::path& dir,
                 const std::function<std::unique_ptr<model::Modules>()>& prepare) {
    for (const char* side : {"ref", "port"}) {
        fs::remove_all(dir / side);
        fs::create_directories(dir / side);
    }
    const differential::io::Exit exit = differential::io::run_child([&] {
        std::unique_ptr<model::Modules> port = prepare();
        fs::current_path(dir / "ref");
        errchk_();
        auto reference = std::make_unique<model::Modules>();
        differential::load(*reference);

        fs::current_path(dir / "port");
        {
            fortran::Io io;
            errchk(*port, io);
        }
        std::cout << kReport << join(differential::differences(*port, *reference));
    });
    EXPECT_EQ(exit.status, 0) << exit.err;
    const std::size_t report = exit.out.find(kReport);
    ASSERT_NE(report, std::string::npos) << exit.out;
    if (exit.out.substr(report + kReport.size()) == kUnread) {
        GTEST_SKIP() << "the reference does not read the case cleanly up to COMPUTE";
    }
    EXPECT_EQ(exit.out.substr(report + kReport.size()), "");

    const std::map<std::string, std::string> reference = files(dir / "ref");
    const std::map<std::string, std::string> port = files(dir / "port");
    EXPECT_EQ(names(port), names(reference));
    for (const auto& [name, bytes] : reference) {
        const auto found = port.find(name);
        if (found != port.end()) {
            EXPECT_EQ(found->second, bytes) << name;
        }
    }
}

// Runs ERRCHK on before in both, stored in the reference.
void expect_same(const fs::path& dir, const model::Modules& before) {
    expect_same(dir, [&] {
        differential::store(before);
        return std::make_unique<model::Modules>(before);
    });
}

// What SWINITMPI, SWINIT and the commands of a stationary third-generation
// run with wind leave in the variables ERRCHK reads, with PRINTF, PRTEST and
// SCREEN on kPrintf. ERRCHK issues no message on it.
std::unique_ptr<model::Modules> baseline() {
    auto m = std::make_unique<model::Modules>();
    model::Ocpcomm4& o4 = m->ocpcomm4;
    o4.printf = kPrintf;
    o4.prtest = kPrintf;
    o4.screen = kPrintf;
    o4.itest = 1;
    o4.maxerr = 1;
    m->m_parall.inode = 1;
    m->m_parall.nproc = 1;
    m->m_parall.iammaster = true;

    model::Swcomm2& c2 = m->swcomm2;
    c2.optg = 1;
    c2.igtype(1) = 1;
    c2.mxg(1) = 40;
    c2.myg(1) = 40;

    model::Swcomm3& c3 = m->swcomm3;
    c3.nstatc = 0;
    c3.rho = 1025.F;
    c3.pwind(16) = 1.28F;
    c3.igen = 3;
    c3.iwind = 5;
    c3.iquad = 2;
    c3.iwcap = 7;
    c3.pwtail(1) = 4.F;
    c3.irefr = 1;
    c3.itfre = 1;
    c3.brescl = true;
    c3.fulcir = true;
    c3.pi = std::numbers::pi_v<float>;
    c3.spdir1 = 0.F;
    c3.spdir2 = 2.F * c3.pi;
    c3.msc = 32;
    c3.slow = 2.F * c3.pi * 0.05F;
    c3.shig = 2.F * c3.pi;
    c3.mxc = 10;
    c3.pnums(1) = 0.01F;
    c3.pnums(2) = -1.F;
    c3.pnums(4) = 99.5F;
    c3.pnums(6) = 0.5F;
    c3.pnums(7) = 0.5F;
    c3.pnums(8) = -999.F;
    c3.pnums(17) = -999.F;
    c3.pnums(20) = 0.1F;
    c3.pnums(21) = 1.F;
    c3.pwcap(1) = 2.36E-5F;
    c3.pwcap(12) = 1.75E-3F;
    c3.ptriad(10) = -1.F;
    c3.pbrag(1) = 5.F;

    model::Swcomm4& c4 = m->swcomm4;
    c4.propss = 2;
    c4.propsn = 3;
    c4.propsc = 1;
    return m;
}

// Fills PWIND, which ERRCHK prints at ITEST 120.
void fill_pwind(model::Modules& m) {
    constexpr std::array<float, 8> kValues = {0.F,    -0.F,       1.28F,  -3.5E-3F,
                                              1.E20F, 0.0001234F, -42.5F, kNan};
    for (int i = 1; i <= model::Swcomm3::mwind; ++i) {
        m.swcomm3.pwind(i) =
            kValues[static_cast<std::size_t>(i) % kValues.size()] * static_cast<float>(i);
    }
}

struct Setting {
    const char* name;
    void (*set)(model::Modules&);
};

// Each check of ERRCHK, on and next to its edge.
const std::vector<Setting>& settings() {
    static const std::vector<Setting> list = {
        {"baseline", [](model::Modules&) {}},
        // The propagation scheme.
        {"nonstationary", [](model::Modules& m) { m.swcomm3.nstatc = 1; }},
        {"mode-unset", [](model::Modules& m) { m.swcomm3.nstatc = -1; }},
        {"sordup-nonstationary",
         [](model::Modules& m) {
             m.swcomm3.nstatc = 1;
             m.swcomm4.propsn = 2;
         }},
        {"sl-stationary", [](model::Modules& m) { m.swcomm4.propss = 3; }},
        {"sl-nonstationary-curvilinear",
         [](model::Modules& m) {
             m.swcomm3.nstatc = 1;
             m.swcomm2.optg = 3;
         }},
        {"sl-mode-unset", [](model::Modules& m) {
             m.swcomm3.nstatc = -1;
             m.swcomm4.propss = 3;
         }},
        // PWIND(9) and PWIND(17) from RHO.
        {"density",
         [](model::Modules& m) {
             m.swcomm3.rho = 1000.F;
             m.swcomm3.pwind(16) = 0.9F;
         }},
        {"density-zero", [](model::Modules& m) { m.swcomm3.rho = 0.F; }},
        // The fourth-generation mode.
        {"fourth-generation", [](model::Modules& m) { m.swcomm3.igen = 4; }},
        {"fourth-generation-clean",
         [](model::Modules& m) {
             model::Swcomm3& c3 = m.swcomm3;
             c3.igen = 4;
             c3.iwind = 0;
             c3.iquad = 0;
             c3.iwcap = 0;
             c3.pwtail(1) = 1.E8F;
             for (int i = 2; i <= 10; ++i) {
                 c3.pwtail(i) = static_cast<float>(i);
             }
         }},
        {"fourth-generation-wind",
         [](model::Modules& m) {
             model::Swcomm3& c3 = m.swcomm3;
             c3.igen = 4;
             c3.iquad = 0;
             c3.iwcap = 0;
         }},
        {"fourth-generation-quadruplets",
         [](model::Modules& m) {
             model::Swcomm3& c3 = m.swcomm3;
             c3.igen = 4;
             c3.iwind = 0;
             c3.iwcap = 0;
         }},
        {"fourth-generation-whitecapping",
         [](model::Modules& m) {
             model::Swcomm3& c3 = m.swcomm3;
             c3.igen = 4;
             c3.iwind = 0;
             c3.iquad = 0;
         }},
        {"fourth-generation-tail-nan",
         [](model::Modules& m) {
             m.swcomm3.igen = 4;
             m.swcomm3.pwtail(1) = kNan;
         }},
        {"fourth-generation-spherical",
         [](model::Modules& m) {
             m.swcomm3.igen = 4;
             m.swcomm4.kspher = 1;
         }},
        {"fourth-generation-setup",
         [](model::Modules& m) {
             m.swcomm3.igen = 4;
             m.swcomm3.lsetup = 1;
         }},
        {"fourth-generation-diffraction",
         [](model::Modules& m) {
             m.swcomm3.igen = 4;
             m.swcomm3.idiffr = 1;
         }},
        {"fourth-generation-obsolete-accuracy",
         [](model::Modules& m) {
             m.swcomm3.igen = 4;
             m.swcomm3.pnums(21) = 0.F;
         }},
        // Whitecapping and wind input.
        {"whitecapping-unknown", [](model::Modules& m) { m.swcomm3.iwcap = 9; }},
        {"whitecapping-unknown-99", [](model::Modules& m) { m.swcomm3.iwcap = 99; }},
        {"whitecapping-unknown-100", [](model::Modules& m) { m.swcomm3.iwcap = 100; }},
        {"g3-without-komen",
         [](model::Modules& m) {
             m.swcomm3.iwind = 3;
             m.swcomm3.iwcap = 2;
         }},
        {"g3-with-komen",
         [](model::Modules& m) {
             m.swcomm3.iwind = 3;
             m.swcomm3.iwcap = 1;
         }},
        {"yan-without-komen", [](model::Modules& m) { m.swcomm3.iwcap = 3; }},
        {"yan-with-komen", [](model::Modules& m) { m.swcomm3.iwcap = 1; }},
        {"alves-banner-without-yan", [](model::Modules& m) { m.swcomm3.iwind = 2; }},
        {"babanin-dissipation", [](model::Modules& m) { m.swcomm3.iwcap = 8; }},
        {"babanin-input",
         [](model::Modules& m) {
             m.swcomm3.iwind = 8;
             m.swcomm3.iwcap = 1;
         }},
        {"babanin-both",
         [](model::Modules& m) {
             m.swcomm3.iwind = 8;
             m.swcomm3.iwcap = 8;
         }},
        {"janssen-without",
         [](model::Modules& m) {
             m.swcomm3.iwind = 4;
             m.swcomm3.iwcap = 1;
         }},
        {"janssen-with",
         [](model::Modules& m) {
             m.swcomm3.iwind = 4;
             m.swcomm3.iwcap = 2;
         }},
        // Quasi-coherent scattering.
        {"qc-without-current", [](model::Modules& m) { m.swcomm3.iqcm = 2; }},
        {"qc-with-current",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 2;
             m.swcomm3.icur = 1;
         }},
        {"qc-diffraction",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.idiffr = 1;
         }},
        {"qc-refraction",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(17) = -1.F;
         }},
        {"qc-refraction-truncated",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(17) = -1.9F;
         }},
        {"qc-refraction-near",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(17) = -0.9F;
         }},
        {"qc-refraction-nan",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(17) = kNan;
         }},
        {"refraction-without-qc", [](model::Modules& m) { m.swcomm3.pnums(17) = -1.F; }},
        {"qc-frequency-scheme",
         [](model::Modules& m) {
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(8) = 1.F;
         }},
        {"frequency-scheme-truncated", [](model::Modules& m) { m.swcomm3.pnums(8) = -999.9F; }},
        {"frequency-scheme-set", [](model::Modules& m) { m.swcomm3.pnums(8) = 0.5F; }},
        {"frequency-scheme-huge", [](model::Modules& m) { m.swcomm3.pnums(8) = 3.E9F; }},
        // Schemes in the presence of a current.
        {"current-explicit-theta",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.pnums(6) = 0.F;
         }},
        {"current-explicit-sigma",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.pnums(7) = 0.F;
         }},
        {"current-explicit-negative-zero",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.pnums(6) = -0.F;
             m.swcomm3.pnums(7) = -0.F;
         }},
        {"current-explicit-qc",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.iqcm = 1;
             m.swcomm3.pnums(6) = 0.F;
             m.swcomm3.pnums(7) = 0.F;
         }},
        {"current-other",
         [](model::Modules& m) {
             m.swcomm3.icur = 2;
             m.swcomm3.pnums(6) = 0.F;
         }},
        // The stopping criterion and the triad transfer function.
        {"stopping-triads",
         [](model::Modules& m) {
             m.swcomm3.itriad = 3;
         }},
        {"stopping-qc", [](model::Modules& m) { m.swcomm3.iqcm = 1; }},
        {"stopping-set", [](model::Modules& m) { m.swcomm3.pnums(2) = 0.02F; }},
        {"stopping-nan", [](model::Modules& m) { m.swcomm3.pnums(2) = kNan; }},
        {"triads-spb", [](model::Modules& m) { m.swcomm3.itriad = 2; }},
        {"triads-lta", [](model::Modules& m) { m.swcomm3.itriad = 11; }},
        {"triads-other", [](model::Modules& m) { m.swcomm3.itriad = 1; }},
        {"triads-set",
         [](model::Modules& m) {
             m.swcomm3.itriad = 1;
             m.swcomm3.ptriad(10) = 3.F;
         }},
        {"triads-nan",
         [](model::Modules& m) {
             m.swcomm3.itriad = 2;
             m.swcomm3.ptriad(10) = kNan;
         }},
        // Vegetation and rescaling.
        {"vegetation-jacobsen-current",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.iveg = 2;
         }},
        {"vegetation-other-current",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.iveg = 1;
         }},
        {"vegetation-jacobsen", [](model::Modules& m) { m.swcomm3.iveg = 2; }},
        {"narrow-spectrum", [](model::Modules& m) { m.swcomm3.lspnar = true; }},
        {"narrow-spectrum-no-rescaling",
         [](model::Modules& m) {
             m.swcomm3.lspnar = true;
             m.swcomm3.brescl = false;
         }},
        // The REPeating option.
        {"repeating", [](model::Modules& m) { m.swcomm4.kreptx = 1; }},
        {"repeating-curvilinear",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm2.optg = 3;
         }},
        {"repeating-unstructured",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm2.optg = 5;
         }},
        {"repeating-bsbt-narrow",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm4.propss = 1;
             m.swcomm3.mxc = 0;
         }},
        {"repeating-bsbt-wide",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm4.propss = 1;
             m.swcomm3.mxc = 1;
         }},
        {"repeating-sordup-narrow",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm3.mxc = 1;
         }},
        {"repeating-sordup-wide",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm3.mxc = 2;
         }},
        {"repeating-sl-narrow",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm3.nstatc = 1;
             m.swcomm3.mxc = 2;
         }},
        {"repeating-sl-wide",
         [](model::Modules& m) {
             m.swcomm4.kreptx = 1;
             m.swcomm3.nstatc = 1;
             m.swcomm3.mxc = 3;
         }},
        // Quadruplets.
        {"quadruplets-current",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.iquad = 1;
         }},
        {"quadruplets-current-per-iteration",
         [](model::Modules& m) {
             m.swcomm3.icur = 1;
             m.swcomm3.iquad = 3;
         }},
        {"g3-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.iwind = 3;
             m.swcomm3.iwcap = 1;
             m.swcomm3.iquad = 0;
         }},
        {"janssen-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.iwind = 4;
             m.swcomm3.iwcap = 2;
             m.swcomm3.iquad = 0;
         }},
        {"babanin-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.iwind = 8;
             m.swcomm3.iwcap = 8;
             m.swcomm3.iquad = 0;
         }},
        {"sector-narrow",
         [](model::Modules& m) {
             m.swcomm3.fulcir = false;
             m.swcomm3.spdir1 = 1.F;
             m.swcomm3.spdir2 = 1.2F;
         }},
        {"sector-edge",
         [](model::Modules& m) {
             m.swcomm3.fulcir = false;
             m.swcomm3.spdir2 = m.swcomm3.pi / 12.F;
         }},
        {"sector-wide",
         [](model::Modules& m) {
             m.swcomm3.fulcir = false;
             m.swcomm3.spdir2 = 1.F;
         }},
        {"sector-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.fulcir = false;
             m.swcomm3.spdir2 = 0.1F;
             m.swcomm3.iquad = 0;
         }},
        {"quadruplets-without-wind",
         [](model::Modules& m) {
             m.swcomm3.iwind = 0;
             m.swcomm3.iwcap = 1;
         }},
        // BIN returns before the checks that follow it, which would all
        // report here.
        {"quadruplets-bin",
         [](model::Modules& m) {
             m.ocpcomm4.itest = 120;
             model::Swcomm3& c3 = m.swcomm3;
             c3.msc = 3;
             c3.ibrag = 1;
             c3.iwcap = 7;
             c3.iquad = 51;
             m.swcomm2.igtype(1) = 2;
             fill_pwind(m);
         }},
        {"bin-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.msc = 3;
             m.swcomm3.iquad = 0;
         }},
        // Bragg scattering.
        {"bragg-irregular",
         [](model::Modules& m) {
             m.swcomm3.ibrag = 1;
             m.swcomm2.igtype(1) = 2;
         }},
        {"bragg-region-large",
         [](model::Modules& m) {
             m.swcomm3.ibrag = 1;
             m.swcomm2.mxg(1) = 10;
             m.swcomm2.myg(1) = 20;
             m.swcomm3.pbrag(1) = 10.5F;
         }},
        {"bragg-region-edge-x",
         [](model::Modules& m) {
             m.swcomm3.ibrag = 1;
             m.swcomm2.mxg(1) = 21;
             m.swcomm2.myg(1) = 10;
             m.swcomm3.pbrag(1) = 10.5F;
         }},
        {"bragg-region-edge-y",
         [](model::Modules& m) {
             m.swcomm3.ibrag = 1;
             m.swcomm2.mxg(1) = 10;
             m.swcomm2.myg(1) = 21;
             m.swcomm3.pbrag(1) = 10.5F;
         }},
        // The limiter.
        {"limiter-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.iquad = 0;
             m.swcomm3.pnums(20) = 99.9F;
         }},
        {"limiter-off-without-quadruplets",
         [](model::Modules& m) {
             m.swcomm3.iquad = 0;
             m.swcomm3.pnums(20) = 100.F;
         }},
        // The frequency resolution under DIA.
        {"dia-coarse", [](model::Modules& m) { m.swcomm3.msc = 12; }},
        {"dia-fine", [](model::Modules& m) { m.swcomm3.msc = 80; }},
        {"dia-near", [](model::Modules& m) { m.swcomm3.msc = 60; }},
        {"dia-one-frequency", [](model::Modules& m) { m.swcomm3.msc = 1; }},
        // df/f between 5% and 5.5% from 10%, which the check still allows.
        {"dia-within-tolerance-above",
         [](model::Modules& m) {
             m.swcomm3.msc = 32;
             m.swcomm3.slow = 1.F;
             m.swcomm3.shig = std::pow(1.152F, 31.F);
         }},
        {"dia-within-tolerance-below",
         [](model::Modules& m) {
             m.swcomm3.msc = 32;
             m.swcomm3.slow = 1.F;
             m.swcomm3.shig = std::pow(1.048F, 31.F);
         }},
        {"dia-iquad-1",
         [](model::Modules& m) {
             m.swcomm3.iquad = 1;
             m.swcomm3.msc = 12;
         }},
        {"dia-iquad-3",
         [](model::Modules& m) {
             m.swcomm3.iquad = 3;
             m.swcomm3.msc = 12;
         }},
        {"dia-iquad-4",
         [](model::Modules& m) {
             m.swcomm3.iquad = 4;
             m.swcomm3.msc = 12;
         }},
        {"dia-iquad-8",
         [](model::Modules& m) {
             m.swcomm3.iquad = 8;
             m.swcomm3.msc = 12;
         }},
        // XNL with Alves and Banner.
        {"xnl-alves-banner-51",
         [](model::Modules& m) {
             m.swcomm3.iquad = 51;
             m.swcomm3.pwcap(1) = 5.E-5F;
         }},
        {"xnl-alves-banner-52",
         [](model::Modules& m) {
             m.swcomm3.iquad = 52;
             m.swcomm3.pwcap(1) = 5.000001E-5F;
             m.swcomm3.pwcap(12) = 1.E-3F;
         }},
        {"xnl-alves-banner-53", [](model::Modules& m) { m.swcomm3.iquad = 53; }},
        {"xnl-komen",
         [](model::Modules& m) {
             m.swcomm3.iquad = 51;
             m.swcomm3.iwind = 3;
             m.swcomm3.iwcap = 1;
         }},
        // Test output and trace.
        {"test-output",
         [](model::Modules& m) {
             m.ocpcomm4.itest = 120;
             fill_pwind(m);
         }},
        {"test-output-below", [](model::Modules& m) { m.ocpcomm4.itest = 119; }},
        {"test-output-without-wind",
         [](model::Modules& m) {
             m.ocpcomm4.itest = 200;
             m.swcomm3.iwind = 0;
             m.swcomm3.iwcap = 1;
         }},
        {"test-output-wide",
         [](model::Modules& m) {
             m.ocpcomm4.itest = 120;
             m.swcomm3.iwind = 12345;
             m.swcomm3.iquad = -5;
             m.swcomm3.msc = 99999;
         }},
        {"trace",
         [](model::Modules& m) {
             m.ocpcomm4.ltrace = true;
             m.ocpcomm4.itrace = 5;
             m.swcomm3.iquad = 51;
         }},
        {"trace-eqreal-only",
         [](model::Modules& m) {
             m.ocpcomm4.itrace = 5;
             m.swcomm3.iquad = 52;
         }},
        // MSGERR's levels: everything to Errfile, and LEVERR kept.
        {"errors-to-errfile",
         [](model::Modules& m) {
             m.ocpcomm4.maxerr = 0;
             m.swcomm3.igen = 4;
             m.swcomm3.lsetup = 1;
         }},
        {"level-kept",
         [](model::Modules& m) {
             m.ocpcomm4.leverr = 4;
             m.swcomm3.iwcap = 9;
         }},
    };
    return list;
}

TEST(ErrchkDifferential, ChecksEachSetting) {
    if (differential::program::rerun_in_fresh_process()) {
        return;
    }
    const fs::path root = fs::current_path() / "errchk_test" / "settings";
    for (const Setting& setting : settings()) {
        SCOPED_TRACE(setting.name);
        std::unique_ptr<model::Modules> m = baseline();
        setting.set(*m);
        expect_same(root / setting.name, *m);
    }
    if (!HasFailure()) {
        remove_scratch(root);
    }
}

template <typename T, std::size_t N>
T pick(Rng& rng, const std::array<T, N>& values) {
    return values[std::uniform_int_distribution<std::size_t>(0, N - 1)(rng)];
}

bool coin(Rng& rng) {
    return std::bernoulli_distribution(0.5)(rng);
}

// Draws every variable ERRCHK reads from the values its checks tell apart.
void draw(model::Modules& m, Rng& rng) {
    model::Ocpcomm4& o4 = m.ocpcomm4;
    o4.itest = pick(rng, std::array{1, 119, 120, 200});
    o4.maxerr = pick(rng, std::array{0, 1, 2, 3});
    o4.leverr = pick(rng, std::array{0, 1, 3});
    o4.ltrace = coin(rng);
    o4.itrace = pick(rng, std::array{0, 1, 5});

    model::Swcomm2& c2 = m.swcomm2;
    c2.optg = pick(rng, std::array{1, 3, 5});
    c2.igtype(1) = pick(rng, std::array{1, 2});
    c2.mxg(1) = pick(rng, std::array{10, 40});
    c2.myg(1) = pick(rng, std::array{10, 40});

    model::Swcomm3& c3 = m.swcomm3;
    c3.nstatc = pick(rng, std::array{-1, 0, 1});
    c3.rho = pick(rng, std::array{1025.F, 1000.F});
    c3.pwind(16) = pick(rng, std::array{1.28F, 0.9F});
    c3.igen = pick(rng, std::array{1, 2, 3, 4});
    c3.iwind = pick(rng, std::array{0, 1, 2, 3, 4, 5, 8});
    c3.iquad = pick(rng, std::array{0, 1, 2, 3, 4, 8, 51, 52, 53});
    c3.iwcap = pick(rng, std::array{0, 1, 2, 7, 8, 9, 12, 100});
    c3.pwtail(1) = pick(rng, std::array{4.F, 1.E8F});
    c3.lsetup = pick(rng, std::array{0, 1});
    c3.idiffr = pick(rng, std::array{0, 1});
    c3.icur = pick(rng, std::array{0, 1});
    c3.iqcm = pick(rng, std::array{0, 1, 2});
    c3.pnums(2) = pick(rng, std::array{-1.F, 0.02F, kNan});
    c3.pnums(6) = pick(rng, std::array{0.F, -0.F, 0.5F, 1.F});
    c3.pnums(7) = pick(rng, std::array{0.F, 0.5F});
    c3.pnums(8) = pick(rng, std::array{-999.F, -999.5F, 0.F, 1.F});
    c3.pnums(17) = pick(rng, std::array{-999.F, -1.F, -1.5F, -0.5F, kNan});
    c3.pnums(20) = pick(rng, std::array{0.1F, 99.9F, 100.F, 1.E20F});
    c3.pnums(21) = pick(rng, std::array{0.F, 1.F});
    c3.itriad = pick(rng, std::array{0, 1, 2, 3, 11});
    c3.ptriad(10) = pick(rng, std::array{-1.F, 3.F, kNan});
    c3.iveg = pick(rng, std::array{0, 1, 2});
    c3.lspnar = coin(rng);
    c3.brescl = coin(rng);
    c3.mxc = pick(rng, std::array{0, 1, 2, 10});
    c3.fulcir = coin(rng);
    c3.spdir2 = pick(rng, std::array{0.2F, c3.pi / 12.F, 1.F});
    c3.msc = pick(rng, std::array{3, 12, 32, 80});
    c3.ibrag = pick(rng, std::array{0, 1});
    c3.pbrag(1) = pick(rng, std::array{5.F, 20.F, 30.F});
    c3.pwcap(1) = pick(rng, std::array{2.36E-5F, 5.E-5F});
    c3.pwcap(12) = pick(rng, std::array{1.75E-3F, 1.E-3F});
    for (int i = 1; i <= model::Swcomm3::mwind; ++i) {
        c3.pwind(i) = std::uniform_real_distribution<float>(-10.F, 10.F)(rng);
    }

    model::Swcomm4& c4 = m.swcomm4;
    c4.propsn = pick(rng, std::array{1, 2, 3});
    c4.propss = pick(rng, std::array{1, 2, 3});
    c4.kspher = pick(rng, std::array{0, 1});
    c4.kreptx = pick(rng, std::array{0, 1});
}

TEST(ErrchkDifferential, ChecksDrawnSettings) {
    if (differential::program::rerun_in_fresh_process()) {
        return;
    }
    const fs::path root = fs::current_path() / "errchk_test" / "drawn";
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 200; ++trial) {
        SCOPED_TRACE(trial);
        std::unique_ptr<model::Modules> m = baseline();
        draw(*m, rng);
        expect_same(root / std::to_string(trial), *m);
    }
    if (!HasFailure()) {
        remove_scratch(root);
    }
}

// The reference reads a corpus case with SWINIT and SWREAD, as SWMAIN does
// before ERRCHK. Then PRINTF and PRTEST, where STRACE writes, move to
// kPrintf, away from PRINT. A case they don't read cleanly up to COMPUTE is
// skipped: MSGERR would already have opened Errfile where they read it.
class ErrchkCorpus : public ::testing::TestWithParam<std::string> {};

TEST_P(ErrchkCorpus, ChecksTheCase) {
    if (differential::program::rerun_in_fresh_process()) {
        return;
    }
    const fs::path dir = fs::current_path() / "errchk_test" / "corpus" /
                         differential::program::test_name(GetParam());
    differential::program::stage_case(GetParam(), dir / "read");
    expect_same(dir, [&] {
        fs::current_path(dir / "read");
        swinitmpi_();
        int inerr = 0;
        swinit_(&inerr);
        std::array<char, 4> comput = {' ', ' ', ' ', ' '};
        swread_(comput.data(), comput.size());
        if (inerr != 0 || std::string_view(comput.data(), comput.size()) != "COMP" ||
            fs::exists("Errfile")) {
            std::cout << kReport << kUnread;
            std::exit(0);
        }
        // The list nodes' components that SWREAD leaves undefined, such as
        // an obstacle's TRCF1D, as the port takes them, before they load.
        swread_scrub();
        __ocpcomm4_MOD_printf = kPrintf;
        __ocpcomm4_MOD_prtest = kPrintf;
        auto before = std::make_unique<model::Modules>();
        differential::load(*before);
        return before;
    });
    if (!HasFailure()) {
        remove_scratch(dir);
    }
}

INSTANTIATE_TEST_SUITE_P(Corpus, ErrchkCorpus,
                         ::testing::ValuesIn(differential::program::corpus_cases()),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             return differential::program::test_name(param.param);
                         });

}  // namespace
}  // namespace barracuda::swan
