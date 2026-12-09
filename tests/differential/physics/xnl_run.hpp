#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs of XNL_INIT and XNL_MAIN (mod_xnl4v5.f90) on both sides, compared by
// everything they leave: the transfer rates, the error codes, the module
// state and every file, standard output included. A run may find the grid
// files of an earlier run in its directory, and may call XNL_INIT again for
// another COMPUTE.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/stop.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan::test {

// The grid files of an earlier run of XNL_INIT in the same directory, which
// both sides find.
struct Premade {
    // The grid's frequencies and directions; no files when nsig is 0.
    int nsig = 0;
    int ndir = 0;
    float fhigh = 0.5F;
    float sector = 0.F;
    int iqgrid = 3;
    // The depths, those of the run when empty.
    std::vector<float> depths{};
    // The earlier run's xnl4v5.cfg, none when empty.
    std::string cfg{};
};

struct XnlRun {
    std::string name{};
    // XNL's IQUAD: 1 deep water, 2 with the WAM depth scaling, 3 finite
    // depth.
    int iquad = 1;
    // The file xnl4v5.cfg, none when empty, and other files.
    std::string cfg{};
    std::map<std::string, std::string> files{};
    int nsig = 8;
    int ndir = 12;
    float flow = 0.05F;
    float fhigh = 0.5F;
    // Half the width of a sector of directions in degrees, or the full
    // circle when 0, and a turn of the sector in degrees.
    float sector = 0.F;
    float turn = 0.F;
    int iqgrid = 3;
    float pftail = -4.F;
    int iproc = 1;
    // XNL_INIT's depths.
    std::vector<float> depths{20.F};
    // A call of XNL_MAIN for each depth.
    std::vector<float> calls{20.F};
    // The calls, by their index in calls, at a point that no waves have
    // reached yet: their spectrum is zero.
    std::vector<std::size_t> calm{};
    // The COMPUTEs, each calling XNL_INIT and then XNL_MAIN at calls.
    int computes = 1;
    // Whether the run is SWAN's: SWCOMP ignores XNL_INIT's error code
    // (swancom1.f 1479-1481), so XNL_MAIN runs after any, with XNL and DIAG
    // zero, as SWINTFXNL passes them. Otherwise XNL_MAIN runs only after
    // XNL_INIT succeeds, with XNL and DIAG -1, so that a value it leaves
    // shows.
    bool swan = false;
    Premade premade{};
    // Edits the premade files in the directories of both sides.
    std::function<void()> edit{};
};

// The results of a side.
struct XnlResults {
    std::vector<int> init_errors;
    std::vector<int> errors;
    std::vector<float> xnl;
    std::vector<float> diag;
};

inline std::string result_differences(const XnlResults& port, const XnlResults& reference) {
    std::string report;
    if (port.init_errors != reference.init_errors) {
        report += "XNL_INIT ierror differ\n";
    }
    if (port.errors != reference.errors) {
        report += "XNL_MAIN ierror differ\n";
    }
    const std::string xnl = differential::mismatches<float>(port.xnl, reference.xnl);
    if (!xnl.empty()) {
        report += "xnl: " + xnl + "\n";
    }
    const std::string diag = differential::mismatches<float>(port.diag, reference.diag);
    if (!diag.empty()) {
        report += "diag: " + diag + "\n";
    }
    return report;
}

inline XnlGrid grid_of(const model::Modules& m, int nsig, int ndir, float flow, float fhigh,
                       float sector, float turn) {
    XnlGrid g = sector > 0.F ? sector_grid(m, nsig, ndir, flow, fhigh, sector)
                             : xnl_grid(m, nsig, ndir, flow, fhigh);
    for (std::size_t id = 0; id < g.dird.size(); ++id) {
        g.dird[id] += turn;
        g.angle[id] = (g.dird[id] * m.swcomm3.pi) / 180.F;
    }
    return g;
}

// The spectra of the calls of XNL_MAIN: a young wind sea, a swell and a
// bimodal sea, with noise.
inline std::vector<std::vector<float>> spectra(const XnlGrid& g, std::size_t calls) {
    std::mt19937 rng(5301);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<std::vector<float>> out;
    for (std::size_t call = 0; call < calls; ++call) {
        const float fp = call % 3 == 0 ? 0.12F : (call % 3 == 1 ? 0.08F : 0.2F);
        const float theta0 = 0.3F + (0.9F * static_cast<float>(call));
        std::vector<float> a =
            spectrum(g, fp, theta0, 2.F + static_cast<float>(call % 4), 0.2F, rng);
        if (call % 3 == 2) {
            const std::vector<float> swell = spectrum(g, 0.07F, theta0 + 2.F, 8.F, 0.1F, rng);
            for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] += swell[i];
            }
        }
        out.push_back(a);
    }
    return out;
}

// Removes the files an earlier run left in the working directory but its grid
// files, from a case's setup.
inline void keep_grid_files() {
    std::vector<std::filesystem::path> others;
    for (const auto& entry : std::filesystem::directory_iterator(".")) {
        if (!entry.path().filename().string().starts_with("quad")) {
            others.push_back(entry.path());
        }
    }
    for (const auto& path : others) {
        std::filesystem::remove(path);
    }
}

inline void expect_same(const XnlRun& run) {
    model::Modules start{};
    set_constants(start);
    const float grav = start.swcomm3.grav;
    const XnlGrid g = grid_of(start, run.nsig, run.ndir, run.flow, run.fhigh, run.sector, run.turn);
    std::vector<std::vector<float>> a = spectra(g, run.calls.size());
    for (const std::size_t call : run.calm) {
        std::fill(a[call].begin(), a[call].end(), 0.F);
    }
    const int ndepth = static_cast<int>(run.depths.size());
    const std::size_t size = g.sigma.size() * g.angle.size();
    const float before = run.swan ? 0.F : -1.F;
    XnlResults port;
    XnlResults reference;
    Case c;
    c.files = run.files;
    if (!run.cfg.empty()) {
        c.files["xnl4v5.cfg"] = run.cfg;
    }
    c.setup = [&] {
        const Premade& p = run.premade;
        if (p.nsig > 0) {
            if (!p.cfg.empty()) {
                write_file("xnl4v5.cfg", p.cfg);
            }
            const XnlGrid premade =
                grid_of(start, p.nsig, p.ndir, run.flow, p.fhigh, p.sector, 0.F);
            (void)initialised(premade, run.iquad, p.depths.empty() ? run.depths : p.depths,
                              p.iqgrid);
            keep_grid_files();
            copy_to_sides();
            if (run.edit) {
                run.edit();
            }
        }
        return start;
    };
    c.reference = [&] {
        for (int compute = 0; compute < run.computes; ++compute) {
            int ierror = -99;
            __m_xnldata_MOD_xnl_init(g.sigma.data(), g.dird.data(), &g.nsig, &g.ndir, &run.pftail,
                                     &grav, run.depths.data(), &ndepth, &run.iquad, &run.iqgrid,
                                     &run.iproc, &ierror);
            reference.init_errors.push_back(ierror);
            if (ierror != 0 && !run.swan) {
                return;
            }
            for (std::size_t call = 0; call < run.calls.size(); ++call) {
                std::vector<float> xnl(size, before);
                std::vector<float> diag(size, before);
                ierror = -99;
                __m_xnldata_MOD_xnl_main(a[call].data(), g.sigma.data(), g.angle.data(), &g.nsig,
                                         &g.ndir, &run.calls[call], &run.iquad, xnl.data(),
                                         diag.data(), &run.iproc, &ierror);
                reference.errors.push_back(ierror);
                reference.xnl.insert(reference.xnl.end(), xnl.begin(), xnl.end());
                reference.diag.insert(reference.diag.end(), diag.begin(), diag.end());
            }
        }
    };
    c.port = [&](model::Modules& m, fortran::Io& io) {
        for (int compute = 0; compute < run.computes; ++compute) {
            int ierror = -99;
            xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, run.pftail, grav,
                     run.depths.data(), ndepth, run.iquad, run.iqgrid, run.iproc, ierror);
            port.init_errors.push_back(ierror);
            if (ierror != 0 && !run.swan) {
                return;
            }
            for (std::size_t call = 0; call < run.calls.size(); ++call) {
                std::vector<float> xnl(size, before);
                std::vector<float> diag(size, before);
                ierror = -99;
                xnl_main(m, io, a[call].data(), g.sigma.data(), g.angle.data(), g.nsig, g.ndir,
                         run.calls[call], run.iquad, xnl.data(), diag.data(), run.iproc, ierror);
                port.errors.push_back(ierror);
                port.xnl.insert(port.xnl.end(), xnl.begin(), xnl.end());
                port.diag.insert(port.diag.end(), diag.begin(), diag.end());
            }
        }
    };
    c.outputs = [&] { return result_differences(port, reference); };
    EXPECT_EQ(compare(run.name, c), "") << run.name;
}

// Cuts the BQF file of both sides before its record'th unformatted record,
// from a case's setup.
inline void cut_before_record(const std::string& file, int record) {
    std::ifstream in(file, std::ios::binary);
    std::uintmax_t offset = 0;
    for (int r = 1; r < record; ++r) {
        std::uint32_t length = 0;
        in.seekg(static_cast<std::streamoff>(offset));
        in.read(reinterpret_cast<char*>(&length), sizeof length);  // NOLINT
        offset += length + (2 * sizeof length);
    }
    for (const std::string side : {"../gfortran/", "../port/"}) {
        std::filesystem::resize_file(side + file, offset);
    }
}

// The record of QUAD_JAC in a BQF file, after the header, the grid and the
// arrays before it.
inline constexpr int kJacRecord = 23;

// Renames the file of both sides, from a case's setup.
inline void rename_file(const std::string& from, const std::string& to) {
    for (const std::string side : {"../gfortran/", "../port/"}) {
        std::filesystem::rename(side + from, side + to);
    }
}

// What XNL5_ERRORS.TXT explains: a code word in the first column, and the
// lines after it that start with a blank.
inline constexpr const char* kXnlErrors =
    "DEPTH  Invalid water depth\n"
    "  The depth is below the minimum depth\n"
    "  Check the bottom\n"
    "CONFIG Invalid configuration\n"
    "  Check xnl4v5.cfg\n"
    "NOGRID No grid\n";

// XNL_INIT on both sides in child processes, for a run that stops: QUAD 53
// on 6 frequencies and 8 directions.
inline void expect_same_stop(const std::string& name, const std::vector<float>& depths,
                             const std::string& cfg, const std::string& message) {
    model::Modules start{};
    set_constants(start);
    const XnlGrid g = xnl_grid(start, 6, 8, 0.05F, 0.5F);
    const int ndepth = static_cast<int>(depths.size());
    const int iquad = 3;
    const int iqgrid = 3;
    const int iproc = 1;
    const float pftail = -4.F;
    const float grav = start.swcomm3.grav;
    const auto config = [&] {
        if (!cfg.empty()) {
            write_file("xnl4v5.cfg", cfg);
        }
    };
    const Ended reference = run_ending(side_dir(name, "gfortran"), [&] {
        config();
        differential::store(start);
        int ierror = 0;
        __m_xnldata_MOD_xnl_init(g.sigma.data(), g.dird.data(), &g.nsig, &g.ndir, &pftail, &grav,
                                 depths.data(), &ndepth, &iquad, &iqgrid, &iproc, &ierror);
    });
    const Ended port = run_ending(side_dir(name, "port"), [&] {
        config();
        model::Modules m = start;
        int status = 0;
        {
            fortran::Io io;
            try {
                int ierror = 0;
                xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, pftail, grav,
                         depths.data(), ndepth, iquad, iqgrid, iproc, ierror);
            } catch (const fortran::Stop& stop) {
                status = fortran::report_stop(stop);
            }
        }
        std::exit(status);  // NOLINT(concurrency-mt-unsafe)
    });
    EXPECT_EQ(ending_differences(port, reference), "") << name;
    EXPECT_NE(reference.exit.err.find(message), std::string::npos) << name;
}

}  // namespace barracuda::swan::test
