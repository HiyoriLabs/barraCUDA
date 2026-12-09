#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Support of the tests of the exact quadruplets (mod_xnl4v5.f90,
// serv_xnl4v5.f90 and m_fileio.f90): the reference's procedures, cases run
// on both sides from the same module state in their own directories, and
// the spectral grids that XNL_INIT receives.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "solver/init_constants.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/reference_malloc.hpp"
#include "support/sides.hpp"

// gfortran's names of the module procedures. A CHARACTER argument adds its
// length at the end.
extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void __m_fileio_MOD_z_fileio(char* filename, const char* qual, const int* iufind, int* iunit,
                             int* iostat, std::size_t filename_len, std::size_t qual_len);
void __m_fileio_MOD_z_fclose(int* iunit);
void __m_fileio_MOD_z_flunit(int* iunit, int* ierr);

void __serv_xnl4v5_MOD_y_gauleg(const float* x1, const float* x2, float* x, float* w, const int* n);
void __serv_xnl4v5_MOD_z_cmpcg(const float* sigma, const float* depth, const float* grav,
                               float* cg);
void __serv_xnl4v5_MOD_z_intp1(const float* x1, const float* y1, const float* x2, float* y2,
                               const int* n1, const int* n2, int* ierr);
void __serv_xnl4v5_MOD_z_polyarea(const float* xpol, const float* ypol, const int* npol,
                                  float* area);
void __serv_xnl4v5_MOD_z_steps(const float* x, float* dx, const int* nx);
float __serv_xnl4v5_MOD_z_root2(float (*func)(const float*), const float* x1, const float* x2,
                                const float* xacc, const int* iprint, int* ierr);
void __serv_xnl4v5_MOD_z_upper(char* str, std::size_t str_len);
float __serv_xnl4v5_MOD_z_wnumb(const float* w, const float* d, const float* grav);

void __m_xnldata_MOD_xnl_init(const float* sigma, const float* dird, const int* nsigma,
                              const int* ndir, const float* pftail, const float* x_grav,
                              const float* depth, const int* ndepth, const int* iquad,
                              const int* iqgrid, const int* iproc, int* ierror);
void __m_xnldata_MOD_xnl_main(const float* aspec, const float* sigma, const float* angle,
                              const int* nsig, const int* ndir, const float* depth,
                              const int* iquad, float* xnl, float* diag, const int* iproc,
                              int* ierror);
void __m_xnldata_MOD_q_addtail(float* xnl, float* diag, const int* nsig, const int* na,
                               const float* pf_tail);
void __m_xnldata_MOD_q_allocate();
void __m_xnldata_MOD_q_chkconfig();
void __m_xnldata_MOD_q_chkcons(const float* xnl, const int* nk, const int* ndir, float* sum_e,
                               float* sum_a, float* sum_mx, float* sum_my);
void __m_xnldata_MOD_q_chkres(const float* k1x, const float* k1y, const float* k2x,
                              const float* k2y, const float* k3x, const float* k3y,
                              const float* k4x, const float* k4y, const float* dep, float* sum_kx,
                              float* sum_ky, float* sum_w);
void __m_xnldata_MOD_q_cmplocus(float* ka, float* kb, float* km, float* kw, float* loclen);
void __m_xnldata_MOD_q_ctrgrid(const int* itask, int* igrid);
void __m_xnldata_MOD_q_dscale(const float* n, const float* sigma, const float* angle,
                              const int* nsig, const int* nang, const float* depth,
                              const float* grav, float* q_dfac);
void __m_xnldata_MOD_q_error(const char* err_type, const char* err_name, const char* err_msg,
                             std::size_t err_type_len, std::size_t err_name_len,
                             std::size_t err_msg_len);
void __m_xnldata_MOD_q_getlocus(const int* ik1, const int* ia1, const int* ik3, const int* ia3,
                                int* ifnd);
void __m_xnldata_MOD_q_init();
void __m_xnldata_MOD_q_locpos(float* ka, float* kb, float* km, float* kw, float* loclen);
void __m_xnldata_MOD_q_makegrid();
void __m_xnldata_MOD_q_modify();
void __m_xnldata_MOD_q_nearest(int* ik, int* ia, float* w1, float* w2, float* w3, float* w4);
void __m_xnldata_MOD_q_polar2(const float* kmin, const float* kmax, const float* kx_beg,
                              const float* ky_beg, const float* kx_end, const float* ky_end,
                              const float* loclen, int* ierr);
void __m_xnldata_MOD_q_setconfig(const int* iquad);
void __m_xnldata_MOD_q_searchgrid(const float* depth, int* igrid);
void __m_xnldata_MOD_q_setversion();
void __m_xnldata_MOD_q_stack(const char* mod_name, std::size_t mod_name_len);
void __m_xnldata_MOD_q_summary();
void __m_xnldata_MOD_q_symmetry(const float* k1x, const float* k1y, const float* k3x,
                                const float* k3y, const float* k4x, const float* k4y, float* symfac,
                                const int* nloc);
void __m_xnldata_MOD_q_t13v4(const int* ik1, const int* ia1, const int* ik3, const int* ia3,
                             float* t13, float* diagk1, float* diagk3);
void __m_xnldata_MOD_q_weight();
void __m_xnldata_MOD_q_loc_w1w3(const float* k1x, const float* k1y, const float* k3x,
                                const float* k3y, const int* npts, float* k2x, float* k2y,
                                float* k4x, float* k4y, float* s);
void __m_xnldata_MOD_q_xnl4v4(const float* aspec, const float* sigma, const float* angle,
                              const int* nsig, const int* nang, const float* depth, float* xnl,
                              float* diag, int* ierror);
float __m_xnldata_MOD_x_cosk(const float* k);
float __m_xnldata_MOD_x_cple(const float* k1x, const float* k1y, const float* k2x, const float* k2y,
                             const float* k3x, const float* k3y, const float* k4x, const float* k4y,
                             const int* iq_cple, const float* depth, const float* grav);
float __m_xnldata_MOD_x_flocus(const float* kxx, const float* kyy);
float __m_xnldata_MOD_x_jacobian(const float* x2, const float* y2, const float* x4,
                                 const float* y4);
float __m_xnldata_MOD_x_disper(const float* k, const float* d);
float __m_xnldata_MOD_x_locus1(const float* k2);
float __m_xnldata_MOD_x_locus2(const float* lambda);
float __m_xnldata_MOD_xc_hh(const float* w1x0, const float* w1y0, const float* w2x0,
                            const float* w2y0, const float* w3x0, const float* w3y0, float* z4x,
                            float* z4y, const float* h);
float __m_xnldata_MOD_tanz(float* x);
float __m_xnldata_MOD_cosz(float* x);
float __m_xnldata_MOD_xc_webb(const float* k1x, const float* k1y, const float* k2x,
                              const float* k2y, const float* k3x, const float* k3y,
                              const float* k4x, const float* k4y, const float* grav);

void swintfxnl_(const float* aswan, const float* sigma, const float* dir, const int* ndir,
                const int* nsig, const int* ngrid, const float* depth, const int* iqtype,
                float* snl, const int* kcgrd, const int* icmax, int* ierror);
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
}

namespace barracuda::swan::test {

// Runs body with standard output going to the file stdout.txt in the
// working directory, where the comparison of the sides' files sees it.
// body flushes unit 6 of its side before it returns.
template <typename F>
void stdout_to_file(F&& body) {
    (void)std::fflush(stdout);
    const int saved = ::dup(STDOUT_FILENO);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,hicpp-vararg): POSIX open
    const int fd = ::open("stdout.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    (void)::dup2(fd, STDOUT_FILENO);
    (void)::close(fd);
    std::forward<F>(body)();
    (void)std::fflush(stdout);
    (void)::dup2(saved, STDOUT_FILENO);
    (void)::close(saved);
}

// A case: a call of a reference procedure and of its port, from the same
// module state.
struct Case {
    // The files both sides' directories start with, by name.
    std::map<std::string, std::string> files;
    // The module state both sides start from, made in a directory of its
    // own. setup may copy files it makes there to ../gfortran and ../port.
    std::function<model::Modules()> setup = [] { return model::Modules{}; };
    std::function<void()> reference;
    std::function<void(model::Modules&, fortran::Io&)> port;
    // What differs between the outputs of the sides, after both ran.
    std::function<std::string()> outputs = [] { return std::string(); };
    // Whether each side first connects the files of the start state's units
    // LUQ_LOG, LUQ_PRT, LUQ_TST, LUQ_INT, LUQ_TRF and LUQ_T13, as XNL_INIT
    // leaves them, so that the search for a free unit skips them.
    bool open_units = false;
    // The CPU time and the size of a file at which the case stops.
    rlim_t cpu_seconds = 60;
    rlim_t file_bytes = rlim_t{16} << 20U;
};

// The units of the files that XNL_INIT connects, with the names of the
// files.
inline std::vector<std::pair<int, std::string>> xnl_units(const model::MXnldata& x) {
    return {{x.luq_log, "xnl4v5.log"}, {x.luq_prt, "xnl4v5.prt"}, {x.luq_tst, "xnl4v5.tst"},
            {x.luq_int, "xnl4v5.int"}, {x.luq_trf, "xnl4v5.trf"}, {x.luq_t13, "xnl4v5.t13"}};
}

// Runs the case in a child process, through sides::compare, and reports
// what differs: the module state after each side, the outputs, the exit
// status, and every file either side left in its directory, its standard
// output among them. The reference's ALLOCATE starts its arrays at zero, as
// the port's do.
inline std::string compare(const std::string& name, const Case& c) {
    model::Modules before{};
    model::Modules port{};
    model::Modules reference{};
    differential::sides::Case sides;
    sides.files = c.files;
    sides.cpu_seconds = c.cpu_seconds;
    sides.file_bytes = c.file_bytes;
    sides.setup = [&] {
        stdout_to_file([&] {
            before = c.setup();
            std::fflush(stdout);
        });
    };
    sides.reference = [&] {
        differential::store(before);
        if (c.open_units) {
            for (const auto& [unit, file] : xnl_units(before.m_xnldata)) {
                if (unit > 0) {
                    (void)differential::io::reference_open({.unit = unit, .file = file});
                }
            }
        }
        stdout_to_file([&] {
            const differential::ZeroedAllocations zeroed;
            c.reference();
            (void)differential::io::reference_flush(6);
        });
        differential::load(reference);
    };
    sides.port = [&](fortran::Io& io) {
        port = before;
        if (c.open_units) {
            for (const auto& [unit, file] : xnl_units(before.m_xnldata)) {
                if (unit > 0) {
                    (void)io.open({.unit = unit, .file = file});
                }
            }
        }
        stdout_to_file([&] {
            c.port(port, io);
            (void)io.flush(6);
        });
    };
    sides.differences = [&] {
        return differential::sides::joined(differential::differences(port, reference)) +
               c.outputs();
    };
    return differential::sides::compare(name, sides);
}

// The outputs of a side that the test process compares: the exit status of
// its child, its standard output and error, and the files it left.
struct Ended {
    differential::io::Exit exit;
    std::map<std::string, std::string> files;
};

// Runs body in a child process in the empty directory dir, for a side that
// may end the program.
inline Ended run_ending(const std::filesystem::path& dir, const std::function<void()>& body) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    Ended ended;
    ended.exit = differential::io::run_child([&] {
        std::filesystem::current_path(dir);
        body();
    });
    ended.files = differential::sides::directory_files(dir);
    std::filesystem::remove_all(dir);
    return ended;
}

// Empty when two sides that may end the program agree, and otherwise what
// differs.
inline std::string ending_differences(const Ended& port, const Ended& reference) {
    std::string report;
    if (port.exit.status != reference.exit.status) {
        report += "exit status " + std::to_string(port.exit.status) + " and " +
                  std::to_string(reference.exit.status) + "\n";
    }
    if (port.exit.out != reference.exit.out) {
        report += "standard output:\n--- port:\n" + port.exit.out + "--- gfortran:\n" +
                  reference.exit.out;
    }
    if (port.exit.err != reference.exit.err) {
        report +=
            "standard error:\n--- port:\n" + port.exit.err + "--- gfortran:\n" + reference.exit.err;
    }
    if (port.files != reference.files) {
        for (const auto& [file, bytes] : reference.files) {
            const auto found = port.files.find(file);
            if (found == port.files.end()) {
                report += file + ": not left by the port\n";
            } else if (found->second != bytes) {
                report +=
                    file + " differs\n--- gfortran:\n" + bytes + "--- port:\n" + found->second;
            }
        }
        for (const auto& entry : port.files) {
            if (!reference.files.contains(entry.first)) {
                report += entry.first + ": left by the port only\n";
            }
        }
    }
    return report;
}

// The directory of a side of the current test, under the working directory.
inline std::filesystem::path side_dir(const std::string& name, const std::string& side) {
    const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
    return std::filesystem::current_path() / "xnl_test" /
           (std::string(test->test_suite_name()) + "." + test->name()) / name / side;
}

// Writes text to the file path.
inline void write_file(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

// Copies the files of the working directory to the directories of both
// sides, from a case's setup.
inline void copy_to_sides() {
    for (const auto& entry : std::filesystem::directory_iterator(".")) {
        for (const char* side : {"../gfortran", "../port"}) {
            std::filesystem::copy_file(entry.path(),
                                       std::filesystem::path(side) / entry.path().filename(),
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }
}

// SWAN's constants and M_CONSTANTS, as SWCOMP has them before XNL_INIT.
inline void set_constants(model::Modules& m) {
    auto& c3 = m.swcomm3;
    c3.grav = 9.81F;
    c3.pi = 4.F * math::atan(1.F);
    c3.pi2 = 2.F * c3.pi;
    c3.pwind(16) = 1.28F;
    c3.pwind(17) = 1025.F;
    c3.depmin = 0.05F;
    init_constants(m);
}

// A spectral grid as XNL_INIT receives it from SWCOMP: nsig radian
// frequencies from flow to fhigh (Hz) on a logarithmic grid, and ndir
// directions over the full circle from half a step, in radians and in
// degrees.
struct XnlGrid {
    int nsig = 0;
    int ndir = 0;
    std::vector<float> sigma;
    std::vector<float> angle;
    std::vector<float> dird;
};

inline XnlGrid xnl_grid(const model::Modules& m, int nsig, int ndir, float flow, float fhigh) {
    const auto& c3 = m.swcomm3;
    XnlGrid g;
    g.nsig = nsig;
    g.ndir = ndir;
    const float slow = c3.pi2 * flow;
    const float frintf = math::log((c3.pi2 * fhigh) / slow) / static_cast<float>(nsig - 1);
    const float sfac = math::exp(frintf);
    g.sigma.resize(static_cast<std::size_t>(nsig));
    g.sigma[0] = slow;
    for (std::size_t is = 1; is < g.sigma.size(); ++is) {
        g.sigma[is] = g.sigma[is - 1] * sfac;
    }
    const float ddir = c3.pi2 / static_cast<float>(ndir);
    for (int id = 0; id < ndir; ++id) {
        const float theta = (0.5F * ddir) + (static_cast<float>(id) * ddir);
        g.angle.push_back(theta);
        g.dird.push_back((theta * 180.F) / c3.pi);
    }
    return g;
}

// The same frequencies, with ndir directions over a sector symmetric about
// zero, from -half to half degrees.
inline XnlGrid sector_grid(const model::Modules& m, int nsig, int ndir, float flow, float fhigh,
                           float half) {
    XnlGrid g = xnl_grid(m, nsig, ndir, flow, fhigh);
    const auto& c3 = m.swcomm3;
    const float step = (2.F * half) / static_cast<float>(ndir - 1);
    for (int id = 0; id < ndir; ++id) {
        const float degrees = -half + (static_cast<float>(id) * step);
        g.dird[static_cast<std::size_t>(id)] = degrees;
        g.angle[static_cast<std::size_t>(id)] = (degrees * c3.pi) / 180.F;
    }
    return g;
}

// The module state after the port's XNL_INIT, run in the working directory
// with units of its own, which it closes again.
inline model::Modules initialised(const XnlGrid& g, int iquad, const std::vector<float>& depths,
                                  int iqgrid = 3) {
    model::Modules m{};
    set_constants(m);
    fortran::Io io;
    int ierror = 0;
    xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, -4.F, m.swcomm3.grav,
             depths.data(), static_cast<int>(depths.size()), iquad, iqgrid, 1, ierror);
    return m;
}

// SWAN's settings of a computation that called XNL_INIT as initialised
// does, with QUADRUPL 50 + iquad on grid g, as SWCOMP has them.
inline void computation(model::Modules& m, const XnlGrid& g, int iquad) {
    auto& c3 = m.swcomm3;
    c3.iquad = 50 + iquad;
    c3.msc = g.nsig;
    c3.mdc = g.ndir;
    c3.pwtail(1) = 4.F;
    c3.itermx = 2;
}

// The module state that XNL_INIT leaves without depths, with the spectral
// grid that Q_INIT sets up for depth, or deep water for IQUAD 1 and 2: the
// state in which the interaction grid of a depth is made. The units of the
// test output are those that XNL_INIT connects when the output is wanted;
// a case connects them with open_units.
inline model::Modules prepared(const XnlGrid& g, int iquad, float depth, int iqgrid = 3) {
    model::Modules m{};
    set_constants(m);
    fortran::Io io;
    int ierror = 0;
    xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, -4.F, m.swcomm3.grav, nullptr, 0,
             iquad, iqgrid, 1, ierror);
    auto& x = m.m_xnldata;
    x.q_depth = iquad == 3 ? depth : x.q_maxdepth;
    q_init(m, io);
    // The units of the test output, which XNL_INIT deletes again.
    x.luq_tst = 62;
    x.luq_int = 63;
    x.luq_trf = 64;
    x.luq_t13 = 65;
    return m;
}

// A JONSWAP-like action density spectrum A(sigma, theta) on the grid, with
// peak frequency fp (Hz), main direction theta0 (radians), a cos^2s
// spreading and multiplicative noise of up to noise.
template <typename Rng>
std::vector<float> spectrum(const XnlGrid& g, float fp, float theta0, float s, float noise,
                            Rng& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> a(static_cast<std::size_t>(g.nsig) * static_cast<std::size_t>(g.ndir));
    const float sigp = 2.F * 3.14159265F * fp;
    for (int id = 0; id < g.ndir; ++id) {
        const float spread = math::pow(
            std::abs(math::cos(0.5F * (g.angle[static_cast<std::size_t>(id)] - theta0))), 2.F * s);
        for (int is = 0; is < g.nsig; ++is) {
            const float sig = g.sigma[static_cast<std::size_t>(is)];
            const float r = sig / sigp;
            const float width = r < 1.F ? 0.07F : 0.09F;
            const float peak = math::exp(-((r - 1.F) * (r - 1.F)) / (2.F * width * width));
            const float e = (0.01F / math::pow(r, 5.F)) * math::exp(-1.25F / math::pow(r, 4.F)) *
                            math::pow(3.3F, peak);
            a[static_cast<std::size_t>(id * g.nsig + is)] =
                (e * spread / sig) * (1.F + (noise * (unit(rng) - 0.5F)));
        }
    }
    return a;
}

}  // namespace barracuda::swan::test
