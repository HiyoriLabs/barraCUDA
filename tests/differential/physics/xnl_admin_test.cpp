// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The administration of M_XNLDATA (mod_xnl4v5.f90) against the reference:
// Q_SETVERSION; Q_STACK with its trace and its three errors; Q_ERROR for
// warnings and errors, explained from xnl5_errors.txt or not, and the stop
// after more than ten warnings; Q_SETCONFIG for each IQUAD, with and
// without xnl4v5.cfg; Q_CHKCONFIG with each invalid setting; Q_SUMMARY over
// the settings; and Q_ALLOCATE.

#include <gtest/gtest.h>

#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/stop.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_test.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

using Settings = std::function<void(model::MXnldata&)>;

// The state of XNL_INIT on a small grid without depths, with an error file
// on a unit that is not open yet.
model::Modules start_state() {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    model::Modules m = test::prepared(g, 3, 3.F);
    return m;
}

// A case from the start state with settings, running reference and port.
void expect_same(const std::string& name, const Settings& settings,
                 const std::function<void()>& reference,
                 const std::function<void(model::Modules&, fortran::Io&)>& port,
                 const std::map<std::string, std::string>& files = {}) {
    test::Case c;
    c.files = files;
    c.open_units = true;
    c.setup = [&] {
        model::Modules m = start_state();
        settings(m.m_xnldata);
        return m;
    };
    c.reference = reference;
    c.port = port;
    EXPECT_EQ(test::compare(name, c), "") << name;
}

TEST(QSetversion, MatchesReference) {
    expect_same(
        "version", [](model::MXnldata& x) { x.q_version = "none"; },
        [] { __m_xnldata_MOD_q_setversion(); },
        [](model::Modules& m, fortran::Io& /*io*/) { q_setversion(m); });
}

// A sequence of calls of Q_STACK, the same on both sides.
void stack_case(const std::string& name, const Settings& settings,
                const std::vector<std::string>& calls) {
    expect_same(
        name, settings,
        [&] {
            for (const std::string& call : calls) {
                __m_xnldata_MOD_q_stack(call.data(), call.size());
            }
        },
        [&](model::Modules& m, fortran::Io& io) {
            for (const std::string& call : calls) {
                q_stack(m, io, call);
            }
        });
}

TEST(QStack, MatchesReference) {
    const Settings traced = [](model::MXnldata& x) {
        x.iq_trace = 1;
        x.iq_prt = 1;
        x.iq_test = 1;
        x.iq_screen = 2;
    };
    stack_case("balanced", [](model::MXnldata& /*x*/) {},
               {"+xnl_main", "+q_xnl4v4", "-q_xnl4v4", "+q_addtail ", "-q_addtail", "-xnl_main"});
    stack_case("balanced, traced", traced, {"+xnl_main", "+q_xnl4v4", "-q_xnl4v4", "-xnl_main"});
    // The error file goes on a unit of its own, and the message before it to
    // unit 70.
    const Settings error_unit = [](model::MXnldata& x) { x.luq_err = 70; };
    stack_case("wrong name", error_unit, {"+q_init", "+q_ctrgrid", "-q_init"});
    stack_case("no task", error_unit, {"+q_init", "q_init"});
}

struct ErrorCall {
    std::string type;
    std::string name;
    std::string msg;
};

void error_case(const std::string& name, const Settings& settings,
                const std::vector<ErrorCall>& calls,
                const std::map<std::string, std::string>& files = {}) {
    expect_same(
        name, settings,
        [&] {
            for (const ErrorCall& e : calls) {
                __m_xnldata_MOD_q_error(e.type.data(), e.name.data(), e.msg.data(), e.type.size(),
                                        e.name.size(), e.msg.size());
            }
        },
        [&](model::Modules& m, fortran::Io& io) {
            for (const ErrorCall& e : calls) {
                q_error(m, io, e.type, e.name, e.msg);
            }
        },
        files);
}

const char* const kErrors =
    "DEPTH  Invalid water depth\n"
    "  The depth is below the minimum depth\n"
    "  Check the bottom\n"
    "CONFIG Invalid configuration\n"
    "  Check xnl4v5.cfg\n"
    "\n"
    "STACKMAX Stack too deep\n";

TEST(QError, MatchesReference) {
    const Settings stacked = [](model::MXnldata& x) {
        x.iq_stack = 3;
        x.cstack(1) = "xnl_main";
        x.cstack(2) = "q_xnl4v4";
        x.cstack(3) = "q_ctrgrid";
    };
    const Settings logged = [stacked](model::MXnldata& x) {
        stacked(x);
        x.iq_log = 1;
    };
    const std::vector<ErrorCall> calls = {{"w", "DEPTH", "Invalid depth"},
                                          {"e", "CONFIG", ""},
                                          {"W", "STACKMAX", " "},
                                          {"E", "NOGRID", "No proper grid exists"},
                                          {"x", "", "neither"}};
    error_case("without explanations", stacked, calls);
    error_case("without explanations, logged", logged, calls);
    error_case("explained", logged, calls, {{"xnl5_errors.txt", kErrors}});
    error_case("after earlier warnings",
               [](model::MXnldata& x) {
                   x.iq_warn = 3;
                   x.iq_err = 1;
               },
               {{"w", "DEPTH", "Zero transfer returned"}}, {{"xnl5_errors.txt", kErrors}});
}

// The eleventh warning stops the program.
TEST(QError, TooManyWarningsStopLikeReference) {
    model::Modules start = start_state();
    start.m_xnldata.iq_warn = 10;
    const std::string type = "w";
    const std::string name = "DEPTH";
    const std::string msg = "Invalid depth";
    const test::Ended reference = test::run_ending(test::side_dir("stop", "gfortran"), [&] {
        differential::store(start);
        __m_xnldata_MOD_q_error(type.data(), name.data(), msg.data(), type.size(), name.size(),
                                msg.size());
    });
    const test::Ended port = test::run_ending(test::side_dir("stop", "port"), [&] {
        model::Modules m = start;
        int status = 0;
        {
            fortran::Io io;
            try {
                q_error(m, io, type, name, msg);
            } catch (const fortran::Stop& stop) {
                status = fortran::report_stop(stop);
            }
        }
        std::exit(status);  // NOLINT(concurrency-mt-unsafe)
    });
    EXPECT_EQ(test::ending_differences(port, reference), "");
    EXPECT_NE(reference.exit.err.find("Too many warnings"), std::string::npos);
}

void setconfig_case(const std::string& name, int iquad, const Settings& settings,
                    const std::string& cfg) {
    std::map<std::string, std::string> files;
    if (!cfg.empty()) {
        files["xnl4v5.cfg"] = cfg;
    }
    expect_same(
        name, settings, [iquad] { __m_xnldata_MOD_q_setconfig(&iquad); },
        [iquad](model::Modules& m, fortran::Io& io) { q_setconfig(m, io, iquad); }, files);
}

TEST(QSetconfig, MatchesReference) {
    const Settings logged = [](model::MXnldata& x) {
        x.iq_log = 1;
        x.iq_prt = 1;
        x.iq_screen = 1;
    };
    const std::string all =
        "DSTEP 0.2\nF_DMAX 70\nF_KRAT 3\nFF_TAIL 0.8\nF_FRAC 0.2\nNLOCUS 24\nSECTOR 100\n"
        "GEOM 1\nCOMPACT 0\nCOUPLING 2\nDISPER 2\nDSCALE 1\nFILT 0\nGAULEG 6\nGRID 2\n"
        "INTEG 1\nINTERP 2\nLOCUS 3\nLOGGING 2\nLUMPING 4\nMAKE 2\nMODIFY 0\nNSIMP 12\n"
        "PRINT 3\nSCREEN 2\nSEARCH 1\nSYM 0\nT13 1\nTAIL 0\nTEST 1\nTRACE 1\nTRANSF 2\n"
        "XDIA 1\nunknown 5\nmtest 3 5 2 4\n";
    for (const int iquad : {1, 2, 3}) {
        const std::string where = "IQUAD " + std::to_string(iquad);
        setconfig_case("no file, " + where, iquad, [](model::MXnldata& /*x*/) {}, "");
        setconfig_case("no file, logged, " + where, iquad, logged, "");
        setconfig_case("every key, logged, " + where, iquad, logged, all);
    }
    setconfig_case("geometric scaling, quiet", 1, [](model::MXnldata& /*x*/) {}, "GEOM 1\n");
    setconfig_case(
        "lower case and fractions", 3, [](model::MXnldata& /*x*/) {},
        "print 1\nnlocus 25.7\nsector 90.5\nscreen 1\ngeom 1\n");
    setconfig_case("invalid IQUAD", 0, [](model::MXnldata& x) { x.iq_screen = 1; }, "");
    setconfig_case("invalid IQUAD, quiet", 7, [](model::MXnldata& /*x*/) {}, "");
}

void chkconfig_case(const std::string& name, const Settings& settings) {
    expect_same(
        name, settings, [] { __m_xnldata_MOD_q_chkconfig(); },
        [](model::Modules& m, fortran::Io& io) { q_chkconfig(m, io); },
        {{"xnl5_errors.txt", kErrors}});
}

TEST(QChkconfig, MatchesReference) {
    chkconfig_case("valid", [](model::MXnldata& /*x*/) {});
    chkconfig_case("first set", [](model::MXnldata& x) {
        x.qf_tail = -0.5F;
        x.iq_cple = 4;
        x.iq_compact = 2;
        x.iq_filt = -1;
        x.iq_gauleg = -1;
        x.iq_geom = 2;
        x.iq_interp = 0;
        x.iq_dscale = 2;
        x.iq_nsimp = 4;
        x.iq_disp = 0;
        x.iq_grid = 0;
    });
    chkconfig_case("geometric scaling in shallow water", [](model::MXnldata& x) {
        x.iq_disp = 2;
        x.iq_geom = 1;
        x.iq_lump = 3;
        x.iq_gauleg = 3;
        x.iq_nsimp = 13;
    });
    chkconfig_case("second set", [](model::MXnldata& x) {
        x.iq_integ = -1;
        x.iq_log = -1;
        x.iq_locus = 4;
        x.iq_lump = -2;
        x.iq_make = 4;
        x.iq_mod = 0;
        x.klocus = 10;
        x.iq_prt = -1;
        x.iq_sym = 2;
        x.iq_test = -1;
        x.iq_trf = 4;
    });
    chkconfig_case("third set", [](model::MXnldata& x) {
        x.iq_mod = 2;
        x.iq_make = 0;
        x.fqmin = -0.1F;
        x.fqmax = -0.2F;
        x.nkq = 0;
        x.naq = 0;
        x.nlocus0 = 5;
        x.q_sector = 30.F;
        x.q_dstep = 0.05F;
    });
    chkconfig_case("large sector and step", [](model::MXnldata& x) {
        x.q_sector = 190.F;
        x.q_dstep = 2000.F;
        x.iq_trf = -1;
        x.iq_cple = 0;
    });
}

void summary_case(const std::string& name, const Settings& settings) {
    expect_same(
        name, settings, [] { __m_xnldata_MOD_q_summary(); },
        [](model::Modules& m, fortran::Io& io) { q_summary(m, io); });
}

TEST(QSummary, MatchesReference) {
    summary_case("quiet", [](model::MXnldata& /*x*/) {});
    for (int k = 0; k < 6; ++k) {
        summary_case("settings " + std::to_string(k), [k](model::MXnldata& x) {
            x.iq_prt = 1;
            x.iq_type = 1 + (k % 3);
            x.iq_grid = 1 + ((k + 1) % 3);
            x.iq_compact = k % 2;
            x.iq_dscale = (k + 1) % 2;
            x.iq_screen = k % 3;
            x.iq_search = k % 2;
            x.iq_qrule = 1 + (k % 3);
            x.iq_cple = 1 + (k % 5);
            x.iq_disp = 1 + (k % 3);
            x.iq_filt = k % 2;
            x.iq_locus = 1 + (k % 3);
            x.iq_sym = (k + 1) % 2;
            x.iq_make = 1 + (k % 3);
            x.iq_interp = 1 + (k % 2);
            x.iq_lump = k % 2 == 0 ? 0 : 6;
            x.iq_mod = (k + 1) % 2;
            x.iq_tail = k % 2;
            x.iq_trace = k % 2;
            x.iq_integ = k % 4;
            x.iq_t13 = k % 2;
            x.iq_trf = k % 4;
        });
    }
}

// Q_ALLOCATE allocates the arrays again, after XNL_INIT allocated them.
TEST(QAllocate, MatchesReference) {
    for (const int iq_geom : {0, 1}) {
        for (const int iq_log : {0, 1}) {
            const std::string name =
                "IQ_GEOM " + std::to_string(iq_geom) + ", IQ_LOG " + std::to_string(iq_log);
            expect_same(
                name,
                [&](model::MXnldata& x) {
                    x.iq_geom = iq_geom;
                    x.iq_log = iq_log;
                    x.nlocus0 = 20 + (10 * iq_geom);
                    x.klocus = 16;
                },
                [] { __m_xnldata_MOD_q_allocate(); },
                [](model::Modules& m, fortran::Io& io) { q_allocate(m, io); });
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
