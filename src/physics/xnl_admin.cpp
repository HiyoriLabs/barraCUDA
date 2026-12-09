// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from mod_xnl4v5.f90: the administration of MODULE M_XNLDATA,
// Q_SETVERSION, Q_STACK, Q_ERROR, Q_SETCONFIG, Q_CHKCONFIG, Q_SUMMARY and
// Q_ALLOCATE.

#include <string>
#include <string_view>

#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/stop.hpp"
#include "physics/m_fileio.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"

namespace barracuda::swan {

namespace {

using fortran::Bounds;
using fortran::trim;

// LEN_TRIM of a dummy argument.
int len_trim(std::string_view text) {
    return static_cast<int>(trim(text).size());
}

// TRIM(QBASE)//suffix.
std::string qbase_file(const model::MXnldata& x, std::string_view suffix) {
    return std::string(x.qbase.trimmed()) + std::string(suffix);
}

}  // namespace

void q_setversion(model::Modules& m) {
    // Written by MODULE5 of G. van Vledder.
    m.m_xnldata.q_version = "GurboQuad  Version: 5.03 Build: 174 Date: 2007/06/01 [STN]";
}

void q_stack(model::Modules& m, fortran::Io& io, std::string_view mod_name) {
    auto& x = m.m_xnldata;

    if (x.iq_trace > 0) {
        if (x.iq_prt > 0) {
            io.write(x.luq_prt, "(2a)") << "TRACE -> " << trim(mod_name);
        }
        if (x.iq_test > 0) {
            io.write(x.luq_tst, "(2a)") << "TRACE -> " << trim(mod_name);
        }
        if (x.iq_screen >= 2) {
            io.write(x.iscreen, "(2a)") << "TRACE -> " << trim(mod_name);
        }
    }

    // MOD_NAME is the task, '+' or '-', and the name of the routine.
    const int mod_len = len_trim(mod_name);
    const char mod_task = mod_name.empty() ? ' ' : mod_name[0];
    const std::string_view name = mod_len >= 2
                                      ? mod_name.substr(1, static_cast<std::size_t>(mod_len - 1))
                                      : std::string_view{};
    x.sub_name = name;

    if (mod_task == '+') {
        x.iq_stack = x.iq_stack + 1;

        if (x.iq_stack > model::MXnldata::mq_stack) {
            q_error(m, io, "e", "STACKMAX", " ");
            return;
        }
        x.cstack(x.iq_stack) = name;
    } else if (mod_task == '-') {
        // Remove the name from the stack.
        if (fortran::equal(name, x.cstack(x.iq_stack).view())) {
            x.iq_stack = x.iq_stack - 1;
        } else {
            io.write(x.luq_err, "(a)") << "Module name:" << mod_name;
            q_error(m, io, "e", "STACKNAME", " ");
            return;
        }
    } else {
        q_error(m, io, "e", "STACKCALL", " ");
    }
}

void q_error(model::Modules& m, fortran::Io& io, std::string_view err_type,
             std::string_view err_name, std::string_view err_msg) {
    auto& x = m.m_xnldata;
    auto& f = m.m_fileio;
    // -finit-local-zero starts QLINE as NUL bytes.
    fortran::Character<80> qline{};
    int iuerr = 0;
    int iutxt = 0;

    f.tempfile = qbase_file(x, ".err");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_err, iuerr);

    // The unit of the error file.
    if (x.iq_log >= 1) {
        io.write(x.luq_log, "(a,i4)")
            << "Q_ERROR: " + qbase_file(x, ".ERR connected to unit:") << x.luq_err;
    }

    // A header before the first error or warning.
    if (x.iq_warn == 0 && x.iq_err == 0) {
        io.write(x.luq_err, "(a)") << x.q_version;
        io.write(x.luq_err, "(a)")
            << "------------------------------------------------------------";
    }

    if (fortran::index("wW", err_type) > 0) {
        x.iq_warn = x.iq_warn + 1;
        io.write(x.luq_err, "(a,i4)") << "Warning or non-terminating error:" << x.iq_warn;
        io.write(x.luq_err, "(a,a)") << "Name of error:" << trim(err_name);
    } else if (fortran::index("eE", err_type) > 0) {
        x.iq_err = x.iq_err + 1;
        io.write(x.luq_err, "(a,i4)") << "Terminating error:" << x.iq_err;
        io.write(x.luq_err, "(a,a)") << "Name of error:" << trim(err_name);
        io.write(6, "(1x,a,i4)") << "Terminating error:" << x.iq_err;
        io.write(6, "(1x,a,a)") << "Name of error:" << trim(err_name);
    }

    // The explanation of the error in the file QF_ERROR, set in XNL_INIT.
    const int ntext = len_trim(err_name);

    if (ntext > 0) {
        f.tempfile = x.qf_error;
        z_fileio(m, io, f.tempfile.span(), "OF", x.iufind, x.luq_txt, iutxt);

        if (iutxt < 0) {
            if (x.iq_log > 0) {
                io.write(x.luq_log, "(3a)") << "Q_ERROR: File " << x.qf_error.trimmed()
                                            << " does not exist in current directory";
            }
        } else {
            if (x.iq_log >= 1) {
                io.write(x.luq_log, "(a,i4)")
                    << "Q_ERROR: File Q_ERROR.TXT connected to unit:" << x.luq_txt;
            }
            const auto read_line = [&] {
                auto read = io.read(x.luq_txt, "(a)", fortran::kIostat);
                read >> qline;
                return read.finish();
            };
            const auto name = err_name.substr(0, static_cast<std::size_t>(ntext));
            int iend = 0;

            // Every line of the file.
            while (iend == 0) {
                iend = read_line();
                if (iend == 0) {
                    // The code word.
                    if (qline.substr(1, ntext) == name) {
                        io.write(x.luq_err, "*");
                        io.write(x.luq_err, "(a)")
                            << "Explanation of error, and recommended action";
                        io.write(x.luq_err, "(a)")
                            << "--------------------------------------------";
                        io.write(x.luq_err, "(a)") << qline.trimmed();

                        // The lines that follow, up to the end of the file
                        // or a line that does not start with a blank.
                        int ispace = 1;
                        while (ispace == 1) {
                            iend = read_line();

                            if (iend == 0) {
                                if (qline(1) == ' ') {
                                    io.write(x.luq_err, "(a)") << qline.trimmed();
                                } else {
                                    ispace = 0;
                                }
                            } else {
                                ispace = 0;
                            }
                        }
                    }
                }
            }

            (void)io.close(x.luq_txt);
            if (x.iq_log >= 1) {
                io.write(x.luq_log, "(3a,i4)") << "Q_ERROR: File " << x.qf_error.trimmed()
                                               << "  disconnected from unit:" << x.luq_txt;
            }
        }
    }

    if (len_trim(err_msg) > 0) {
        io.write(x.luq_err, "*");
        io.write(x.luq_err, "(a)") << "Additional message from point of occurrence:";
        io.write(x.luq_err, "(a)") << trim(err_msg);
        io.write(x.luq_err, "*");
    }

    // The stack of routines, where the error occurred.
    io.write(x.luq_err, "(a)") << "Trace of error";
    io.write(x.luq_err, "(a)") << "--------------";
    for (int j_stack = 1; j_stack <= x.iq_stack; ++j_stack) {
        io.write(x.luq_err, "(1x,i4,2x,a)") << j_stack << x.cstack(j_stack).trimmed();
    }

    io.write(x.luq_err, "*");

    if (x.iq_warn > 10) {
        throw fortran::Stop("Too many warnings");
    }
}

void q_setconfig(model::Modules& m, fortran::Io& io, int iquad) {
    auto& x = m.m_xnldata;
    auto& f = m.m_fileio;
    int iuerr = 0;
    // -finit-local-zero starts CPAR as NUL bytes and RPAR at zero.
    fortran::Character<10> cpar{};
    float rpar = 0.F;

    q_stack(m, io, "+q_setconfig");

    // The default settings, which always work.
    x.nlocus0 = 30;
    x.iq_compact = 1;
    x.id_facmax = 2;
    x.iq_filt = 1;
    x.iq_gauleg = 0;
    x.iq_interp = 1;
    x.iq_locus = 2;
    x.iq_lump = 0;
    x.iq_make = 1;
    x.iq_mod = 1;
    x.iq_nsimp = 0;
    x.iq_qrule = 1;
    x.iq_search = 0;
    x.iq_sym = 1;
    x.iq_tail = 1;

    // No output to the DIA configuration file.
    x.iq_xdia = 0;

    // The filters that restrict the integration space.
    x.qf_krat = 2.5F;
    x.qf_dmax = 75.0F;
    x.qf_frac = 0.1F;

    x.q_sector = 120.F;

    // The parametric tail starts at 0.75 times the highest frequency.
    x.ff_tail = 0.75F;

    if (iquad == 1) {
        // Deep water.
        x.iq_geom = 0;
        x.iq_dscale = 0;
        x.iq_disp = 1;
        x.iq_cple = 1;
    } else if (iquad == 2) {
        // Deep water with the WAM depth scaling of Herterich and Hasselmann.
        x.iq_geom = 0;
        x.iq_dscale = 1;
        x.iq_disp = 1;
        x.iq_cple = 1;
    } else if (iquad == 3) {
        // Finite depth.
        x.iq_dscale = 0;
        x.iq_disp = 2;
        x.iq_geom = 0;
        x.iq_cple = 2;
    } else {
        if (x.iq_screen > 0) {
            io.write(x.iscreen, "(a,i4)") << "Q_SETCONFIG: iquad=" << iquad;
        }
        q_error(m, io, "e", "IQUAD", "No valid value of iquad has been given, default settings");
        io.write(x.luq_err, "(a,i4)") << "Q_SETCONFIG: Value of IQUAD:" << iquad;
        q_stack(m, io, "-q_setconfig");
        return;
    }

    // No test output.
    x.iq_integ = 0;
    x.iq_trf = 0;
    x.iq_t13 = 0;

    // The ranges of the test output of the transformation and integration.
    x.mk_a = 10;
    x.mk_b = 11;
    x.ma_a = 1;
    x.ma_b = 3;

    // Settings from the configuration file, if it exists.
    f.tempfile = qbase_file(x, ".cfg");
    z_fileio(m, io, f.tempfile.span(), "OF", x.iufind, x.luq_cfg, iuerr);
    if (x.luq_cfg > 0) {
        if (x.iq_log >= 1) {
            io.write(x.luq_log, "*");
            io.write(x.luq_log, "(a)")
                << "Q_SETCONFIG: Configuration file " + qbase_file(x, ".cfg") + " has been found";
            io.write(x.luq_log, "(a,i4)")
                << "Q_SETCONFIG: " + qbase_file(x, ".cfg connected to :") << x.luq_cfg;
        }

        int iend = 0;

        while (iend == 0) {
            {
                auto read = io.read(x.luq_cfg, "*", fortran::kIostat);
                read >> cpar >> rpar;
                iend = read.finish();
            }

            z_upper(cpar.span());

            if (iend == 0) {
                const std::string_view key = cpar.trimmed();
                const auto is = [&](std::string_view name) { return fortran::equal(key, name); };
                if (is("DSTEP")) {
                    x.q_dstep = rpar;
                }
                if (is("F_DMAX")) {
                    x.qf_dmax = rpar;
                }
                if (is("F_KRAT")) {
                    x.qf_krat = rpar;
                }
                if (is("FF_TAIL")) {
                    x.ff_tail = rpar;
                }
                if (is("F_FRAC")) {
                    x.qf_frac = rpar;
                }
                if (is("NLOCUS")) {
                    x.nlocus0 = static_cast<int>(rpar);
                }
                if (is("SECTOR")) {
                    x.q_sector = rpar;
                }

                if (is("GEOM")) {
                    x.iq_geom = static_cast<int>(rpar);
                    if (x.iq_geom == 1) {
                        x.iq_geom = 0;
                        if (x.iq_screen > 0) {
                            io.write(x.iscreen, "(a)") << "Q_SETCONFIG: geometric scaling disabled";
                        }
                        if (x.iq_prt >= 1) {
                            io.write(x.luq_prt, "(a)") << "Q_SETCONFIG: geometric scaling disabled";
                        }
                    }
                }
                if (is("COMPACT")) {
                    x.iq_compact = static_cast<int>(rpar);
                }
                if (is("COUPLING")) {
                    x.iq_cple = static_cast<int>(rpar);
                }
                if (is("DISPER")) {
                    x.iq_disp = static_cast<int>(rpar);
                }
                if (is("DSCALE")) {
                    x.iq_dscale = static_cast<int>(rpar);
                }
                if (is("FILT")) {
                    x.iq_filt = static_cast<int>(rpar);
                }
                if (is("GAULEG")) {
                    x.iq_gauleg = static_cast<int>(rpar);
                    x.iq_qrule = 3;
                }
                if (is("GRID")) {
                    x.iq_grid = static_cast<int>(rpar);
                }
                if (is("INTEG")) {
                    x.iq_integ = static_cast<int>(rpar);
                }
                if (is("INTERP")) {
                    x.iq_interp = static_cast<int>(rpar);
                }
                if (is("LOCUS")) {
                    x.iq_locus = static_cast<int>(rpar);
                }
                if (is("LOGGING")) {
                    x.iq_log = static_cast<int>(rpar);
                }
                if (is("LUMPING")) {
                    x.iq_lump = static_cast<int>(rpar);
                }
                if (is("MAKE")) {
                    x.iq_make = static_cast<int>(rpar);
                }
                if (is("MODIFY")) {
                    x.iq_mod = static_cast<int>(rpar);
                }
                if (is("NSIMP")) {
                    x.iq_nsimp = static_cast<int>(rpar);
                    x.iq_qrule = 2;
                }
                if (is("PRINT")) {
                    x.iq_prt = static_cast<int>(rpar);
                }
                if (is("SCREEN")) {
                    x.iq_screen = static_cast<int>(rpar);
                }
                if (is("SEARCH")) {
                    x.iq_search = static_cast<int>(rpar);
                }
                if (is("SYM")) {
                    x.iq_sym = static_cast<int>(rpar);
                }
                if (is("T13")) {
                    x.iq_t13 = static_cast<int>(rpar);
                }
                if (is("TAIL")) {
                    x.iq_tail = static_cast<int>(rpar);
                }
                if (is("TEST")) {
                    x.iq_test = static_cast<int>(rpar);
                }
                if (is("TRACE")) {
                    x.iq_trace = static_cast<int>(rpar);
                }
                if (is("TRANSF")) {
                    x.iq_trf = static_cast<int>(rpar);
                }
                if (is("XDIA")) {
                    x.iq_xdia = static_cast<int>(rpar);
                }

                if (is("MTEST")) {
                    (void)io.backspace(x.luq_cfg);
                    {
                        auto read = io.read(x.luq_cfg, "*", fortran::kIostat);
                        read >> cpar >> x.mk_a >> x.mk_b >> x.ma_a >> x.ma_b;
                        iend = read.finish();
                    }
                    if (x.iq_prt >= 1) {
                        io.write(x.luq_prt, "(a,4i4)")
                            << "Q_SETCONFIG MTEST:" << x.mk_a << x.mk_b << x.ma_a << x.ma_b;
                    }
                }
            }
        }

        (void)io.close(x.luq_cfg);

        if (x.iq_log >= 1) {
            io.write(x.luq_log, "(a,i4)")
                << "Q_SETCONFIG: " + qbase_file(x, ".cfg disconnected from :") << x.luq_cfg;
        }
    } else {
        if (x.iq_log >= 1) {
            io.write(x.luq_log, "*");
            io.write(x.luq_log, "(a)")
                << "Q_SETCONFIG: Configuration file " + qbase_file(x, ".CFG has not been found");
        }
    }

    q_stack(m, io, "-q_setconfig");
}

void q_chkconfig(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;

    q_stack(m, io, "+Q_CHKCONFIG");

    if (x.qf_tail > -1.F) {
        q_error(m, io, "e", "CONFIG", "Incorrect power of spectral: qf_tail");
    }

    if (x.iq_cple < 1 || x.iq_cple > 3) {
        q_error(m, io, "e", "CONFIG", "Invalid option for coupling coefficient iq_cple");
    }

    if (x.iq_compact < 0 || x.iq_compact > 1) {
        q_error(m, io, "e", "CONFIG", "iq_compact /= 0,1");
    }

    if (x.iq_filt < 0 || x.iq_filt > 1) {
        q_error(m, io, "e", "CONFIG", "iq_filt /= 0,1");
    }

    if (x.iq_gauleg < 0) {
        q_error(m, io, "e", "CONFIG", "iq_gauleg <0");
    }

    if (x.iq_geom < 0 || x.iq_geom > 1) {
        q_error(m, io, "e", "CONFIG", "iq_geom /= 0,1");
    }

    if (x.iq_interp < 1 || x.iq_interp > 2) {
        q_error(m, io, "e", "CONFIG", "iq_interp /= 1,2");
    }

    if (x.iq_disp > 1 && x.iq_geom == 1) {
        q_error(m, io, "e", "CONFIG", "Invalid combination of iq_disp & iq_geom");
        io.write(x.luq_err, "(a,2i4)") << "Q_CHKCONFIG: iq_disp iq_geom:" << x.iq_disp << x.iq_geom;
    }

    if (x.iq_dscale < 0 || x.iq_dscale > 1) {
        q_error(m, io, "e", "CONFIG", "Invalid value for IQ_DSCALE");
        io.write(x.luq_err, "(a,i4)") << "Q_CHKCONFIG: iq_dscale:" << x.iq_dscale;
    }

    if (x.iq_lump > 0 && x.iq_gauleg > 0) {
        q_error(m, io, "e", "CONFIG", "Lumping and Gauss-Legendre interpolation not together");
        io.write(x.luq_err, "(a,2i4)")
            << "Q_CHKCONFIG: iq_lump iq_gauleg:" << x.iq_lump << x.iq_gauleg;
    }

    if ((x.iq_nsimp > 0 && x.iq_nsimp < 10) || fortran::mod(x.iq_nsimp, 2) != 0) {
        q_error(m, io, "e", "CONFIG", "Number of points for Simpson rule incorrect");
        io.write(x.luq_err, "(a,2i4)") << "Q_CHKCONFIG: iq_nsimp:" << x.iq_nsimp << x.iq_gauleg;
    }

    if (x.iq_dscale < 0 || x.iq_dscale > 1) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_DSCALE, (0,1)");
    }

    if (x.iq_disp < 1 || x.iq_disp > 2) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_DISP [DISP],(1,2) ");
    }

    if (x.iq_grid < 1 || x.iq_grid > 3) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_GRID, (1,2,3)");
    }

    if (x.iq_integ < 0 || x.iq_make > 3) {
        q_error(m, io, "e", "CONFIG", "Invalid value for iq_integ");
        io.write(x.luq_err, "(a,2i4)") << "Q_CHKCONFIG: iq_integ:" << x.iq_integ;
    }

    if (x.iq_log < 0) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_LOG, (>=0) ");
    }

    if (x.iq_locus < 0 || x.iq_locus > 3) {
        q_error(m, io, "e", "CONFIG", "Incorrect specifier for locus method");
    }

    if (x.iq_lump < 0) {
        q_error(m, io, "e", "CONFIG", "Invalid value for iq_lump");
        io.write(x.luq_err, "(1x,a,2i4)") << "iq_lump:" << x.iq_lump;
    }

    if (x.iq_make < 1 || x.iq_make > 3) {
        q_error(m, io, "e", "CONFIG", "Invalid value for iq_make");
        io.write(x.luq_err, "(a,2i4)") << "Q_CHKCONFIG: iq_make:" << x.iq_make;
    }

    if (x.iq_mod < 0 || x.iq_mod > 1) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_MOD [MOD] (0,1)");
    }

    if (x.iq_mod == 0 && x.klocus < x.nlocus0) {
        q_error(m, io, "e", "CONFIG", "klocus < nlocus0");
        io.write(x.luq_err, "(a)")
            << "Q_CHKCONFIG: Lumping or Gauss-Integration enabled when IMOD=0";
    }

    if (x.iq_prt < 0) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_PRT, (>=0) ");
    }

    if (x.iq_sym < 0 || x.iq_sym > 1) {
        q_error(m, io, "e", "CONFIG", "Incorrect value of IQ_SYM /=[0,1]");
    }

    if (x.iq_test < 0) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_TEST, (>=0) ");
    }

    if (x.iq_trf < 0 || x.iq_trf > 3) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for IQ_TRF ");
    }

    // The spectral grid.
    if (x.fqmin < 0.F) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for FQMIN");
    }

    if (x.fqmax < 0.F) {
        q_error(m, io, "e", "CONFIG", "Incorrect value for FQMAX");
    }

    if (x.fqmax <= x.fqmin) {
        q_error(m, io, "e", "CONFIG", "fmax <= fmin");
    }

    if (x.nkq < 1) {
        q_error(m, io, "e", "CONFIG", "Number of wave numbers NKQ < 0");
    }

    if (x.naq < 1) {
        q_error(m, io, "e", "CONFIG", "Number of directions NKQ < 0");
    }

    if (x.nlocus0 < 6) {
        q_error(m, io, "e", "CONFIG", "Preferred number of points on locus NLOCUS0 < 6");
    }

    if (x.q_sector < 40.F || x.q_sector > 180.F) {
        q_error(m, io, "e", "CONFIG", "Sector too small (<40) or too large (>180)");
    }

    if (x.q_dstep < 0.1F || x.q_dstep > 1000.F) {
        q_error(m, io, "e", "CONFIG", "Value of Q_DSTEP outside range 0.1 - 1000");
        io.write(x.luq_err, "(a,f8.2)") << "Q_CHKCONFIG: Q_DSTEP:" << x.q_dstep;
    }

    q_stack(m, io, "-Q_CHKCONFIG");
}

void q_summary(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;
    const int prt = x.luq_prt;

    q_stack(m, io, "+q_summary");

    // The settings of the computation of the quadruplets.
    if (x.iq_prt > 0) {
        io.write(prt, "*");
        io.write(prt, "(a)") << "Summary of settings for QUAD computation";
        io.write(prt, "(a)") << "------------------------------------------------";
        io.write(prt, "(a,i4)") << "Number of wave numbers          :" << x.nkq;
        io.write(prt, "(a,i4)") << "Number of directions            :" << x.naq;
        io.write(prt, "(a,f10.5)") << "Minimum frequency (Hz)          :" << x.fqmin;
        io.write(prt, "(a,f10.5)") << "Maximum frequency (Hz)          :" << x.fqmax;
        io.write(prt, "(a,i4)") << "Preferred number of locus points:" << x.nlocus0;

        io.write(prt, "*");
        io.write(prt, "(a,f10.3)") << "Gravitational acceleration:" << x.q_grav;

        io.write(prt, "*");
        if (x.iq_type == 1) {
            io.write(prt, "(a)") << "IQUAD = 1: Deep water";
        }
        if (x.iq_type == 2) {
            io.write(prt, "(a)") << "IQUAD = 2: Deep water & WAM depth scaling";
        }
        if (x.iq_type == 3) {
            io.write(prt, "(a)") << "IQUAD = 3: Direct finite depth calculation";
        }
        io.write(prt, "*");

        io.write(prt, "(a,f5.2)") << "Step size in m of BQF coding:" << x.q_dstep;
        io.write(prt, "*");

        if (x.iq_grid == 1) {
            io.write(prt, "(a)") << "Symmetric sector grid";
        }
        if (x.iq_grid == 2) {
            io.write(prt, "(a)") << "Non-symmetric sector grid";
        }
        if (x.iq_grid == 3) {
            io.write(prt, "(a)") << "Non-symmetric full circle grid";
        }

        io.write(prt, "*");
        if (x.iq_compact == 0) {
            io.write(prt, "(a)") << "No compacting of data along locus";
        }
        if (x.iq_compact == 1) {
            io.write(prt, "(a)") << "Compact data along locus by eliminating zero contributions";
        }

        io.write(prt, "*");
        if (x.iq_dscale == 0) {
            io.write(prt, "(a)") << "No WAM depth scaling";
        }
        if (x.iq_dscale == 1) {
            io.write(prt, "(a)") << "WAM depth scaling of transfer";
        }

        io.write(prt, "*");
        if (x.iq_screen == 0) {
            io.write(prt, "(a)") << "No output to screen";
        }
        if (x.iq_screen >= 1) {
            io.write(prt, "(a)") << "Intermediate output to screen";
        }
        if (x.iq_screen >= 2) {
            io.write(prt, "(a)") << "Intermediate output to screen + subroutine tracing";
        }
        io.write(prt, "*");

        io.write(prt, "*");
        if (x.iq_search == 0) {
            io.write(prt, "(a)") << "No search is carried out for nearest QUAD grid";
        }
        if (x.iq_search == 1) {
            io.write(prt, "(a)") << "A search is carried out for nearest QUAD grid";
        }

        io.write(prt, "*");
        if (x.iq_qrule == 1) {
            io.write(prt, "(a)") << "Trapezoid rule for quadrature";
        }
        if (x.iq_qrule == 2) {
            io.write(prt, "(a,i4)") << "Simpson rule for quadruture  N=" << x.iq_nsimp;
        }
        if (x.iq_qrule == 3) {
            io.write(prt, "(a,i4)") << "Gauss-Legendre integration with N=" << x.iq_gauleg;
        }

        io.write(prt, "*");
        if (x.iq_cple == 1) {
            io.write(prt, "(a)") << "Deep water coupling coefficient of Webb";
        }
        if (x.iq_cple == 2) {
            io.write(prt, "(a)") << "Finite depth coupling coefficient of H&H";
        }
        if (x.iq_cple == 3) {
            io.write(prt, "(a)") << "Finite depth coupling coefficient of Gorman";
        }
        if (x.iq_cple == 4) {
            io.write(prt, "(a)") << "Deep water coefficient of Zakharov";
        }
        if (x.iq_cple == 5) {
            io.write(prt, "(a)") << "Finite depth coefficient of Zakharov";
        }

        io.write(prt, "*");
        if (x.iq_disp == 1) {
            io.write(prt, "(a)") << "Deep water dispersion relation";
        }
        if (x.iq_disp == 2) {
            io.write(prt, "(a)") << "Finite depth linear dispersion relation";
        }
        if (x.iq_disp == 3) {
            io.write(prt, "(a)") << "Non linear finite depth dispersion";
        }

        io.write(prt, "*");
        if (x.iq_filt == 0) {
            io.write(prt, "(a)") << "Filtering of quadruplets off";
        }
        if (x.iq_filt == 1) {
            io.write(prt, "(a)") << "Filtering of quadruplets on";
            io.write(prt, "*");
            io.write(prt, "(a,f8.2)") << "Maximum ratio of k1 and k3        :" << x.qf_krat;
            io.write(prt, "(a,f8.2)") << "Maximum directional difference    :" << x.qf_dmax;
            io.write(prt, "(a,e12.3)") << "Fraction of maximum energy density:" << x.qf_frac;
        }

        io.write(prt, "*");
        if (x.iq_locus == 1) {
            io.write(prt, "(a)") << "Compute locus with polar method with fixed k-step";
        }
        if (x.iq_locus == 2) {
            io.write(prt, "(a)") << "Compute locus with polar method using adaptive k-step";
        }
        if (x.iq_locus == 3) {
            io.write(prt, "(a)") << "Compute locus with polar method using geometric k-step";
        }

        io.write(prt, "*");
        if (x.iq_sym == 0) {
            io.write(prt, "(a)") << "Handling of symmetries disabled";
        }
        if (x.iq_sym == 1) {
            io.write(prt, "(a)") << "Handling of symmetries enabled";
        }

        io.write(prt, "*");
        if (x.iq_make == 1) {
            io.write(prt, "(a)") << "Make quadruplet grid when necessary";
        }
        if (x.iq_make == 2) {
            io.write(prt, "(a)") << "Always make quadruplet grid";
        }
        if (x.iq_make == 3) {
            io.write(prt, "(a)") << "Stop after generation of quadruplet grid";
        }

        io.write(prt, "*");
        if (x.iq_interp == 1) {
            io.write(prt, "(a)") << "Apply bi-linear interpotion to retrieve action density";
        }
        if (x.iq_interp == 2) {
            io.write(prt, "(a)") << "Take nearest bin to retrieve action density";
        }

        io.write(prt, "*");
        if (x.iq_lump == 0) {
            io.write(prt, "(a)") << "Lumping of coefficients along locus disabled";
        }
        if (x.iq_lump > 0) {
            io.write(prt, "(a)") << "Lumping of coefficients along locus enabled";
        }

        io.write(prt, "*");
        if (x.iq_mod == 0) {
            io.write(prt, "(a)") << "?X? Spacing of point along locus as initially computed";
        }
        if (x.iq_mod == 1) {
            io.write(prt, "(a)") << "Equidistant spacing of points along locus";
        }

        io.write(prt, "*");
        if (x.iq_tail == 0) {
            io.write(prt, "(a)") << "No parametric tail is added";
        }
        if (x.iq_tail == 1) {
            io.write(prt, "(a,f8.2,a)")
                << "Parametric tail is added from " << x.ff_tail << " times maximum frequency";
        }

        io.write(prt, "*");
        if (x.iq_trace == 0) {
            io.write(prt, "(a)") << "Subroutine tracing disabled";
        }
        if (x.iq_trace > 0) {
            io.write(prt, "(a)") << "Subroutine tracing enabled";
        }

        io.write(prt, "*");
        io.write(prt, "(a,i4)") << "IQ_INTEG:" << x.iq_integ;
        if (x.iq_integ == 0) {
            io.write(prt, "(a)") << "No test output of integration";
        }
        if (x.iq_integ == 1) {
            io.write(prt, "(a)") << "Summary output of integration per locus";
        }
        if (x.iq_integ == 2) {
            io.write(prt, "(a)") << "Extended output of integration along locus";
        }
        if (x.iq_integ == 3) {
            io.write(prt, "(a)") << "Line function along locus";
        }

        io.write(prt, "*");
        if (x.iq_t13 == 0) {
            io.write(prt, "(a)") << "No test output of T13 integration";
        }
        if (x.iq_t13 == 1) {
            io.write(prt, "(a)") << "Summary output of T13 integration";
        }

        io.write(prt, "*");

        io.write(prt, "*");
        io.write(prt, "(a,i4)") << "Level of printed output        :" << x.iq_prt;
        io.write(prt, "(a,i4)") << "Level of logging output        :" << x.iq_log;
        io.write(prt, "(a,i4)") << "Level of test output           :" << x.iq_test;
        io.write(prt, "(a,i4)") << "Level of trace output          :" << x.iq_trace;
        io.write(prt, "(a,i4)") << "Level of transformation output :" << x.iq_trf;
        io.write(prt, "(a)") << "----------------------------------------------";
    }

    q_stack(m, io, "-q_summary");
}

void q_allocate(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;

    q_stack(m, io, "+q_allocate");

    // The sizes of the k-elements and theta-elements of the grid.
    int mkq = 0;
    if (x.iq_geom == 0) {
        mkq = (x.nkq * (x.nkq + 1)) / 2;
    } else {
        mkq = x.nkq;
    }

    const int maq = (x.naq / 2) + 1;
    x.mlocus = static_cast<int>(1.3F * static_cast<float>(x.nlocus0));

    if (x.iq_log >= 1) {
        io.write(x.luq_log, "(a,4i4)")
            << "Q_ALLOCATE:  mkq maq mlocus klocus:" << mkq << maq << x.mlocus << x.klocus;
    }

    // ALLOCATE after DEALLOCATE of an allocated array.
    x.q_xk.allocate({Bounds(0, x.nkq)});
    x.q_sk.allocate({Bounds(0, x.nkq)});

    x.quad_nloc.allocate({mkq, maq});
    for (auto* a : {&x.quad_ik2, &x.quad_ia2, &x.quad_ik4, &x.quad_ia4}) {
        a->allocate({mkq, maq, x.klocus});
    }
    for (auto* a : {&x.quad_w1k2, &x.quad_w2k2, &x.quad_w3k2, &x.quad_w4k2, &x.quad_w1k4,
                    &x.quad_w2k4, &x.quad_w3k4, &x.quad_w4k4, &x.quad_zz, &x.quad_t2, &x.quad_t4,
                    &x.quad_cple, &x.quad_jac, &x.quad_sym, &x.quad_ws}) {
        a->allocate({mkq, maq, x.klocus});
    }

    for (auto* a :
         {&x.x2_loc,   &x.y2_loc,   &x.x4_loc,  &x.y4_loc,  &x.z_loc,   &x.s_loc,   &x.ds_loc,
          &x.jac_loc,  &x.cple_loc, &x.a_pol,   &x.c_pol,   &x.k_pol,   &x.sym_loc, &x.x2_mod,
          &x.y2_mod,   &x.x4_mod,   &x.y4_mod,  &x.z_mod,   &x.s_mod,   &x.ds_mod,  &x.jac_mod,
          &x.cple_mod, &x.sym_mod,  &x.k2m_mod, &x.k2a_mod, &x.k4m_mod, &x.k4a_mod, &x.wk_k2,
          &x.wa_k2,    &x.wt_k2,    &x.wk_k4,   &x.wa_k4,   &x.wt_k4}) {
        a->allocate({x.mlocus});
    }

    // The transformed locus and the integration along it.
    for (auto* a :
         {&x.r_ik2, &x.r_ia2, &x.r_ik4, &x.r_ia4, &x.t_ik2, &x.t_ia2, &x.t_ik4, &x.t_ia4}) {
        a->allocate({x.klocus});
    }
    for (auto* a : {&x.r_w1k2, &x.r_w2k2, &x.r_w3k2,  &x.r_w4k2,  &x.r_w1k4,  &x.r_w2k4,  &x.r_w3k4,
                    &x.r_w4k4, &x.r_zz,   &x.r_tail2, &x.r_tail4, &x.t_tail2, &x.t_tail4, &x.r_cple,
                    &x.r_jac,  &x.r_ws,   &x.r_sym,   &x.t_w1k2,  &x.t_w2k2,  &x.t_w3k2,  &x.t_w4k2,
                    &x.t_w1k4, &x.t_w2k4, &x.t_w3k4,  &x.t_w4k4,  &x.t_zz,    &x.t_cple,  &x.t_jac,
                    &x.t_ws,   &x.t_sym,  &x.dt13}) {
        a->allocate({x.klocus});
    }

    // The spectral grid.
    for (auto* a : {&x.q_k, &x.q_dk, &x.q_kpow, &x.q_f, &x.q_df, &x.q_sig, &x.q_dsig, &x.q_cg}) {
        a->allocate({x.nkq});
    }
    x.q_a.allocate({x.naq});
    x.q_ad.allocate({x.naq});

    x.nspec.allocate({x.nkq, x.naq});
    x.a.allocate({x.nkq, x.naq});
    x.nk1d.allocate({x.nkq});

    if (x.iq_log >= 1) {
        io.write(x.luq_log, "(a)") << "Q_ALLOCATE: size of arrays";
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: mkq  :" << mkq;
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: maq  :" << maq;
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: nkq  :" << x.nkq;
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: naq  :" << x.naq;
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: mlocus:" << x.mlocus;
        io.write(x.luq_log, "(a,i4)") << "Q_ALLOCATE: klocus:" << x.klocus;
    }

    q_stack(m, io, "-q_allocate");
}

}  // namespace barracuda::swan
