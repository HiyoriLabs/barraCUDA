// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from mod_xnl4v5.f90: the interaction grid of MODULE M_XNLDATA,
// Q_INIT, Q_CTRGRID, Q_SEARCHGRID, Q_MAKEGRID and Q_NEAREST.

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>

#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/m_fileio.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"

namespace barracuda::swan {

namespace {

// WRITE (unit) a and READ (unit) a of a whole array: one record of its
// elements in array element order.
template <typename T, std::size_t Rank>
void write_record(fortran::Io& io, int unit, const fortran::Array<T, Rank>& a) {
    auto write = io.write_unformatted(unit);
    for (fortran::Index i = 0; i < a.size(); ++i) {
        write << a.data()[i];
    }
}

template <typename T, std::size_t Rank>
int read_record(fortran::Io& io, int unit, fortran::Array<T, Rank>& a,
                fortran::Handles handles = {}) {
    auto read = io.read_unformatted(unit, handles);
    for (fortran::Index i = 0; i < a.size(); ++i) {
        read >> a.data()[i];
    }
    return read.finish();
}

}  // namespace

void q_init(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;
    const int prt = x.luq_prt;

    q_stack(m, io, "+q_init");

    // The power of the tail of N(k) from that of E(f), Note 13 of G.Ph. van
    // Vledder.
    x.qk_tail = (x.qf_tail - 2.F) / 2.F;

    if (x.iq_prt >= 2) {
        io.write(prt, "*");
        io.write(prt, "(a,f6.1)") << "Q_INIT:  E(f)_tail: " << x.qf_tail;
        io.write(prt, "(a,f6.1)") << "Q_INIT:  N(k)_tail: " << x.qk_tail;
    }

    // The absolute and relative accuracies.
    x.eps_q = 0.001F;
    x.eps_k = 1.e-5F;
    x.rel_k = 0.001F;

    x.sk_max = 500.F;
    x.wk_max = static_cast<float>(x.nkq) + 0.9999F;

    // The frequencies are geometrically spaced; in deep water the wave
    // numbers are too.
    x.q_ffac = math::pow(x.fqmax / x.fqmin, 1.F / (static_cast<float>(x.nkq) - 1.F));

    float ff = x.fqmin;

    if (x.iq_prt >= 2) {
        io.write(prt, "*");
        io.write(prt, "(a)") << "Basic wave numbers, frequencies";
    }

    for (int ikq = 1; ikq <= x.nkq; ++ikq) {
        x.q_f(ikq) = ff;
        x.q_sig(ikq) = (ff * 4.F) * c.pih;
        x.q_k(ikq) = z_wnumb(x.q_sig(ikq), x.q_depth, x.q_grav);
        x.q_kpow(ikq) = math::pow(x.q_k(1) / x.q_k(ikq), 7.5F);
        ff = ff * x.q_ffac;

        z_cmpcg(x.q_sig(ikq), x.q_depth, x.q_grav, x.q_cg(ikq));
        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i4,3f10.5,e12.4)")
                << "Q_INIT: ikq f sigma k k^p:" << ikq << x.q_f(ikq) << x.q_sig(ikq) << x.q_k(ikq)
                << x.q_kpow(ikq);
        }
    }

    // The extended wave numbers.
    if (x.iq_prt >= 2) {
        io.write(prt, "*");
        io.write(prt, "(a)") << "Extended wave numbers and spacing";
    }

    for (int ikq = 0; ikq <= x.nkq; ++ikq) {
        if (ikq == 0) {
            x.q_xk(ikq) = 0.F;
            x.q_sk(ikq) = x.q_k(1);
        } else if (ikq == x.nkq) {
            x.q_xk(ikq) = x.q_k(ikq);
            x.q_sk(ikq) = x.sk_max;
        } else {
            x.q_xk(ikq) = x.q_k(ikq);
            x.q_sk(ikq) = x.q_k(ikq + 1) - x.q_k(ikq);
        }
    }

    x.kqmin = x.q_k(1);
    x.kqmax = x.q_k(x.nkq);
    // Meaningful only in deep water, IQ_DISP 1.
    x.q_kfac = math::pow(x.kqmax / x.kqmin, 1.F / static_cast<float>(x.nkq - 1));

    // The widths of the bins.
    z_steps(x.q_f.data(), x.q_df.data(), x.nkq);
    z_steps(x.q_sig.data(), x.q_dsig.data(), x.nkq);
    z_steps(x.q_k.data(), x.q_dk.data(), x.nkq);

    if (x.iq_prt >= 2) {
        io.write(prt, "*");
        io.write(prt, "(a)") << "Q_INIT: Additional information";
        io.write(prt, "(a,f8.1)") << "Q_depth (m):" << x.q_depth;
        io.write(prt, "(a,i3)") << "Number of frequencies:" << x.nkq;
        io.write(prt, "(a,f8.4)") << "Geometric f-spacing factor:" << x.q_ffac;
        io.write(prt, "(a,f8.4)") << "Geometric k-spacing factor:" << x.q_kfac;
        io.write(prt, "(a,2f8.3)") << "fmin fmax (Hz):" << x.fqmin << x.fqmax;
        io.write(prt, "(a,2f8.3)") << "kmin kmax (Hz):" << x.kqmin << x.kqmax;
        io.write(prt, "*");

        io.write(prt, "*")
            << "     i      f         df       sig      dsig       k         dk         cg";

        for (int ikq = 1; ikq <= x.nkq; ++ikq) {
            io.write(prt, "(1x,i4,7f10.4)")
                << ikq << x.q_f(ikq) << x.q_df(ikq) << x.q_sig(ikq) << x.q_dsig(ikq) << x.q_k(ikq)
                << x.q_dk(ikq) << x.q_cg(ikq);
        }
    }

    // The directions run from 1 to NAQ. On a sector, the middle one has
    // index IAREF.
    if (x.iq_grid == 1 || x.iq_grid == 2) {
        x.iaref = (x.naq / 2) + 1;
    } else if (x.iq_grid == 3) {
        x.iaref = 1;
    }

    if (x.iq_prt >= 2) {
        io.write(prt, "(a,i4)") << "Q_INIT: Index of first direction for reference:" << x.iaref;
    }

    // The range of the loops over directions.
    if (x.iq_grid == 1) {
        // A symmetric sector.
        x.iaq1 = x.iaref;
        x.iaq2 = x.naq;
    } else if (x.iq_grid == 2 || x.iq_grid == 3) {
        // A non-symmetric sector, or the full circle.
        x.iaq1 = 1;
        x.iaq2 = x.naq;
    }

    if (x.iq_prt >= 2) {
        io.write(prt, "(a,2i4)") << "Q_INIT: Range of indices for loop over directions:" << x.iaq1
                                 << x.iaq2;
    }

    // The directions, in degrees.
    x.q_sector = 0.5F * (std::abs(x.q_dird1) + std::abs(x.q_dird2));

    if (x.iq_grid == 1 || x.iq_grid == 2) {
        // A symmetric sector.
        x.q_deltad = (2.F * x.q_sector) / (static_cast<float>(x.naq) - 1.F);
        x.q_ang1 = -x.q_sector;
        x.q_ang2 = x.q_sector;
        if (x.iq_prt > 0) {
            io.write(prt, "(a)") << "Q_INIT: take care of q_dird1 and check if sector is OK";
        }
    } else if (x.iq_grid == 3) {
        // The full circle. Q_ANG2 takes the step in radians before this
        // call sets it.
        x.q_deltad = 360.F / static_cast<float>(x.naq);
        x.q_ang1 = 0.F;
        x.q_ang2 = 360.F - x.q_delta;
    }

    x.q_delta = x.q_deltad * c.dera;
    x.ncirc = static_cast<int>(((2.00001F * 2.F) * c.pih) / x.q_delta);

    if (x.iq_prt >= 2) {
        io.write(prt, "(a,3f10.3)")
            << "Q_INIT: d(1),d(n),dsector:" << x.q_dird1 << x.q_dird2 << x.q_sector;
        io.write(prt, "(a,f6.2,a)") << "Q_INIT: Angular step     :" << x.q_deltad << " degrees";
        io.write(prt, "(a,2f8.2,i4,a)")
            << "Q_INIT: ang1 ang2 nang   :" << x.q_ang1 << x.q_ang2 << x.naq << " degrees";
        io.write(prt, "(a,i4)") << "Q_INIT: #Angles on circle:" << x.ncirc;
        io.write(prt, "*");
    }

    // The directions in degrees and radians.
    for (int iaq = 1; iaq <= x.naq; ++iaq) {
        x.q_ad(iaq) = x.q_ang1 + (x.q_deltad * (static_cast<float>(iaq) - 1.F));
        x.q_a(iaq) = x.q_ad(iaq) * c.dera;
        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i4,f10.4,f10.2)")
                << "Q_INIT: iaq q_a q_ad:" << iaq << x.q_a(iaq) << x.q_ad(iaq);
            if (iaq == x.naq) {
                io.write(prt, "*");
            }
        }
    }

    // The range of the directions of the interaction grid.
    if (x.iq_grid == 1 || x.iq_grid == 2) {
        x.iag1 = x.iaref;
        x.iag2 = x.naq;
    } else if (x.iq_grid == 3) {
        // The full circle.
        x.iag1 = 1;
        x.iag2 = (x.naq / 2) + 1;
    }

    x.iamax = (x.iag2 - x.iag1) + 1;

    if (x.iq_test >= 1) {
        io.write(x.luq_tst, "(a,3i4)")
            << "Q_INIT: iq_grid iaref iamax:" << x.iq_grid << x.iaref << x.iamax;
        io.write(x.luq_tst, "(a,4i4)")
            << "Q_INIT: iaq1 iaq2 iag1 iag2:" << x.iaq1 << x.iaq2 << x.iag1 << x.iag2;
    }

    if (x.iq_trf > 0) {
        io.write(x.luq_trf, "(a)") << "#GRIDINFO#";
        io.write(x.luq_trf, "(2i4)") << x.nkq << x.naq;
        {
            auto write = io.write(x.luq_trf, "(10f8.4)");
            for (int ikq = 1; ikq <= x.nkq; ++ikq) {
                write << x.q_k(ikq);
            }
        }
        auto write = io.write(x.luq_trf, "(10f8.2)");
        for (int iaq = 1; iaq <= x.naq; ++iaq) {
            write << x.q_a(iaq) * c.rade;
        }
    }

    q_stack(m, io, "-q_init");
}

fortran::Character<23> xnl_bqf_header(const model::MXnldata& x) {
    fortran::Character<23> header{};
    header = "00000000000000000000000";
    fortran::write_internal(header.span(), "(3i3.3,7i2.2)")
        << x.naq << x.nkq << x.nlocus0 << x.iq_grid << x.iq_geom << x.iq_disp << x.iq_cple
        << x.iq_locus << x.iq_interp << x.iq_gauleg;
    return header;
}

XnlBqfName xnl_bqf_name(int iq_disp, float q_depth, float q_dstep, float q_maxdepth) {
    XnlBqfName bqf;
    if (iq_disp == 1) {
        bqf.name = "quad99999.bqf";
        bqf.s_depth = q_maxdepth;
    } else {
        // The code of the depth.
        // NOLINTNEXTLINE(bugprone-incorrect-roundings): SWAN's INT(Q_DEPTH/Q_DSTEP+0.5)
        int idep = static_cast<int>((q_depth / q_dstep) + 0.5F);
        idep = std::max(1, idep);
        int jdep = idep * static_cast<int>(10.F * q_dstep);
        jdep = std::max(1, jdep);
        jdep = std::min(99999, jdep);

        bqf.s_depth = static_cast<float>(idep) * q_dstep;
        bqf.idep = idep;
        bqf.jdep = jdep;

        bqf.name = "quad00000.bqf";
        fortran::write_internal(bqf.name.span(5, 9), "(i5.5)")
            << std::min(static_cast<int>(q_maxdepth * 10.F), jdep);
    }
    return bqf;
}

void q_ctrgrid(model::Modules& m, fortran::Io& io, int itask, int& igrid) {
    auto& x = m.m_xnldata;
    auto& f = m.m_fileio;
    const int prt = x.luq_prt;
    // The directions and radian frequencies of the grid in the BQF file.
    fortran::Array<float, 1> z_ad;
    fortran::Array<float, 1> z_sig;
    int iuerr = 0;

    q_stack(m, io, "+q_ctrgrid");

    if (x.iq_prt >= 1) {
        io.write(prt, "(a,i4,f16.3)")
            << "Q_CTRGRID: input arguments: itask depth:" << itask << x.q_depth;
    }

    // The depth, which Q_MAKEGRID changes.
    const float q_depth_saved = x.q_depth;

    // The header of the BQF file.
    x.q_header = xnl_bqf_header(x);

    if (x.iq_prt >= 2) {
        io.write(prt, "(2a)") << "Q_CTRGRID: header info:" << x.q_header.trimmed();
        io.write(prt, "(a,3i5)") << "Q_CTRGRID: naq nkq nlocus0:" << x.naq << x.nkq << x.nlocus0;
        io.write(prt, "(a,3i3)") << "Q_CTRGRID: iq_grid,iq_geom,iq_disp:" << x.iq_grid << x.iq_geom
                                 << x.iq_disp;
        io.write(prt, "(a,3i3)") << "Q_CTRGRID: iq_cple,iq_locus,iq_interp:" << x.iq_cple
                                 << x.iq_locus << x.iq_interp;
        io.write(prt, "(a,3i3)") << "Q_CTRGRID: iq_gauleg:" << x.iq_gauleg;
    }

    // The statements after label 9999.
    const auto finish = [&] {
        if (x.iq_prt >= 1) {
            io.write(prt, "(a,i4,f10.2)")
                << "Q_CTRGRID: on exit igrid & q_depth:" << igrid << x.q_depth;
        }

        if (x.iq_screen > 2) {
            io.write(x.iscreen, "(2a,2x,f12.2)")
                << "Q_CTRGRID: On exit LASTQUADFILE & q_depth: " << x.lastquadfile << x.q_depth;
        }
        if (x.iq_prt >= 2) {
            io.write(prt, "(2a,2x,f12.2)")
                << "Q_CTRGRID: On exit LASTQUADFILE & q_depth: " << x.lastquadfile << x.q_depth;
        }

        q_stack(m, io, "-q_ctrgrid");
    };

    // The name of the grid file.
    float s_depth = 0.F;
    if (x.iq_disp == 1 || x.iq_disp == 2) {
        const XnlBqfName bqf = xnl_bqf_name(x.iq_disp, x.q_depth, x.q_dstep, x.q_maxdepth);
        s_depth = bqf.s_depth;

        if (x.iq_disp == 2 && x.iq_prt >= 2) {
            io.write(prt, "(a,3f10.2,2i6)")
                << "Q_CTRGRID: q_depth q_dstep s_depth idep jdep:" << x.q_depth << x.q_dstep
                << s_depth << bqf.idep << bqf.jdep;
        }

        x.bqname = bqf.name;
    } else {
        q_error(m, io, "e", "DISPER", "Incorrect value for IQ_DISP");
        io.write(x.luq_err, "(a,i4)") << "IQ_DISP=" << x.iq_disp;
        finish();
        return;
    }

    // The grid of the last BQF file read or made is still in memory.
    if (x.iq_prt >= 2) {
        io.write(prt, "(4a)") << "Q_CTRGRID: Last and actual BQF file: " << x.lastquadfile.trimmed()
                              << " & " << x.bqname.trimmed();
    }

    if (x.lastquadfile == x.bqname) {
        if (x.iq_screen > 0) {
            io.write(x.iscreen, "(2a)")
                << "Q_CTRGRID: Rereading of bqfile skipped: " << x.lastquadfile;
        }
        if (x.iq_prt >= 1) {
            io.write(prt, "(2a)") << "Q_CTRGRID: Rereading of bqfile skipped: " << x.lastquadfile;
        }
        igrid = 0;
        finish();
        return;
    }
    if (x.iq_prt >= 2) {
        io.write(prt, "(2a)") << "Q_CTRGRID: Header line of grid file:" << x.q_header.trimmed();
        io.write(prt, "(2a)") << "Q_CTRGRID: Name of BINARY grid file:" << x.bqname.trimmed();
    }

    // Whether the BQF file exists.
    f.tempfile = x.bqname;
    z_fileio(m, io, f.tempfile.span(), "OU", x.iufind, x.luq_bqf, iuerr);

    if (x.iq_prt >= 2) {
        io.write(prt, "(2a,2x,2i4)")
            << "Q_CTRGRID: BQNAME:" << x.bqname.trimmed() << x.luq_bqf << iuerr;
    }

    if (itask == 2 && x.iq_make == 2) {
        x.luq_bqf = -1;
    }

    // If the file exists, check its header: a new grid is made when it is
    // wrong.
    if (x.luq_bqf > 0 && iuerr == 0) {
        if (x.iq_prt >= 2) {
            io.write(prt, "(2a)") << "Q_CTRGRID: Binary grid file detected: " << x.bqname.trimmed();
            io.write(prt, "(a,i4)") << "Q_CTRGRID: Connected to unit:" << x.luq_bqf;
        }

        // The grid file is good, unless proven otherwise.
        x.lq_grid = false;
        igrid = 0;
        int ierr = 0;
        {
            auto read = io.read_unformatted(x.luq_bqf, fortran::kIostat);
            read >> x.r_header;
            ierr = read.finish();
        }
        if (ierr != 0) {
            q_error(m, io, "w", "READBQF", "Read error for header in BQF file");
            io.write(x.luq_err, "(a)") << "BQF file deleted";
            f.tempfile = x.bqname;
            z_fileio(m, io, f.tempfile.span(), "DU", x.iufind, x.luq_bqf, iuerr);
            igrid = 3;
            x.lq_grid = true;
        } else {
            fortran::read_internal(x.r_header.view(), "(6x,i3)") >> x.nlocus;

            if (x.iq_prt >= 2) {
                io.write(prt, "(a,2i4)") << "Q_CTRGRID: luq_bqf ierr:" << x.luq_bqf << ierr;
                io.write(prt, "(2a)") << "Q_CTRGRID: r_header: " << x.r_header.trimmed();
            }

            if (x.iq_prt >= 1) {
                io.write(prt, "(4a)") << "Q_CTRGRID: bqname  : " << x.bqname.trimmed();
                io.write(prt, "(4a)") << "Q_CTRGRID: q_header: " << x.q_header.trimmed();
                io.write(prt, "(4a)") << "Q_CTRGRID: r_header: " << x.r_header.trimmed();
            }
        }

        // The header of the grid file.
        if (!fortran::equal(x.r_header.trimmed(), x.q_header.trimmed()) && !x.lq_grid) {
            x.lq_grid = true;
            igrid = 2;
            if (x.iq_prt >= 2) {
                io.write(prt, "(a,1x,a)")
                    << "Q_CTRGRID: Header in binary quad file         :" << x.r_header.trimmed();
                io.write(prt, "(a,1x,a)")
                    << "Q_CTRGRID: Expected header of binary quad file:" << x.q_header.trimmed();
                io.write(prt, "(a)") << "Q_CTRGRID: The file headers disagree";
                io.write(prt, "(a)") << "Q_CTRGRID: A new grid will be generated";
            }
        }

        // The other parts of the grid file.
        int naz = 0;
        int nkz = 0;
        float z_depth = 0.F;
        if (!x.lq_grid) {
            {
                auto read = io.read_unformatted(x.luq_bqf);
                read >> naz >> nkz;
            }
            z_sig.allocate({nkz});
            z_ad.allocate({naz});
            (void)read_record(io, x.luq_bqf, z_sig);
            (void)read_record(io, x.luq_bqf, z_ad);
            {
                int iz_geom = 0;
                int iz_disp = 0;
                int iz_cple = 0;
                auto read = io.read_unformatted(x.luq_bqf);
                read >> iz_geom >> iz_disp >> iz_cple;
            }
            {
                auto read = io.read_unformatted(x.luq_bqf);
                read >> z_depth;
            }

            if (x.iq_prt >= 2) {
                io.write(prt, "(a)") << "Q_CTRGRID: Contents of BQF file";
                io.write(prt, "(2a)") << "Q_CTRGRID: Header:" << x.r_header.trimmed();
                io.write(prt, "(a,i4)") << "Q_CTRGRID: NK:" << nkz;
                io.write(prt, "(a,i4)") << "Q_CTRGRID: NA:" << naz;
            }
        }

        // The spectral grid and the depth.
        if (!x.lq_grid) {
            for (int iaz = 1; iaz <= naz; ++iaz) {
                if (std::abs(x.q_ad(iaz) - z_ad(iaz)) > 0.01F) {
                    io.write(prt, "(a)") << "Q_CTRGRID: Directions do not agree";
                    for (int jaz = 1; jaz <= naz; ++jaz) {
                        io.write(prt, "(1x,a,i4,2f10.3)")
                            << "iaz q_ad z_ad:" << jaz << x.q_ad(jaz) << z_ad(jaz);
                    }
                    x.lq_grid = true;
                    igrid = 2;
                    break;
                }
            }
        }

        if (!x.lq_grid) {
            for (int ikz = 1; ikz <= nkz; ++ikz) {
                if (std::abs(x.q_sig(ikz) - z_sig(ikz)) > 0.01F) {
                    io.write(prt, "(a)") << "Q_CTRGRID: Wave numbers do not agree";
                    for (int jkz = 1; jkz <= nkz; ++jkz) {
                        io.write(prt, "(1x,a,i4,2f10.3)")
                            << "ikz q_k z_sig:" << jkz << x.q_sig(jkz) << z_sig(jkz);
                    }
                    x.lq_grid = true;
                    igrid = 2;
                    break;
                }
            }
        }

        if (std::abs(z_depth - s_depth) > 0.09F && x.iq_disp > 1 && !x.lq_grid) {
            io.write(prt, "(a)") << "Q_CTRGRID: Water depths do not agree";
            io.write(prt, "(a,2f16.2)") << "Q_CTRGRID: q_depth z_depth:" << x.q_depth << z_depth;
            x.lq_grid = true;
            igrid = 2;
        }

        if (x.lq_grid) {
            (void)io.close(x.luq_bqf);
            if (x.iq_log >= 1) {
                io.write(x.luq_log, "(a)")
                    << "Q_CTRGRID: Existing BQF-file invalid, it will be closed";
            }
        }
    } else {
        x.lq_grid = true;
        igrid = 1;
    }

    if (itask == 1) {
        if (x.luq_bqf > 0) {
            z_fclose(io, x.luq_bqf);
        }
        finish();
        return;
    }

    // A new grid when LQ_GRID or IQ_MAKE is 2 or 3; otherwise the grid is
    // read from the file.
    if (x.lq_grid || x.iq_make == 2 || x.iq_make == 3) {
        if (x.luq_bqf > 0) {
            z_fclose(io, x.luq_bqf);
        }
        f.tempfile = x.bqname;
        z_fileio(m, io, f.tempfile.span(), "UU", x.iufind, x.luq_bqf, iuerr);

        if (x.iq_log >= 1) {
            io.write(x.luq_log, "*");
            io.write(x.luq_log, "(a)") << "Q_CTRGRID: New grid will be generated";
            io.write(x.luq_log, "(a,a)") << "Q_CTRGRID: Name of BQF file:" << x.bqname.trimmed();
            io.write(x.luq_log, "(a,i4)")
                << "Q_CTRGRID: " + std::string(x.bqname.trimmed()) + " connected to :" << x.luq_bqf;
        }

        if (x.iq_screen >= 1) {
            io.write(x.iscreen, "(2a)")
                << "Q_CTRGRID: Generating wave number grid for quadruplet interactions: "
                << x.bqname.trimmed();
        }

        x.q_depth = s_depth;
        q_makegrid(m, io);
        x.q_depth = q_depth_saved;

        if (x.iq_err != 0) {
            x.lastquadfile = "quad_err_.bqf";
            finish();
            return;
        }

        igrid = 0;

        (void)io.close(x.luq_bqf);

        if (x.iq_log >= 1) {
            io.write(x.luq_log, "(a,i4)")
                << "Q_CTRGRID: " + std::string(x.bqname.trimmed()) + " disconnected from:"
                << x.luq_bqf;
        }

        if (x.iq_screen >= 1) {
            io.write(x.iscreen, "(a)") << "Q_CTRGRID: Grid generation completed succesfully";
        }
    } else {
        // The header and spectral grid are good: read the grid.
        if (x.iq_screen >= 1) {
            io.write(x.iscreen, "(2a)")
                << "Q_CTRGRID: Reading existing grid: " << x.bqname.trimmed();
        }
        if (x.iq_prt >= 1) {
            io.write(prt, "(2a)") << "Q_CTRGRID: Existing grid will be read:" << x.bqname.trimmed();
        }
        if (x.iq_log >= 1) {
            io.write(x.luq_log, "(2a)")
                << "Q_CTRGRID: Existing grid will be read:" << x.bqname.trimmed();
        }

        (void)read_record(io, x.luq_bqf, x.quad_nloc);
        (void)read_record(io, x.luq_bqf, x.quad_ik2);
        (void)read_record(io, x.luq_bqf, x.quad_ia2);
        (void)read_record(io, x.luq_bqf, x.quad_ik4);
        (void)read_record(io, x.luq_bqf, x.quad_ia4);
        (void)read_record(io, x.luq_bqf, x.quad_w1k2);
        (void)read_record(io, x.luq_bqf, x.quad_w2k2);
        (void)read_record(io, x.luq_bqf, x.quad_w3k2);
        (void)read_record(io, x.luq_bqf, x.quad_w4k2);
        (void)read_record(io, x.luq_bqf, x.quad_w1k4);
        (void)read_record(io, x.luq_bqf, x.quad_w2k4);
        (void)read_record(io, x.luq_bqf, x.quad_w3k4);
        (void)read_record(io, x.luq_bqf, x.quad_w4k4);
        (void)read_record(io, x.luq_bqf, x.quad_zz);
        (void)read_record(io, x.luq_bqf, x.quad_t2);
        (void)read_record(io, x.luq_bqf, x.quad_t4);

        const int ierr = read_record(io, x.luq_bqf, x.quad_jac, fortran::kIostat);
        if (ierr != 0) {
            q_error(m, io, "e", "READBQF", "Read error for test data in BQF file");
            io.write(x.luq_err, "(a)") << "BQF file probably generated with test option off";
            igrid = 3;
            finish();
            return;
        }
        (void)read_record(io, x.luq_bqf, x.quad_cple);
        (void)read_record(io, x.luq_bqf, x.quad_sym);
        (void)read_record(io, x.luq_bqf, x.quad_ws);

        x.lastquadfile = x.bqname;

        (void)io.close(x.luq_bqf);

        if (x.iq_log >= 1) {
            io.write(x.luq_log, "(a,i4)")
                << "Q_CTRGRID: " + std::string(x.bqname.trimmed()) + " disconnected from:"
                << x.luq_bqf;
        }
    }

    finish();
}

void q_searchgrid(model::Modules& m, fortran::Io& io, float depth, int& igrid) {
    auto& x = m.m_xnldata;
    const int prt = x.luq_prt;

    q_stack(m, io, "+q_searchgrid");

    const float eps = 0.0001F;

    // The depth for which the nearest grid is searched.
    const float s_depth = depth;

    // The statements after label 9999: restore the depth.
    const auto finish = [&] {
        x.q_depth = s_depth;
        io.write(6, "*") << "q_searchgrid q_depth on exit:" << x.q_depth;

        q_stack(m, io, "-q_searchgrid");
    };

    // Is there a grid for this depth?
    if (x.iq_prt >= 1) {
        io.write(prt, "(a,f10.2)") << "Q_SEARCHGRID: Input target depth:" << depth;
    }

    x.q_depth = depth + eps;

    q_ctrgrid(m, io, 1, igrid);

    if (x.iq_prt >= 1) {
        io.write(prt, "(a,i4,f12.2)")
            << "Q_SEARCHGRID: First call of Q_CTRGGRID exit code & q_depth:" << igrid << x.q_depth;
    }

    if (igrid == 0) {
        if (x.iq_prt >= 1) {
            io.write(prt, "(a,f10.2)") << "Q_SEARCHGRID: target depth:" << x.q_depth;
            io.write(x.iscreen, "(a)") << "Q_SEARCHGRID: grid accepted, read whole database";
        }
        if (x.iq_screen >= 1) {
            io.write(x.iscreen, "(a)") << "Q_SEARCHGRID: grid accepted, read whole database";
        }

        q_ctrgrid(m, io, 2, igrid);
        finish();
        return;
    }

    const int idepth = static_cast<int>((s_depth * 10.F) + eps);
    const int id_lower = static_cast<int>((x.q_mindepth * 10.F) + eps);
    int id_upper = static_cast<int>((x.q_maxdepth * 10.F) + eps);

    id_upper = std::min(x.id_facmax * idepth, id_upper);

    // Not found yet.
    float d_lower = -1.F;
    float d_upper = -1.F;

    if (x.iq_prt >= 2) {
        io.write(prt, "(a,3i6)") << "Q_SEARCHGRID: idepth,id_lower/upper:" << idepth << id_lower
                                 << id_upper;
    }

    // Search downwards for a valid grid.
    for (int id = idepth - 1; id >= id_lower; --id) {
        x.q_depth = (static_cast<float>(id) / 10.F) + eps;
        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i6,f8.1)")
                << "Q_SEARCHGRID: downwards  id q_depth:" << id << x.q_depth;
        }

        q_ctrgrid(m, io, 1, igrid);

        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i4)") << "Q_SEARCHGRID: igrid:" << igrid;
        }

        if (igrid == 0) {
            if (x.iq_prt >= 2) {
                io.write(prt, "(a,f8.2)")
                    << "Q_SEARCHGRID: valid grid found for depth:" << x.q_depth;
            }
            d_lower = x.q_depth;
            break;
        }
    }

    // Search upwards for a valid grid.
    for (int id = idepth + 1; id <= id_upper; ++id) {
        x.q_depth = (static_cast<float>(id) / 10.F) + eps;

        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i6,f8.1)") << "Q_SEARCHGRID: upwards  id q_depth:" << id << x.q_depth;
        }

        q_ctrgrid(m, io, 1, igrid);

        if (x.iq_prt >= 2) {
            io.write(prt, "(a,i4)") << "Q_SEARCHGRID: igrid:" << igrid;
        }

        if (igrid == 0) {
            if (x.iq_prt >= 2) {
                io.write(prt, "(a,f8.2)")
                    << "Q_SEARCHGRID: valid grid found for depth:" << x.q_depth;
            }
            d_upper = x.q_depth;
            break;
        }
    }
    if (x.iq_prt >= 1) {
        io.write(prt, "*");
    }

    // The nearest grid.
    const float r_lower = d_lower > 0.F ? s_depth / d_lower : -1.F;
    const float r_upper = d_upper > 0.F ? d_upper / s_depth : -1.F;

    if (x.iq_prt >= 1) {
        io.write(prt, "(a,3f8.2)")
            << "Q_SEARCHGRID: d_lower d_target d_upper      :" << d_lower << s_depth << d_upper;
        io.write(prt, "(a,2f8.2)")
            << "Q_SEARCHGRID: r_lower r_upper               :" << r_lower << r_upper;
    }

    if (r_lower > 0.F && r_upper > 0.F) {
        if (r_lower < r_upper) {
            x.q_depth = d_lower;
        } else {
            x.q_depth = d_upper;
        }
    } else if (r_lower > 0.F && r_upper < 0.F) {
        x.q_depth = d_lower;
    } else if (r_lower < 0.F && r_upper > 0.F) {
        x.q_depth = d_upper;
    } else {
        q_error(m, io, "e", "SEARCHGRID", "No valid nearest grid could be found");
        finish();
        return;
    }

    if (x.iq_prt >= 1) {
        io.write(prt, "(a,2f10.2)")
            << "Q_SEARCHGRID: target and nearest water depth  :" << s_depth << x.q_depth;
    }
    if (x.iq_screen > 0) {
        io.write(x.iscreen, "(a,f10.2)") << "Q_SEARCHGRID: nearest valid BQF depth:" << x.q_depth;
    }

    // The depth scale factors.
    float dfac1 = 0.F;
    float dfac2 = 0.F;
    q_dscale(m, io, x.a.data(), x.q_sig.data(), x.q_a.data(), x.nkq, x.naq, s_depth, x.q_grav,
             dfac1);
    q_dscale(m, io, x.a.data(), x.q_sig.data(), x.q_a.data(), x.nkq, x.naq, x.q_depth, x.q_grav,
             dfac2);

    x.q_scale = dfac1 / dfac2;

    if (x.iq_prt >= 1) {
        io.write(prt, "(a,2f8.4)")
            << "Q_SEARCHGRID: target and nearest scale factors:" << dfac1 << dfac2;
        io.write(prt, "(a,f8.4)") << "Q_SEARCHGRID: compound scale factor           :" << x.q_scale;
    }

    // The BQF file of the nearest depth.
    q_ctrgrid(m, io, 2, igrid);
    if (x.iq_prt >= 2) {
        io.write(prt, "(a,f12.2)") << "Q_SEARCHGRID: Q_CTRGRID called with depth:" << x.q_depth;
        io.write(prt, "(a,i4)") << "Q_SEARCHGRID: igrid of nearest grid operation:" << igrid;
    }

    finish();
}

void q_makegrid(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;

    q_stack(m, io, "+q_makegrid");

    bool lwrite = false;
    int nztot1 = 0;
    int nztot2 = 0;

    // No locus yet.
    x.quad_nloc.fill(-1);
    // SWAN also allocates the arrays XLOC and YLOC, which it never uses.

    // The k1 wave numbers of the grid: all of them, unless geometric
    // scaling applies.
    const int nkq1 = (x.iq_geom == 0 || x.iq_disp != 1) ? x.nkq : 1;

    // The loops over k1, k3 and the directions of k3, which an error ends.
    const auto loops = [&]() -> bool {
        for (int ikq1 = 1; ikq1 <= nkq1; ++ikq1) {
            if (x.iq_screen == 2) {
                io.write(x.iscreen, "*") << "k1-ring:" << ikq1;
            }

            const float kk1 = x.q_k(ikq1);
            x.krefx = kk1 * math::cos(x.q_ad(x.iaref) * c.dera);
            x.krefy = kk1 * math::sin(x.q_ad(x.iaref) * c.dera);

            x.k1x = x.krefx;
            x.k1y = x.krefy;

            if (x.iq_test >= 1) {
                io.write(x.luq_tst, "(a,i4,2x,2f8.4)")
                    << "Q_MAKEGRID: ik1,krefx,krefy:" << ikq1 << x.krefx << x.krefy;
            }

            for (int ikq3 = ikq1; ikq3 <= x.nkq; ++ikq3) {
                if (x.iq_screen == 2) {
                    io.write(x.iscreen, "*") << "k1-k3 indices:" << ikq1 << ikq3;
                }

                const float kk3 = x.q_k(ikq3);

                if (x.iq_test >= 1) {
                    io.write(x.luq_tst, "(a,3f12.6)")
                        << "Q_MAKEGRID: kk1 kk3 kk3/kk1:" << kk1 << kk3 << kk3 / kk1;
                }

                for (int iaq3 = x.iag1; iaq3 <= x.iag2; ++iaq3) {
                    if (iaq3 == x.iag1 && ikq3 == ikq1) {
                        continue;
                    }

                    const float aa3 = x.q_ad(iaq3);
                    x.k3x = kk3 * math::cos(aa3 * c.dera);
                    x.k3y = kk3 * math::sin(aa3 * c.dera);

                    // The locus of this pair k1, k3.
                    if (x.iq_test > 1) {
                        io.write(x.luq_tst, "(a,2f10.4,2i4)")
                            << "Q_MAKEGRID: k3 a3 ikq3 iaq3: " << kk3 << aa3 << ikq3 << iaq3;
                        io.write(x.luq_tst, "(a,4f11.5)")
                            << "Q_MAKEGRID: k1x/y k3x/y    :" << x.k1x << x.k1y << x.k3x << x.k3y;
                    }
                    x.ia_k1 = x.iaq1;
                    x.ik_k1 = ikq1;
                    x.ia_k3 = iaq3;
                    x.ik_k3 = ikq3;
                    float ka = 0.F;
                    float kb = 0.F;
                    float km = 0.F;
                    float kw = 0.F;
                    q_cmplocus(m, io, ka, kb, km, kw, x.crf1);

                    if (x.iq_err != 0) {
                        return false;
                    }

                    // Redistribute the points along the locus.
                    q_modify(m, io);
                    if (x.iq_err > 0) {
                        return false;
                    }

                    // The interpolation weights of the points.
                    q_weight(m, io);
                    if (x.iq_err > 0) {
                        return false;
                    }

                    // Where the pair is stored.
                    const int kmem =
                        ((ikq3 - ikq1) + 1) - ((((ikq1 - (2 * x.nkq)) - 2) * (ikq1 - 1)) / 2);
                    const int jaq3 = (iaq3 - x.iaref) + 1;
                    const int amem = jaq3;

                    // The real indices as integer indices and weights:
                    // w1 = (1-wk)(1-wa), w2 = wk(1-wa), w3 = (1-wk)wa and
                    // w4 = wk wa.
                    int nzloc = 0;

                    for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
                        int ik2 = fortran::floor(x.wk_k2(iloc));
                        int ia2 = fortran::floor(x.wa_k2(iloc));
                        float wk = x.wk_k2(iloc) - static_cast<float>(ik2);
                        float wa = x.wa_k2(iloc) - static_cast<float>(ia2);
                        float w1k2 = (1.F - wk) * (1.F - wa);
                        float w2k2 = wk * (1.F - wa);
                        float w3k2 = (1.F - wk) * wa;
                        float w4k2 = wk * wa;

                        int ik4 = fortran::floor(x.wk_k4(iloc));
                        int ia4 = fortran::floor(x.wa_k4(iloc));
                        wk = x.wk_k4(iloc) - static_cast<float>(ik4);
                        wa = x.wa_k4(iloc) - static_cast<float>(ia4);
                        float w1k4 = (1.F - wk) * (1.F - wa);
                        float w2k4 = wk * (1.F - wa);
                        float w3k4 = (1.F - wk) * wa;
                        float w4k4 = wk * wa;

                        if (x.iq_interp == 2) {
                            q_nearest(m, io, ik2, ia2, w1k2, w2k2, w3k2, w4k2);
                            q_nearest(m, io, ik4, ia4, w1k4, w2k4, w3k4, w4k4);
                        }

                        // Points below the lowest wave number keep their
                        // direction when no geometric scaling applies.
                        if (x.iq_geom == 0) {
                            if (ik2 == 0) {
                                ik2 = 1;
                                w1k2 = w1k2 + w2k2;
                                w2k2 = 0.F;
                                w3k2 = w3k2 + w4k2;
                                w4k2 = 0.F;
                            }
                            if (ik4 == 0) {
                                ik4 = 1;
                                w1k4 = w1k4 + w2k4;
                                w2k4 = 0.F;
                                w3k4 = w3k4 + w4k4;
                                w4k4 = 0.F;
                            }
                        }

                        // The product of the coupling coefficient, step size
                        // and symmetry factor, divided by the Jacobian. SWAN
                        // also multiplies the tail factors into TFAC, which
                        // nothing reads.
                        x.quad_zz(kmem, amem, iloc) =
                            ((x.cple_mod(iloc) * x.ds_mod(iloc)) * x.sym_mod(iloc)) /
                            x.jac_mod(iloc);

                        // Compact the data by leaving out the points that
                        // contribute nothing.
                        int jloc = 0;
                        if (x.iq_compact == 1 && std::abs(x.quad_zz(kmem, amem, iloc)) > 1.e-15F) {
                            nzloc = nzloc + 1;
                            jloc = nzloc;
                            nztot1 = nztot1 + 1;
                        } else {
                            jloc = iloc;
                        }
                        nztot2 = nztot2 + 1;

                        x.quad_zz(kmem, amem, jloc) = x.quad_zz(kmem, amem, iloc);

                        x.quad_ik2(kmem, amem, jloc) = ik2;
                        x.quad_ia2(kmem, amem, jloc) = ia2;
                        x.quad_ik4(kmem, amem, jloc) = ik4;
                        x.quad_ia4(kmem, amem, jloc) = ia4;

                        x.quad_w1k2(kmem, amem, jloc) = w1k2;
                        x.quad_w2k2(kmem, amem, jloc) = w2k2;
                        x.quad_w3k2(kmem, amem, jloc) = w3k2;
                        x.quad_w4k2(kmem, amem, jloc) = w4k2;

                        x.quad_w1k4(kmem, amem, jloc) = w1k4;
                        x.quad_w2k4(kmem, amem, jloc) = w2k4;
                        x.quad_w3k4(kmem, amem, jloc) = w3k4;
                        x.quad_w4k4(kmem, amem, jloc) = w4k4;

                        x.quad_t2(kmem, amem, jloc) = x.wt_k2(iloc);
                        x.quad_t4(kmem, amem, jloc) = x.wt_k4(iloc);

                        x.quad_cple(kmem, amem, jloc) = x.cple_mod(iloc);
                        x.quad_jac(kmem, amem, jloc) = x.jac_mod(iloc);
                        x.quad_sym(kmem, amem, jloc) = x.sym_mod(iloc);
                        x.quad_ws(kmem, amem, jloc) = x.ds_mod(iloc);
                    }

                    if (x.iq_compact == 1) {
                        // The compacted number of points.
                        x.quad_nloc(kmem, amem) = nzloc;
                    } else {
                        x.quad_nloc(kmem, amem) = x.nlocus;
                    }
                }
            }
        }
        return true;
    };

    if (loops()) {
        // The loci to the binary file.
        {
            auto write = io.write_unformatted(x.luq_bqf);
            write << x.q_header;
        }

        // The spectral grid.
        {
            auto write = io.write_unformatted(x.luq_bqf);
            write << x.naq << x.nkq;
        }
        write_record(io, x.luq_bqf, x.q_sig);
        write_record(io, x.luq_bqf, x.q_ad);
        {
            // SWAN writes IQ_GEOM where it reads IQ_CPLE.
            auto write = io.write_unformatted(x.luq_bqf);
            write << x.iq_geom << x.iq_disp << x.iq_geom;
        }
        {
            auto write = io.write_unformatted(x.luq_bqf);
            write << x.q_depth;
        }

        // The interaction grid.
        write_record(io, x.luq_bqf, x.quad_nloc);
        write_record(io, x.luq_bqf, x.quad_ik2);
        write_record(io, x.luq_bqf, x.quad_ia2);
        write_record(io, x.luq_bqf, x.quad_ik4);
        write_record(io, x.luq_bqf, x.quad_ia4);
        write_record(io, x.luq_bqf, x.quad_w1k2);
        write_record(io, x.luq_bqf, x.quad_w2k2);
        write_record(io, x.luq_bqf, x.quad_w3k2);
        write_record(io, x.luq_bqf, x.quad_w4k2);
        write_record(io, x.luq_bqf, x.quad_w1k4);
        write_record(io, x.luq_bqf, x.quad_w2k4);
        write_record(io, x.luq_bqf, x.quad_w3k4);
        write_record(io, x.luq_bqf, x.quad_w4k4);
        write_record(io, x.luq_bqf, x.quad_zz);
        write_record(io, x.luq_bqf, x.quad_t2);
        write_record(io, x.luq_bqf, x.quad_t4);

        write_record(io, x.luq_bqf, x.quad_jac);
        write_record(io, x.luq_bqf, x.quad_cple);
        write_record(io, x.luq_bqf, x.quad_sym);
        write_record(io, x.luq_bqf, x.quad_ws);

        lwrite = true;
        x.lastquadfile = x.bqname;

        if (x.iq_screen >= 1 && x.iq_test >= 1) {
            io.write(x.iscreen, "(2a)") << "Q_MAKEGRID: LASTQUADFILE: " << x.lastquadfile;
        }
    }

    // The BQF file is deleted when it was not written.
    if (!lwrite) {
        (void)io.close(x.luq_bqf, "delete");
        if (x.iq_log > 0) {
            io.write(x.luq_log, "*");
            io.write(x.luq_log, "(5a)") << "Q_MAKEGRID: Grid files " << x.aqname.trimmed()
                                        << " and " << x.bqname.trimmed() << " deleted";
            io.write(x.luq_log, "(a)")
                << "Q_MAKEGRID: Since an error occurred during the generation";
            io.write(x.luq_log, "(a)") << "Q_MAKEGRID: of the interaction grid";
        }
    }

    // The statistics of compacting.
    if (x.iq_prt >= 1) {
        if (x.iq_compact == 0) {
            nztot1 = nztot2;
        }
        io.write(x.luq_prt, "(a,i10)")
            << "Q_MAKEGRID: Total number of points on loci        :" << nztot2;
        io.write(x.luq_prt, "(a,i10)")
            << "Q_MAKEGRID: Total number of stored points on locus:" << nztot1;
        io.write(x.luq_prt, "(a,i10)")
            << "Q_MAKEGRID: Total number of zero points on locus  :" << nztot2 - nztot1;
        io.write(x.luq_prt, "(a,f8.2)")
            << "Q_MAKEGRID: Reduction factor (%):"
            << (static_cast<float>(nztot2 - nztot1) / static_cast<float>(nztot2)) * 100.F;
    }

    q_stack(m, io, "-q_makegrid");
}

void q_nearest(model::Modules& m, fortran::Io& io, int& ik, int& ia, float& w1, float& w2,
               float& w3, float& w4) {
    const auto& x = m.m_xnldata;

    // The corner of the bin with the largest weight:
    //   (ik,ia+1) 3---4 (ik+1,ia+1)
    //             |   |
    //   (ik,ia)   1---2 (ik+1,ia)
    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,2i4,4f10.5)") << "Q_NEAREST-A:" << ik << ia << w1 << w2 << w3 << w4;
    }

    float w_max = 0.F;
    int ik_max = ik;
    int ia_max = ia;
    int iw_max = 1;

    if (w1 >= w_max) {
        iw_max = 1;
        w_max = w1;
        ik_max = ik;
        ia_max = ia;
    }

    if (w2 >= w_max) {
        iw_max = 2;
        w_max = w2;
        ik_max = ik + 1;
        ia_max = ia;
    }

    if (w3 >= w_max) {
        iw_max = 3;
        w_max = w3;
        ik_max = ik;
        ia_max = ia + 1;
    }

    if (w4 >= w_max) {
        iw_max = 4;
        ik_max = ik + 1;
        ia_max = ia + 1;
    }

    w1 = 0.0F;
    w2 = 0.0F;
    w3 = 0.0F;
    w4 = 0.0F;

    ik = ik_max;
    ia = ia_max;

    // The range of the k-indices, since 18/04/2003.
    ik = std::min(ik, x.nkq);
    ik = std::max(1, ik);

    if (iw_max == 1) {
        w1 = 1.0F;
    }
    if (iw_max == 2) {
        w2 = 1.0F;
    }
    if (iw_max == 3) {
        w3 = 1.0F;
    }
    if (iw_max == 4) {
        w4 = 1.0F;
    }

    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,2i4,4f10.5)") << "Q_NEAREST-B:" << ik << ia << w1 << w2 << w3 << w4;
        io.write(x.luq_tst, "*");
    }
}

}  // namespace barracuda::swan
