// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "command/swread.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "boundary/initva.hpp"
#include "boundary/swboun.hpp"
#include "command/backup.hpp"
#include "command/dttiwr.hpp"
#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inctim.hpp"
#include "command/inintg.hpp"
#include "command/inintv.hpp"
#include "command/initvd.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/nwline.hpp"
#include "command/ocpmix.hpp"
#include "command/retstp.hpp"
#include "command/sprout.hpp"
#include "command/svartp.hpp"
#include "command/wrnkey.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "grid/cginit.hpp"
#include "grid/ssfill.hpp"
#include "grid/swancreateedges.hpp"
#include "grid/swangridtopology.hpp"
#include "grid/swaninitcompgrid.hpp"
#include "grid/swanreadgrid.hpp"
#include "input/sinpgr.hpp"
#include "input/sredep.hpp"
#include "mathlib/math.hpp"
#include "service/degcnv.hpp"
#include "service/readxy.hpp"
#include "service/swcopi.hpp"

namespace barracuda::swan {
namespace {

constexpr int kMxincl = 10;

// SWREAD's SAVE variables, with their DATA values. COBST, FOBSTAC's last
// node, is the vector's last element.
struct Saved {
    fortran::Fixed<int, kMxincl> incnum{};
    int inclev = 1;
    int iostat = 0;
    bool lobst = false;
    fortran::Fixed<bool, 7> logcom{};
    int lwindr = 0;
    int lwindm = 5;
    bool swellset = false;
    bool wcapset = false;
};

// The locals of one call that carry over from one command to the next.
// SWAN reads MXS and MYS (with RQI), IDLA, NREGB, HSS and TSS (with UNC)
// before it sets them, so that a value left out keeps the last command's,
// and is undefined in the first; the port starts them at 0. TMP, TMPFT and
// TMPV are undefined until their first allocation too; the port takes them
// null, for which gfortran stops at the DEALLOCATE of OBSTACLE and
// VEGETATION.
struct Locals {
    int mxs = 0;
    int mys = 0;
    int idla = 0;
    int nregb = 0;
    float hss = 0.F;
    float tss = 0.F;
    bool tmp = false;
    bool tmpft = false;
    bool tmpv = false;
    fortran::Array<float, 1> rlambda;
};

struct Reader {
    model::Modules& m;
    fortran::Io& io;
    std::span<char> comput;
    Saved& saved;
    Locals& locals;
};

// What follows a command: the next command (GOTO 100), or the end of
// SWREAD (RETURN).
enum class Flow : std::uint8_t { kNext, kReturn };

// gfortran's runtime error at a line of swanpre1.f. It writes every unit's
// buffer to its file as it stops.
[[noreturn]] void runtime_error(fortran::Io& io, int line, const std::string& message) {
    io.flush_all();
    (void)std::fprintf(stderr, "At line %d of file swanpre1.f\nFortran runtime error: %s\n", line,
                       message.c_str());
    std::exit(2);  // NOLINT(concurrency-mt-unsafe)
}

// DEALLOCATE of a pointer that the port takes null when SWAN has not
// associated it.
void deallocate(fortran::Io& io, bool& associated, int line, std::string_view name) {
    if (!associated) {
        runtime_error(io, line, "Attempt to DEALLOCATE unallocated '" + std::string(name) + "'");
    }
    associated = false;
}

template <typename T, std::size_t Rank>
void deallocate(fortran::Io& io, fortran::Array<T, Rank>& array, int line, std::string_view name) {
    if (!array.allocated()) {
        runtime_error(io, line, "Attempt to DEALLOCATE unallocated '" + std::string(name) + "'");
    }
    array.deallocate();
}

template <typename T, std::size_t Rank>
void allocate(fortran::Io& io, fortran::Array<T, Rank>& array,
              const std::array<fortran::Bounds, Rank>& bounds, int line, std::string_view name) {
    if (array.allocated()) {
        runtime_error(
            io, line,
            "Attempting to allocate already allocated variable '" + std::string(name) + "'");
    }
    array.allocate(bounds);
}

// COMPUT = text, for the CHARACTER*(*) argument.
void assign(std::span<char> target, std::string_view text) {
    const std::size_t n = std::min(target.size(), text.size());
    std::copy_n(text.begin(), n, target.begin());
    std::fill(target.begin() + static_cast<std::ptrdiff_t>(n), target.end(), ' ');
}

// FOPS = OPSTMP for the first point set, COPS%NEXTOPS => OPSTMP after it.
void append(model::OutpData& o, model::Opsdat&& opstmp) {
    if (!o.lops) {
        o.fops.resize(1);
        o.fops[0] = std::move(opstmp);
        o.lops = true;
    } else {
        o.fops.push_back(std::move(opstmp));
    }
}

// ALTMP = ANGLE / 360.; ANGLE = PI2 * (ALTMP - NINT(ALTMP)): the angle in
// radians, from -PI to PI.
float radians(const model::Modules& m, float degrees) {
    const float altmp = degrees / 360.F;
    return m.swcomm3.pi2 * (altmp - static_cast<float>(fortran::nint(altmp)));
}

// STOP
Flow stop(Reader& r) {
    if (r.m.swcomm3.runmade) {
        assign(r.comput, "STOP");
    } else {
        r.io.write(r.m.ocpcomm4.printf, "*") << " ** No computation requested **";
        assign(r.comput, "NOCO");
    }
    return Flow::kReturn;
}

// PROJECT 'name' 'nr' / 'title1' / 'title2' / 'title3'
Flow project(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c2 = m.ocpcomm2;
    const std::string blank(m.ocpcomm1.blank.view());
    incstr(m, io, "NAME", c2.projid.span(), "UNC", blank);
    incstr(m, io, "NR", c2.projnr.span(), "REQ", blank);
    nwline(m, io);
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    incstr(m, io, "TITLE1", c2.projt1.span(), "UNC", " ");
    nwline(m, io);
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    incstr(m, io, "TITLE2", c2.projt2.span(), "UNC", " ");
    nwline(m, io);
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    incstr(m, io, "TITLE3", c2.projt3.span(), "UNC", " ");
    return Flow::kNext;
}

// INCLUDE 'filename'
Flow include(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& s = r.saved;
    if (s.inclev == 1) {
        s.incnum(s.inclev) = m.ocpcomm4.inputf;
    }
    incstr(m, io, "FILE", m.ocpcomm2.filenm.span(), "REQ", " ");
    s.inclev = s.inclev + 1;
    if (s.inclev > kMxincl) {
        msgerr(m, io, 4, "too many INCLUDE levels");
        return Flow::kReturn;
    }
    s.iostat = 0;
    for_(m, io, s.incnum(s.inclev), m.ocpcomm2.filenm, "OF", s.iostat);
    m.ocpcomm4.inputf = s.incnum(s.inclev);
    return Flow::kNext;
}

// TEST [itest] [itrace] POINTS IJ|XY <points> PAR 'fname' S1D 'fname'
// S2D 'fname'
Flow test(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c4 = m.ocpcomm4;
    auto& g = m.m_genarr;
    inintg(m, io, "ITEST", c4.itest, "STA", 30);
    if (c4.itest >= 30) {
        if (m.swcomm1.errpts == 0 && m.m_parall.iammaster) {
            m.swcomm1.errpts = 16;
            io.open({.unit = m.swcomm1.errpts,
                     .file = "ERRPTS",
                     .status = "UNKNOWN",
                     .form = "FORMATTED"});
        }
    }
    inintg(m, io, "ITRACE", c4.itrace, "UNC", 0);
    c4.ltrace = c4.itrace > 0;
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "POI")) {
        auto& s4 = m.swcomm4;
        s4.nptst = 0;
        constexpr int mptst = 50;
        int ipp = 2;
        if (m.swcomm2.optg == 5) {
            ipp = 1;
        }
        // IARR(IPP*MPTST). RETSTP stores the point after the 50th past its
        // end, and SWCOPI copies it, both out of bounds in SWAN; the port
        // makes room for it.
        fortran::Array<int, 1> iarr({static_cast<fortran::Index>(ipp) * (mptst + 1)});
        retstp(m, io, ipp * mptst, iarr.data(), g.kgrpnt.data(), g.kgrbnd.data(), g.xcgrid.data(),
               g.ycgrid.data(), g.spcsig.data(), g.spcdir.data());
        if (stpnow(m, io)) {
            return Flow::kReturn;
        }
        s4.nptsta = std::max(1, s4.nptst);
        const fortran::Index length = static_cast<fortran::Index>(ipp) * s4.nptsta;
        if (!g.xytst.allocated()) {
            g.xytst.allocate({length});
        }
        // When an earlier TEST allocated XYTST smaller, SWAN copies past its
        // end; the port copies what fits.
        swcopi(m, io, iarr.data(), g.xytst.data(),
               static_cast<int>(std::min(length, g.xytst.size())));
    } else {
        if (!g.xytst.allocated()) {
            g.xytst.allocate({0});
        }
    }
    return Flow::kNext;
}

// OUTPUT OPTIONS 'comment' TABLE [field] BLOCK [ndec] [len] SPEC [ndec]
// [len]
Flow output_options(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& o = m.outp_data;
    const auto& c4 = m.ocpcomm4;
    int nlen = 0;
    ignore(m, io, "OPT");
    incstr(m, io, "COMMENT", o.out_comment.span(), "UNC", " ");
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "TAB")) {
        inintg(m, io, "FIELD", o.fld_table, "STA", 11);
        if (o.fld_table > 16) {
            msgerr(m, io, 2, "[field] is too large");
        }
        if (o.fld_table < 8) {
            msgerr(m, io, 2, "[field] is too small");
        }
        fortran::write_internal(o.flt_table.span(), "('(E', I2, '.', I1, ')')")
            << o.fld_table << o.fld_table - 7;
        if (c4.itest >= 30) {
            io.write(c4.printf, "(' Format floating point table: ', A)") << o.flt_table;
        }
        inkeyw(m, io, "STA", " ");
    }
    if (keywis(m, io, "BLO")) {
        inintg(m, io, "NDEC", o.dec_block, "STA", 4);
        if (o.dec_block > 9) {
            msgerr(m, io, 2, "[ndec] is too large");
        }
        inintg(m, io, "LEN", nlen, "STA", 200);
        if (nlen > 9999) {
            msgerr(m, io, 2, "[len] is too large");
        }
        fortran::write_internal(o.flt_block.span(), "('(', I4, '(1X,E', I2, '.', I1, '))')")
            << nlen << o.dec_block + 7 << o.dec_block;
        if (c4.itest >= 30) {
            io.write(c4.printf, "(' Format floating point block: ', A)") << o.flt_block;
        }
        inkeyw(m, io, "STA", " ");
    }
    if (keywis(m, io, "SPEC")) {
        inintg(m, io, "NDEC", o.dec_spec, "STA", 5);
        if (o.dec_spec > 9) {
            msgerr(m, io, 2, "[ndec] is too large");
        }
        inintg(m, io, "LEN", nlen, "STA", 200);
        if (nlen > 9999) {
            msgerr(m, io, 2, "[len] is too large");
        }
        fortran::write_internal(o.fix_spec.span(), "('(', I4, '(1X,I', I1, '))')")
            << nlen << o.dec_spec;
        if (c4.itest >= 30) {
            io.write(c4.printf, "(' Format spectral output: ', A)") << o.fix_spec;
        }
        m.m_parall.lenspo = nlen * (o.dec_spec + 1);
    }
    if (keywis(m, io, "QUA")) {
        msgerr(m, io, 3, "command OUTP QUANT is obsolete, use QUANTITY");
    }
    return Flow::kNext;
}

// MODE STATIONARY|NONSTATIONARY TWODIMENSIONAL|ONEDIMENSIONAL NOUPDATE
Flow mode(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "NONST") || keywis(m, io, "DYN")) {
        if (c3.nstatm == 0) {
            msgerr(m, io, 2, "Mode Nonst incorrect here");
        }
        c3.nstatm = 1;
        c3.nstatc = 1;
        // The default initial condition is computed, without relaxation.
        m.swcomm2.icond = 1;
        c3.pnums(30) = 0.F;
    } else if (keywis(m, io, "STA")) {
        if (c3.nstatm == 1) {
            msgerr(m, io, 2, "Mode STAT incorrect here");
        }
        c3.nstatm = 0;
        inkeyw(m, io, "STA", " ");
    }
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "ONED")) {
        c3.oned = true;
        if (m.m_parall.parll) {
            msgerr(m, io, 4, "1D mode is not supported in parallel run");
            return Flow::kReturn;
        }
    } else if (keywis(m, io, "TWOD")) {
        c3.oned = false;
    }
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "NOUPDAT")) {
        c3.acupda = false;
    }
    return Flow::kNext;
}

// PROP BSBT | GSE [waveage] FLUXLIM
Flow propagation(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c4 = m.swcomm4;
    inkeyw(m, io, "STA", "    ");
    if (keywis(m, io, "BSBT") || keywis(m, io, "BTBS")) {
        c4.propsn = 1;
        c4.propss = 1;
    } else if (keywis(m, io, "GSE")) {
        if (m.swcomm2.optg != 5 && c4.propsn != 3) {
            msgerr(m, io, 2, "Anti-GSE only allowed for S&L scheme.");
        }
        inintv(m, io, "WAVEAGE", c4.wavage, "STA", 0.F);
    }
    if (keywis(m, io, "FLUXLIM")) {
        c4.propfl = 1;
        m.swcomm3.pnums(6) = 0.F;
    }
    return Flow::kNext;
}

// COORDINATES CARTESIAN | SPHERICAL [rearth] QC|CCM REPEATING
Flow coordinates(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c1 = m.swcomm1;
    auto& c4 = m.swcomm4;
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "CART")) {
        c4.kspher = 0;
    } else if (keywis(m, io, "SPHE")) {
        c4.kspher = 1;
        inreal(m, io, "REARTH", c4.rearth, "UNC", 0.F);
        c4.lendeg = c4.rearth * m.swcomm3.pi / 180.F;
        // The coordinates are output in degrees.
        c1.ovunit(1) = "degr";
        c1.ovllim(1) = -200.F;
        c1.ovulim(1) = 400.F;
        c1.ovlexp(1) = -180.F;
        c1.ovhexp(1) = 360.F;
        c1.ovexcv(1) = -999.F;
        c1.ovunit(2) = "degr";
        c1.ovllim(2) = -100.F;
        c1.ovulim(2) = 100.F;
        c1.ovlexp(2) = -90.F;
        c1.ovhexp(2) = 90.F;
        c1.ovexcv(2) = -999.F;
        inkeyw(m, io, "STA", "CCM");
        if (keywis(m, io, "QC")) {
            c4.proj_method = 0;
        } else if (keywis(m, io, "CCM")) {
            c4.proj_method = 1;
        }
    } else {
        wrnkey(m, io);
    }
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "REP")) {
        c4.kreptx = 1;
    }
    return Flow::kNext;
}

// COMPUTE STATIONARY [time] | NONSTATIONARY [tbegc] [deltc] [tendc]
Flow compute(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& t = m.timecomm;
    const int itmopt = m.ocpcomm4.itmopt;
    assign(r.comput, "COMP");
    c3.runmade = true;
    inkeyw(m, io, "STA", "  ");
    if (c3.nstatm <= 0 || keywis(m, io, "STAT")) {
        if (c3.nstatm == -1) {
            c3.nstatm = 0;
        }
        if (c3.nstatm > 0) {
            inctim(m, io, itmopt, "TIME", t.tinic, "REQ", 0.0);
        }
        if (t.tinic < t.timco) {
            msgerr(m, io, 2, "[time] before current time");
            t.tinic = t.timco;
        }
        t.tfinc = t.tinic;
        t.timco = t.tinic;
        t.dt = static_cast<double>(1.E10F);
        m.swcomm2.rdtim = 0.;
        c3.nstatc = 0;
        c3.mtc = 1;
    } else {
        ignore(m, io, "NONST");
        if (t.timco < static_cast<double>(-0.9E10F)) {
            inctim(m, io, itmopt, "TBEGC", t.tinic, "REQ", 0.0);
        } else {
            inctim(m, io, itmopt, "TBEGC", t.tinic, "STA", t.timco);
        }
        if (t.tinic < t.timco) {
            msgerr(m, io, 2, "start time [tbegc] before current time");
            t.tinic = t.timco;
        }
        initvd(m, io, "DELTC", t.dt, "REQ", 0.0);
        inctim(m, io, itmopt, "TENDC", t.tfinc, "REQ", 0.0);
        c3.nstatc = 1;
        const double diff = t.tfinc - t.tinic;
        if (diff <= 0.) {
            msgerr(m, io, 3, "start time [tbegc] greater or equal end time [tendc]");
        }
        m.swcomm2.rdtim = 1. / t.dt;
        c3.mtc = fortran::nint((t.tfinc - t.tinic) / t.dt);
        if (fortran::mod(t.tfinc - t.tinic, t.dt) > static_cast<double>(0.01F) * t.dt &&
            fortran::mod(t.tfinc - t.tinic, t.dt) < static_cast<double>(0.99F) * t.dt) {
            msgerr(m, io, 1, "DT is not a fraction of the computational period");
        }
        t.timco = t.tinic;
    }
    if (c3.nstatm > 0) {
        m.swcomm1.chtime = dttiwr(m, io, itmopt, t.timco);
    }
    c3.ncompt = c3.ncompt + 1;
    if (c3.ncompt > 300) {
        msgerr(m, io, 2, "No more than 300 COMPUTE commands are allowed");
    }
    // Past 300 commands SWAN writes outside RCOMPT; the port leaves it.
    if (c3.ncompt <= 300) {
        c3.rcompt(c3.ncompt, 1) = static_cast<double>(static_cast<float>(c3.nstatc));
        c3.rcompt(c3.ncompt, 2) = static_cast<double>(static_cast<float>(c3.mtc));
        c3.rcompt(c3.ncompt, 3) = t.tfinc;
        c3.rcompt(c3.ncompt, 4) = t.tinic;
        c3.rcompt(c3.ncompt, 5) = t.dt;
    }
    // The iterations of a stationary computation, or of each time step.
    if (c3.nstatc == 0) {
        c3.itermx = c3.mxitst;
    } else {
        c3.itermx = c3.mxitns;
    }
    m.swangriddata.asort = m.swangriddata.usort;
    return Flow::kReturn;
}

// Reads transmission coefficients until there are no more, as TRANS1D and
// TRANS2D do, into the list that TMPFT ends.
std::vector<float> transmission_coefficients(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    std::vector<float> coefficients;
    for (;;) {
        float trcf = 0.F;
        inreal(m, io, "TRCOEF", trcf, "REP", -1.F);
        if (trcf == -1.F) {
            return coefficients;
        }
        if (trcf < 0.F || trcf > 1.F) {
            msgerr(m, io, 3, "Transmission coefficient is not allowed");
            msgerr(m, io, 3, "to be greater than 1 or smaller than 0!");
        }
        coefficients.push_back(trcf);
        r.locals.tmpft = true;
    }
}

// OBSTACLE TRANSM [trcoef] | TRANS1D <trcoef> | TRANS2D <trcoef> | DAM
// GODA|DANGREMOND ... , FIG ..., REFL [reflc] RSPEC|RDIFF [pown] RFD ...,
// FREEBOARD ... QUAY, LINE <xp yp>
Flow obstacle(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& l = r.locals;
    if (c3.oned) {
        msgerr(m, io, 2, "use of obstacles not allowed in 1D mode");
    }
    m.m_obsta.obstdone = false;
    // ALLOCATE(OBSTMP) with its coefficients 0. SWAN leaves RFTYP2 and
    // RFTYP3 undefined without REFL, and TRCF1D, TRCF2D and IGFRQD
    // unassociated unless it allocates them; the port takes 0 and
    // unallocated.
    model::Obstdat obstmp;
    obstmp.trcoef.fill(0.F);
    obstmp.rfcoef.fill(0.F);
    obstmp.fbcoef.fill(0.F);
    obstmp.igcoef.fill(0.F);

    // Transmission.
    int itras = 0;
    float trcf = 0.F;
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "TRANS1") || keywis(m, io, "TRFREQ")) {
        itras = 11;
        const std::vector<float> coefficients = transmission_coefficients(r);
        const auto iftmax = static_cast<int>(coefficients.size());
        if (iftmax == 0) {
            msgerr(m, io, 2, "No frequency dep. transmission coeffs found");
        } else if (iftmax != c3.msc) {
            msgerr(m, io, 2, "Number of transmission coeffs not equal to");
            msgerr(m, io, 2, "number of frequencies!");
            msgerr(m, io, 2, "When less, then these coeffs are filled up");
            msgerr(m, io, 2, "with 1.");
            msgerr(m, io, 2, "When more, then these coeffs are ignored");
        }
        obstmp.trcf1d.allocate({c3.msc}, 1.F);
        for (int jj = 1; jj <= std::min(c3.msc, iftmax); ++jj) {
            obstmp.trcf1d(jj) = coefficients[static_cast<std::size_t>(jj - 1)];
        }
        deallocate(io, l.tmpft, 1040, "tmpft");
    } else if (keywis(m, io, "TRANS2")) {
        itras = 12;
        const std::vector<float> coefficients = transmission_coefficients(r);
        const auto iftmax = static_cast<int>(coefficients.size());
        if (iftmax == 0) {
            msgerr(m, io, 2, "No spectral dep. transmission coeffs found");
        } else if (iftmax != c3.msc * c3.mdc) {
            msgerr(m, io, 2, "Number of transmission coeffs not equal to");
            msgerr(m, io, 2, "number of frequencies multiplied with");
            msgerr(m, io, 2, "number of directions!");
            msgerr(m, io, 2, "When less, then these coeffs are filled up");
            msgerr(m, io, 2, "with 1.");
            msgerr(m, io, 2, "When more, then these coeffs are ignored");
        }
        obstmp.trcf2d.allocate({c3.mdc, c3.msc}, 1.F);
        // TRCF2D(I,J), J cycling over MSC.
        int i = 1;
        int j = 0;
        for (int jj = 1; jj <= std::min(c3.msc * c3.mdc, iftmax); ++jj) {
            j = j + 1;
            if (j > c3.msc) {
                j = 1;
                i = i + 1;
            }
            obstmp.trcf2d(i, j) = coefficients[static_cast<std::size_t>(jj - 1)];
        }
        deallocate(io, l.tmpft, 1085, "tmpft");
    } else if (keywis(m, io, "TRANS")) {
        itras = 0;
        inreal(m, io, "TRCOEF", trcf, "REQ", 0.F);
        if (trcf < 0.F || trcf > 1.F) {
            msgerr(m, io, 3, "Transmission coefficient is not allowed");
            msgerr(m, io, 3, "to be greater than 1 or smaller than 0!");
        }
        obstmp.trcoef(1) = trcf;
    } else if (keywis(m, io, "DAM")) {
        float hgt = 0.F;
        inkeyw(m, io, "STA", "GODA");
        if (keywis(m, io, "DANG")) {
            itras = 2;
            float slp = 0.F;
            float bk = 0.F;
            inreal(m, io, "HGT", hgt, "REQ", 0.F);
            inreal(m, io, "SLOPE", slp, "REQ", 0.F);
            inreal(m, io, "BK", bk, "REQ", 0.F);
            obstmp.trcoef(1) = hgt;
            obstmp.trcoef(2) = slp;
            obstmp.trcoef(3) = bk;
        } else {
            ignore(m, io, "GODA");
            itras = 1;
            float ogam = 0.F;
            float obet = 0.F;
            inreal(m, io, "HGT", hgt, "REQ", 0.F);
            inreal(m, io, "ALPHA", ogam, "STA", 2.6F);
            inreal(m, io, "BETA", obet, "STA", 0.15F);
            obstmp.trcoef(1) = hgt;
            obstmp.trcoef(2) = ogam;
            obstmp.trcoef(3) = obet;
        }
    } else {
        // No transmission.
        itras = 0;
        trcf = 0.F;
        obstmp.trcoef(1) = trcf;
    }
    obstmp.trtype = itras;

    // Infragravity energy radiated from the obstacle.
    int lfig = 0;
    inkeyw(m, io, "REQ", "  ");
    if (keywis(m, io, "FIG") || keywis(m, io, "IG")) {
        lfig = 1;
        if (!c3.fulcir) {
            msgerr(m, io, 3, "FIG source term will only be included if  ");
            msgerr(m, io, 3, "if the spectral directions cover the      ");
            msgerr(m, io, 3, "full circle                               ");
        }
        float afig = 0.F;
        float dss = 0.F;
        float dd = 0.F;
        float mfr = 0.F;
        float shp = 0.F;
        inreal(m, io, "ALPHA1", afig, "REQ", 0.F);
        inreal(m, io, "HSS", l.hss, "UNC", 0.F);
        inreal(m, io, "TSS", l.tss, "UNC", 0.F);
        inreal(m, io, "DSS", dss, "STA", -999.F);
        inreal(m, io, "DD", dd, "STA", 0.F);
        inreal(m, io, "MINFR", mfr, "STA", 0.015F);
        inreal(m, io, "SHAPE", shp, "STA", 1.5F);
        obstmp.igcoef(1) = afig;
        obstmp.igcoef(2) = l.hss;
        obstmp.igcoef(3) = l.tss;
        obstmp.igcoef(4) = dss;
        obstmp.igcoef(5) = dd;
        obstmp.igcoef(6) = mfr;
        obstmp.igcoef(7) = shp;
    } else {
        lfig = 0;
    }
    obstmp.igtyp = lfig;

    // Reflection.
    int lref = 0;
    float ref0 = 0.F;
    inkeyw(m, io, "REQ", "  ");
    if (keywis(m, io, "REFL")) {
        lref = 1;
        if (!c3.fulcir) {
            msgerr(m, io, 3, "Reflections will only be calculated if     ");
            msgerr(m, io, 3, "the spectral directions cover the full     ");
            msgerr(m, io, 3, "circle.                                    ");
        }
        inreal(m, io, "REFLC", ref0, "STA", 1.F);
        obstmp.rfcoef(1) = ref0;
        int lrefdiff = 0;
        inkeyw(m, io, "REQ", "  ");
        if (keywis(m, io, "RDIFF")) {
            lrefdiff = 1;
            float pown = 0.F;
            inreal(m, io, "POWN", pown, "REQ", 1.F);
            const float dum = fortran::mod(pown, 1.F);
            if (pown < 0.F) {
                msgerr(m, io, 3, "Power POWN is not a positive number! ");
            }
            if (dum != 0.F) {
                msgerr(m, io, 3, "Power POWN is not an integer number! ");
            }
            obstmp.rfcoef(2) = pown;
        } else {
            ignore(m, io, "RSPEC");
            lrefdiff = 0;
        }
        obstmp.rftyp2 = lrefdiff;
        int lrfrd = 0;
        inkeyw(m, io, "REQ", "  ");
        inkeyw(m, io, "STA", "RFD");
        if (keywis(m, io, "RFD")) {
            lrfrd = 1;
            float fd1 = 0.F;
            float fd2 = 0.F;
            float fd3 = 0.F;
            float fd4 = 0.F;
            inreal(m, io, "FD1", fd1, "REQ", 0.565F);
            inreal(m, io, "FD2", fd2, "REQ", 0.75F);
            inreal(m, io, "FD3", fd3, "REQ", -21.F);
            inreal(m, io, "FD4", fd4, "REQ", 0.066F);
            if (fd3 >= 0.F) {
                msgerr(m, io, 3, "Positive frequency dependency! ");
            }
            obstmp.rfcoef(3) = fd1;
            obstmp.rfcoef(4) = fd2;
            obstmp.rfcoef(5) = fd3;
            obstmp.rfcoef(6) = fd4;
        } else {
            lrfrd = 0;
        }
        obstmp.rftyp3 = lrfrd;
        if (ref0 < 0.F || ref0 > 1.F) {
            msgerr(m, io, 3, "Reflection coeff. [reflc] is not allowed ");
            msgerr(m, io, 3, "to be greater than 1 or smaller than 0!  ");
        }
    } else {
        lref = 0;
    }
    obstmp.rftyp1 = lref;

    // Freeboard and quay.
    int lfree = 0;
    int lquay = 0;
    inkeyw(m, io, "REQ", "  ");
    if (keywis(m, io, "FREE")) {
        lfree = 1;
        float hgt = 0.F;
        float gamt = 0.F;
        float gamr = 0.F;
        inreal(m, io, "HGT", hgt, "REQ", 0.F);
        inreal(m, io, "GAMMAT", gamt, "STA", 1.F);
        inreal(m, io, "GAMMAR", gamr, "STA", 1.F);
        if (gamt < 0.F || gamr < 0.F) {
            msgerr(m, io, 3, "shape parameter gamma is not allowed");
            msgerr(m, io, 3, "to be smaller than 0!");
        } else if (gamt < 0.1F) {
            msgerr(m, io, 1, "gammat may not be smaller than 0.1");
            gamt = 0.1F;
        } else if (gamr < 0.1F) {
            msgerr(m, io, 1, "gammar may not be smaller than 0.1");
            gamr = 0.1F;
        }
        obstmp.fbcoef(1) = hgt;
        obstmp.fbcoef(2) = gamt;
        obstmp.fbcoef(3) = gamr;
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "Q")) {
            lquay = 1;
        } else {
            lquay = 0;
        }
    } else {
        lfree = 0;
        lquay = 0;
    }
    obstmp.fbtyp1 = lfree;
    obstmp.fbtyp2 = lquay;
    if (lfree == 0 && itras == 0 && lref == 1) {
        const float dum = trcf * trcf + ref0 * ref0;
        if (dum > 1.F) {
            msgerr(m, io, 3, "Kt^2 + Kr^2 > 1 ");
        }
    }

    // The corner points of the obstacle.
    std::vector<std::pair<float, float>> corners;
    inkeyw(m, io, "REQ", "  ");
    if (keywis(m, io, "LIN")) {
        for (;;) {
            float xp = 0.F;
            float yp = 0.F;
            readxy(m, io, "XP", "YP", xp, yp, "REP", -1.E10F, -1.E10F);
            if (xp < -.9E10F) {
                break;
            }
            corners.emplace_back(xp, yp);
            l.tmp = true;
        }
    }
    const auto numcor = static_cast<int>(corners.size());
    obstmp.ncrpts = numcor;
    obstmp.xcrp.allocate({numcor});
    obstmp.ycrp.allocate({numcor});
    for (int jj = 1; jj <= numcor; ++jj) {
        obstmp.xcrp(jj) = corners[static_cast<std::size_t>(jj - 1)].first;
        obstmp.ycrp(jj) = corners[static_cast<std::size_t>(jj - 1)].second;
    }
    deallocate(io, l.tmp, 1288, "tmp");
    if (numcor <= 1) {
        msgerr(m, io, 1, "No corner points for obstacle were found");
    } else {
        c3.numobs = c3.numobs + 1;
        auto& fobstac = m.m_obsta.fobstac;
        if (!r.saved.lobst) {
            fobstac.resize(1);
            fobstac[0] = std::move(obstmp);
            r.saved.lobst = true;
        } else {
            fobstac.push_back(std::move(obstmp));
        }
    }
    return Flow::kNext;
}

// INITIAL
Flow initial(Reader& r) {
    auto& g = r.m.m_genarr;
    initva(r.m, r.io, g.ac2.data(), g.spcsig.data(), g.spcdir.data(), g.kgrpnt.data());
    if (stpnow(r.m, r.io)) {
        return Flow::kReturn;
    }
    return Flow::kNext;
}

// HOTFILE (RESTART, BACKUP, SAVE)
Flow hotfile(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& g = m.m_genarr;
    if (m.swcomm3.mxc <= 0 && m.swcomm2.optg != 5) {
        msgerr(m, io, 2, "command CGRID must precede this command");
    } else if (m.swcomm3.mcgrd <= 1 && m.swangriddata.nverts <= 0) {
        msgerr(m, io, 2, " command READ BOT or READ UNSTRUC must precede this command");
    } else {
        backup(m, io, g.ac2.data(), g.spcsig.data(), g.spcdir.data(), g.kgrpnt.data(),
               g.xcgrid.data(), g.ycgrid.data());
        if (stpnow(m, io)) {
            return Flow::kReturn;
        }
    }
    return Flow::kNext;
}

// INPGRID BOTTOM|CURRENT|VX|VY|FRICTION|WIND|WX|WY|WLEVEL|ASTD|NPLANTS|
// TURBVISC|MUDLAYER|AICE|HICE|HSS|TSS|DSS ...
Flow input_grid(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    ignore(m, io, "GRID");
    inkeyw(m, io, "STA", " ");
    int igrd = 0;
    int igr2 = 0;
    fortran::Character<8> psname;
    // KEYWIS takes BOTTOM, which is also the default.
    if (keywis(m, io, "BOT")) {  // NOLINT(bugprone-branch-clone)
        igrd = 1;
        psname = "BOTTGRID";
    } else if (keywis(m, io, "CUR")) {
        igrd = 2;
        igr2 = 3;
        psname = "VXGRID  ";
    } else if (keywis(m, io, "VX")) {
        igrd = 2;
        psname = "VXGRID  ";
    } else if (keywis(m, io, "VY")) {
        igrd = 3;
        psname = "VYGRID  ";
    } else if (keywis(m, io, "FR")) {
        igrd = 4;
        psname = "FRICGRID";
    } else if (keywis(m, io, "WI")) {
        igrd = 5;
        igr2 = 6;
        psname = "WXGRID  ";
    } else if (keywis(m, io, "WX")) {
        igrd = 5;
        psname = "WXGRID  ";
    } else if (keywis(m, io, "WY")) {
        igrd = 6;
        psname = "WYGRID  ";
    } else if (keywis(m, io, "WLEV")) {
        igrd = 7;
        psname = "WLEVGRID";
    } else if (keywis(m, io, "ASTD")) {
        igrd = 10;
        psname = "ASTDGRID";
    } else if (keywis(m, io, "NPLA")) {
        igrd = 11;
        psname = "NPLAGRID";
    } else if (keywis(m, io, "TURB")) {
        igrd = 12;
        psname = "TURBGRID";
    } else if (keywis(m, io, "MUDL")) {
        igrd = 13;
        psname = "MUDLGRID";
    } else if (keywis(m, io, "AICE")) {
        igrd = 14;
        psname = "AICEGRID";
    } else if (keywis(m, io, "HICE")) {
        igrd = 15;
        psname = "HICEGRID";
    } else if (keywis(m, io, "HSS") || keywis(m, io, "IGHS")) {
        igrd = 16;
        psname = "HSSGRID";
    } else if (keywis(m, io, "TSS") || keywis(m, io, "IGTM")) {
        igrd = 17;
        psname = "TSSGRID";
    } else if (keywis(m, io, "DSS") || keywis(m, io, "IGDIR")) {
        igrd = 18;
        psname = "DSSGRID";
    } else {
        igrd = 1;
        psname = "BOTTGRID";
    }
    sinpgr(m, io, igrd, igr2, psname.view());
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    return Flow::kNext;
}

// The vertices of an unstructured grid that READINP UNSTRUCTURED has read:
// the global coordinates, the node's own, the edges and the grid's
// topology, and the computational grid as a set of output locations.
Flow unstructured_grid(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& sg = m.swangriddata;
    auto& logcom = r.saved.logcom;
    if (m.m_parall.parll && !logcom(7)) {
        msgerr(m, io, 4, "to run in parallel the mesh must be partitioned first");
    }
    if (!sg.xcugrdgl.allocated()) {
        sg.xcugrdgl.allocate({sg.nvertsg});
    }
    if (!sg.ycugrdgl.allocated()) {
        sg.ycugrdgl.allocate({sg.nvertsg});
    }
    // Whole-array assignments, which reallocate their left side to the
    // right side's shape.
    sg.xcugrdgl = sg.xcugrd;
    sg.ycugrdgl = sg.ycugrd;
    deallocate(io, sg.xcugrd, 1545, "xcugrd");
    deallocate(io, sg.ycugrd, 1545, "ycugrd");
    sg.xcugrd.allocate({sg.nverts});
    sg.ycugrd.allocate({sg.nverts});
    if (!m.m_parall.parll) {
        sg.xcugrd = sg.xcugrdgl;
        sg.ycugrd = sg.ycugrdgl;
    } else {
        for (int j = 1; j <= sg.nverts; ++j) {
            const int i = sg.ivertg(j);
            sg.xcugrd(j) = sg.xcugrdgl(i);
            sg.ycugrd(j) = sg.ycugrdgl(i);
        }
    }
    // the faces of the grid, and its vertices, cells and faces as objects
    swancreateedges(m, io);
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    swangridtopology(m, io);
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    // the computational grid
    swaninitcompgrid(m, io, logcom.data());
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    if (sg.nverts > 0) {
        model::Opsdat opstmp;
        opstmp.psname = "COMPGRID";
        opstmp.pstype = "U";
        opstmp.mip = sg.nverts;
        opstmp.xp.allocate({sg.nverts});
        opstmp.yp.allocate({sg.nverts});
        for (int jj = 1; jj <= sg.nverts; ++jj) {
            opstmp.xp(jj) = sg.xcugrd(jj);
            opstmp.yp(jj) = sg.ycugrd(jj);
        }
        append(m.outp_data, std::move(opstmp));
    }
    return Flow::kNext;
}

// READINP BOTTOM|...|COORDINATES|UNSTRUCTURED ...
Flow read_input(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c2 = m.swcomm2;
    auto& logcom = r.saved.logcom;
    if (!logcom(2)) {
        msgerr(m, io, 3, "* define computational grid before      *");
        msgerr(m, io, 3, "* reading coordinates or input grids    *");
    }
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "UNSTRUC")) {
        if (c2.optg != 5) {
            msgerr(m, io, 3, "define computational grid before reading unstructured grid");
        }
        if (m.swcomm3.oned) {
            msgerr(m, io, 4, "1D-simulation cannot be done with unstructured grid");
            return Flow::kReturn;
        }
        logcom(5) = true;
        inkeyw(m, io, "STA", "ADC");
        auto& sg = m.swangriddata;
        if (keywis(m, io, "ADC")) {
            sg.grid_generator = model::SwanGriddata::meth_adcirc;
            // The bottom is read with the grid.
            logcom(3) = true;
            c2.igtype(1) = 3;
            c2.leds(1) = 2;
        } else if (keywis(m, io, "TRIA")) {
            sg.grid_generator = model::SwanGriddata::meth_triangle;
            incstr(m, io, "FNAME", m.ocpcomm2.filenm.span(), "REQ", " ");
        } else if (keywis(m, io, "EASY")) {
            sg.grid_generator = model::SwanGriddata::meth_easy;
            incstr(m, io, "FNAME", m.ocpcomm2.filenm.span(), "REQ", " ");
        }
        swanreadgrid(m, io, m.ocpcomm2.filenm);
        if (stpnow(m, io)) {
            return Flow::kReturn;
        }
        // GOTO 444, past SREDEP
    } else {
        sredep(m, io, r.saved.lwindr, r.saved.lwindm, logcom.data());
        if (stpnow(m, io)) {
            return Flow::kReturn;
        }
    }
    // 444: set up the computational grid once its coordinates and bottom
    // are known.
    if (c2.optg == 1) {
        if (logcom(3) && !logcom(6)) {
            cginit(m, io, logcom.data());
            if (stpnow(m, io)) {
                return Flow::kReturn;
            }
        }
    } else if (c2.optg == 3) {
        if (logcom(3) && !logcom(4)) {
            msgerr(m, io, 3, "** Give CGRID command and               *");
            msgerr(m, io, 3, "** read curvilinear coordinates         *");
            msgerr(m, io, 3, "** before reading the bottom grid       *");
        } else if (logcom(2) && logcom(3) && logcom(4) && !logcom(6)) {
            cginit(m, io, logcom.data());
            if (stpnow(m, io)) {
                return Flow::kReturn;
            }
        }
    } else if (c2.optg == 5) {
        if (!logcom(5)) {
            msgerr(m, io, 3, "* read unstructured grid by means of    *");
            msgerr(m, io, 3, "* SMS/ADCIRC, Triangle or Easymesh      *");
            if (logcom(4)) {
                msgerr(m, io, 3, "* instead of curvilinear coordinates    *");
            }
        } else if (logcom(5) && logcom(2) && !logcom(4) && !logcom(6) && !logcom(7)) {
            return unstructured_grid(r);
        }
    }
    return Flow::kNext;
}

// CGRID REGULAR [xpc] [ypc] [alpc] [xlenc] [ylenc] [mxc] [myc] |
// CURVILINEAR [mxc] [myc] EXC [xexc] [yexc] [alpc] | UNSTRUCTURED,
// CIRCLE|SECTOR [dir1] [dir2] [mdc] [flow] [fhigh] [msc]
Flow cgrid(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& l = r.locals;
    auto& g = m.m_genarr;
    const auto& c4 = m.ocpcomm4;
    const int print = c4.printf;
    r.saved.logcom(2) = true;
    inkeyw(m, io, "STA", "REG");
    if (keywis(m, io, "CURV")) {
        c2.optg = 3;
        c3.xpc = 0.F;
        c3.ypc = 0.F;
        c3.alpc = 0.F;
        c3.xclen = 0.F;
        c3.yclen = 0.F;
        if (c4.itest >= 30) {
            for (const std::string_view text : {
                     "there is an unusual issue with the",
                     "curvilinear mode, so use with caution.",
                     "This issue occurs when the upwind point",
                     "has not been solved for yet, because it",
                     "falls into a different sweep. Normally,",
                     "an upwind point will always fall within",
                     "the same sweep, but this is not necessarily",
                     "the case when using curvilinear coordinates.",
                     "To state the problem another way:",
                     "the axis of the grid bends about the",
                     "direction associated with a particular",
                     "directional bin.",
                     "You may use command SET CURV or enlarge",
                     "parameter [mxitst].",
                 }) {
                msgerr(m, io, 1, text);
            }
        }
    } else if (keywis(m, io, "UNSTRUC")) {
        c2.optg = 5;
        c3.xpc = 0.F;
        c3.ypc = 0.F;
        c3.alpc = 0.F;
        c3.xclen = 0.F;
        c3.yclen = 0.F;
    } else {
        ignore(m, io, "REG");
        c2.optg = 1;
        if (m.swcomm4.kspher == 0) {
            readxy(m, io, "XPC", "YPC", c3.xpc, c3.ypc, "STA", 0.F, 0.F);
            inreal(m, io, "ALPC", c3.alpc, "UNC", 0.F);
        } else {
            // Spherical coordinates: the origin is required.
            readxy(m, io, "XPC", "YPC", c3.xpc, c3.ypc, "REQ", 0.F, 0.F);
            inreal(m, io, "ALPC", c3.alpc, "STA", 0.F);
        }
        inreal(m, io, "XLENC", c3.xclen, "RQI", 0.F);
        if (c3.oned) {
            inreal(m, io, "YLENC", c3.yclen, "STA", 0.F);
            if (c3.yclen != 0.F) {
                msgerr(m, io, 1, "1D-simulation: [ylenc] set to zero !");
            }
            c3.yclen = 0.F;
        } else {
            inreal(m, io, "YLENC", c3.yclen, "RQI", 0.F);
        }
        c3.alpc = radians(m, c3.alpc);
        c2.cvleft = true;
    }
    if (c2.optg != 5) {
        inintg(m, io, "MXC", l.mxs, "RQI", 0);
        if (c3.oned) {
            inintg(m, io, "MYC", l.mys, "STA", 0);
            if (l.mys != 0) {
                msgerr(m, io, 1, "1D-simulation: [myc] set to zero !");
            }
            l.mys = 0;
        } else {
            inintg(m, io, "MYC", l.mys, "RQI", -1);
        }
        if (m.swcomm4.kreptx == 1) {
            c3.mxc = l.mxs;
        } else {
            c3.mxc = l.mxs + 1;
        }
        c3.myc = l.mys + 1;
        c3.mmcgr = c3.mxc * c3.myc;
        c3.dx = c3.xclen / static_cast<float>(l.mxs);
        if (c3.oned) {
            c3.dy = c3.dx;
        } else {
            c3.dy = c3.yclen / static_cast<float>(l.mys);
        }
    }
    // 555
    if (c2.optg == 3) {
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "EXC")) {
            inreal(m, io, "EXCVAL", c2.excfld(8), "REQ", 0.F);
            inreal(m, io, "EXCVAL", c2.excfld(9), "STA", c2.excfld(8));
        }
        inreal(m, io, "ALPC", c3.alpc, "STA", 0.F);
        c3.alpc = radians(m, c3.alpc);
    }

    // The spectral directions.
    inkeyw(m, io, "STA", "CIR");
    if (keywis(m, io, "SEC")) {
        c3.fulcir = false;
        inreal(m, io, "DIR1", c3.spdir1, "REQ", 0.F);
        inreal(m, io, "DIR2", c3.spdir2, "REQ", 0.F);
        inintg(m, io, "MDC", c3.mdc, "RQI", 0);
    } else {
        ignore(m, io, "CIR");
        c3.fulcir = true;
        inintg(m, io, "MDC", c3.mdc, "RQI", 0);
    }

    // The frequencies: two of FLOW, FHIGH and MSC give the third.
    float frlow = 0.F;
    float frhig = 0.F;
    int mss = 0;
    inreal(m, io, "FLOW", frlow, "STA", -999.F);
    inreal(m, io, "FHIGH", frhig, "STA", -999.F);
    inintg(m, io, "MSC", mss, "STA", -999);
    int ival = std::max(
        std::max(std::abs(mss * fortran::nint(frlow)), std::abs(mss * fortran::nint(frhig))),
        std::abs(fortran::nint(frlow) * fortran::nint(frhig)));
    if (ival >= 999 * 999) {
        msgerr(m, io, 3, "At least, FLOW and FHIGH or MSC must be given!");
    }
    ival = std::max(std::max(std::abs(fortran::nint(frlow)), std::abs(fortran::nint(frhig))),
                    std::abs(mss));
    if (ival != 999) {
        const float gamma = math::exp(math::log(frhig / frlow) / static_cast<float>(mss)) - 1.F;
        io.write(print, "(A,(F7.4))") << " Resolution in sigma-space: df/f = " << gamma;
    } else if (mss == -999) {
        mss = fortran::nint(math::log(frhig / frlow) / math::log(1.1F));
        io.write(print, "(A,I3)") << " Number of meshes in sigma-space: MSC-1 = " << mss;
    } else if (frlow == -999.F) {
        frlow = frhig / math::exp(math::log(1.1F) * static_cast<float>(mss));
        io.write(print, "(A,(F7.4))") << " Lowest discrete frequency (in Hz): FLOW = " << frlow;
    } else if (frhig == -999.F) {
        frhig = frlow * math::exp(math::log(1.1F) * static_cast<float>(mss));
        io.write(print, "(A,(F7.4))") << " Highest discrete frequency (in Hz): FHIGH = " << frhig;
    }
    c3.slow = 2.F * c3.pi * frlow;
    c3.shig = 2.F * c3.pi * frhig;
    c3.msc = mss + 1;

    if (c3.fulcir) {
        c3.ddir = c3.pi2 / static_cast<float>(c3.mdc);
        // The first direction lies half a bin from the grid's x axis.
        c3.spdir1 = c3.alpc + 0.5F * c3.ddir;
    } else {
        if (c3.bnaut) {
            // From nautical to Cartesian directions.
            const float tmpdir = c3.spdir1;
            c3.spdir1 = 180.F + c3.dnorth - c3.spdir2;
            c3.spdir2 = 180.F + c3.dnorth - tmpdir;
        }
        c3.spdir1 = c3.spdir1 * c3.pi / 180.F;
        c3.spdir2 = c3.spdir2 * c3.pi / 180.F;
        if (c3.spdir2 < c3.spdir1) {
            c3.spdir2 = c3.spdir2 + c3.pi2;
        }
        c3.ddir = (c3.spdir2 - c3.spdir1) / static_cast<float>(c3.mdc);
        c3.mdc = c3.mdc + 1;
    }

    if (!g.spcsig.allocated()) {
        g.spcsig.allocate({c3.msc});
    }
    if (!g.spcdir.allocated()) {
        g.spcdir.allocate({c3.mdc, 6});
    }
    ssfill(m, io, g.spcsig.data(), g.spcdir.data());

    if (c4.itest >= 20) {
        if (c2.optg == 1) {
            io.write(print, "('GRID: REGULAR RECTANGULAR')");
        }
        if (c2.optg == 3) {
            io.write(print, "('GRID: CURVILINEAR')");
        }
        if (c2.optg == 5) {
            io.write(print, "('GRID: UNSTRUCTURED')");
        }
        io.write(print, "(' S-low: ', F6.3,' S-hig: ', F6.3, ' frintf: ', F6.3)")
            << c3.slow << c3.shig << c3.frintf;
        if (c2.optg != 5) {
            io.write(print, "(' MXC: ',I6,' MYC: ',I6,' MDC: ',I6,' MSC: ',I6)")
                << c3.mxc << c3.myc << c3.mdc << c3.msc;
        }
        if (c2.optg != 5) {
            io.write(print, "(' DX: ',E12.4,' DY: ',E12.4, ' DDIR: ', F6.3)")
                << c3.dx << c3.dy << c3.ddir;
        }
        if (c2.optg == 5) {
            io.write(print, "(' MDC: ',I6,' MSC: ',I6, ' DDIR: ', F6.3)")
                << c3.mdc << c3.msc << c3.ddir;
        }
    }

    // The coordinates of the computational grid.
    if (!g.xcgrid.allocated()) {
        g.xcgrid.allocate({c3.mxc, c3.myc});
    }
    if (!g.ycgrid.allocated()) {
        g.ycgrid.allocate({c3.mxc, c3.myc});
    }
    if (c2.optg == 1) {
        c3.cospc = math::cos(c3.alpc);
        c3.sinpc = math::sin(c3.alpc);
        for (int j = 1; j <= c3.myc; ++j) {
            for (int i = 1; i <= c3.mxc; ++i) {
                const float valx = c3.xpc + c3.cospc * static_cast<float>(i - 1) * c3.dx -
                                   c3.sinpc * static_cast<float>(j - 1) * c3.dy;
                const float valy = c3.ypc + c3.sinpc * static_cast<float>(i - 1) * c3.dx +
                                   c3.cospc * static_cast<float>(j - 1) * c3.dy;
                g.xcgrid(i, j) = valx;
                g.ycgrid(i, j) = valy;
            }
        }
    }

    // The computational grid as a set of output locations. SWAN leaves its
    // MIP, XQ and YQ undefined, and PSTYPE and OPR too on an unstructured
    // grid.
    if (c3.mxc > 0 && c3.myc > 0) {
        model::Opsdat opstmp;
        opstmp.psname = "COMPGRID";
        if (c2.optg == 1) {
            opstmp.pstype = "F";
            opstmp.opr(1) = c3.xpc;
            opstmp.opr(2) = c3.ypc;
            opstmp.opr(3) = c3.xclen;
            opstmp.opr(4) = c3.yclen;
            opstmp.opr(5) = c3.alpc;
        } else if (c2.optg == 3) {
            opstmp.pstype = "H";
            opstmp.opr(1) = static_cast<float>(c3.mxc - 1);
            opstmp.opr(2) = static_cast<float>(c3.myc - 1);
            opstmp.opr(3) = 0.F;
            opstmp.opr(4) = 0.F;
            opstmp.opr(5) = c3.alpc;
        }
        opstmp.opi(1) = c3.mxc;
        opstmp.opi(2) = c3.myc;
        opstmp.xp.allocate({0});
        opstmp.yp.allocate({0});
        append(m.outp_data, std::move(opstmp));
    }
    return Flow::kNext;
}

// BOUNDPAR, BOUNDSPEC and BOUNDNEST: SWBOUN on the whole grid, which a
// parallel run's node only has part of.
Flow boundary(Reader& r) {
    auto& m = r.m;
    auto& c3 = m.swcomm3;
    auto& mp = m.m_parall;
    const int itmp1 = c3.mxc;
    const int itmp2 = c3.myc;
    const int itmp3 = c3.mcgrd;
    const int itmp4 = c3.ngrbnd;
    c3.mxc = mp.mxcgl;
    c3.myc = mp.mycgl;
    c3.mcgrd = mp.mcgrdgl;
    c3.ngrbnd = mp.ngrbgl;
    swboun(m, r.io, mp.xgrdgl.data(), mp.ygrdgl.data(), mp.kgrpgl.data(), m.m_genarr.xytst.data(),
           mp.kgrbgl.data());
    if (stpnow(m, r.io)) {
        return Flow::kReturn;
    }
    c3.mxc = itmp1;
    c3.myc = itmp2;
    c3.mcgrd = itmp3;
    c3.ngrbnd = itmp4;
    return Flow::kNext;
}

// LIMITER [ursell] [qb]
Flow limiter(Reader& r) {
    auto& c3 = r.m.swcomm3;
    inreal(r.m, r.io, "URSELL", c3.ptriad(3), "UNC", 0.F);
    inreal(r.m, r.io, "QB", c3.pnums(28), "UNC", 0.F);
    return Flow::kNext;
}

// NUMERIC STOPC|ACCUR ... DIRIMPL ... REFRLIM ... SIGIMPL|SIGEXPL|FILTER
// ... CTHETA ... CSIGMA ... SETUP ...
Flow numeric(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pnums = c3.pnums;
    inkeyw(m, io, "REQ", "  ");
    // The stopping criterion.
    if (keywis(m, io, "STOPC")) {
        pnums(21) = 1.F;
        inreal(m, io, "DABS", pnums(2), "UNC", 0.F);
        inreal(m, io, "DREL", pnums(1), "UNC", 0.F);
        inreal(m, io, "CURVAT", pnums(15), "UNC", 0.F);
        inreal(m, io, "NPNTS", pnums(4), "UNC", 0.F);
        inreal(m, io, "DTABS", pnums(3), "STA", 1000.F);
        inreal(m, io, "CURVT", pnums(16), "STA", 1000.F);
        inkeyw(m, io, "STA", "STAT");
        if (keywis(m, io, "STAT")) {
            inintg(m, io, "MXITST", c3.mxitst, "STA", 50);
            inreal(m, io, "ALFA", pnums(30), "UNC", 0.F);
        } else if (keywis(m, io, "ITERMX")) {
            inintg(m, io, "MXITST", c3.mxitst, "REQ", 0);
            c3.mxitns = c3.mxitst;
            msgerr(m, io, 1, "[itermx] is replaced; see user manual");
        } else if (keywis(m, io, "NONST")) {
            inintg(m, io, "MXITNS", c3.mxitns, "REQ", 0);
        }
        inreal(m, io, "LIMITER", pnums(20), "UNC", 0.F);
    } else if (keywis(m, io, "ACCUR")) {
        pnums(21) = 0.F;
        inreal(m, io, "DREL", pnums(1), "UNC", 0.F);
        inreal(m, io, "DHOVAL", pnums(15), "UNC", 0.F);
        inreal(m, io, "DTOVAL", pnums(16), "UNC", 0.F);
        inreal(m, io, "NPNTS", pnums(4), "UNC", 0.F);
        inkeyw(m, io, "STA", "STAT");
        if (keywis(m, io, "STAT")) {
            inintg(m, io, "MXITST", c3.mxitst, "UNC", 0);
            inreal(m, io, "ALFA", pnums(30), "UNC", 0.F);
        } else if (keywis(m, io, "ITERMX")) {
            inintg(m, io, "MXITST", c3.mxitst, "REQ", 0);
            c3.mxitns = c3.mxitst;
            msgerr(m, io, 1, "[itermx] is replaced; see user manual");
        } else if (keywis(m, io, "NONST")) {
            inintg(m, io, "MXITNS", c3.mxitns, "REQ", 0);
        }
        inreal(m, io, "LIMITER", pnums(20), "UNC", 0.F);
    }
    // Propagation in directional space.
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "DIR")) {
        inreal(m, io, "CDD", pnums(6), "UNC", 0.F);
        inreal(m, io, "CDLIM", pnums(17), "STA", -1.F);
        if (pnums(17) < 0.F) {
            c3.irefr = 1;
        }
        if (eqreal(m, io, pnums(17), 0.F)) {
            c3.irefr = 0;
            msgerr(m, io, 0, "Refraction deactivated");
        }
        inkeyw(m, io, "STA", "WNUM");
        if (keywis(m, io, "DEP")) {
            pnums(32) = 0.F;
        } else if (keywis(m, io, "WNUM")) {
            pnums(32) = 1.F;
        }
    }
    // The limiter on refraction.
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "REFRL")) {
        pnums(29) = 1.F;
        inreal(m, io, "FRLIM", pnums(26), "UNC", 0.F);
        inreal(m, io, "POWER", pnums(27), "UNC", 0.F);
    }
    // Propagation in frequency space.
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "SIGIM") || keywis(m, io, "IMP")) {
        pnums(8) = 1.F;
        inreal(m, io, "CSS", pnums(7), "UNC", 0.F);
        inreal(m, io, "EPS1", pnums(11), "UNC", 0.F);
        inreal(m, io, "EPS2", pnums(12), "UNC", 0.F);
        inreal(m, io, "OUTP", pnums(13), "UNC", 0.F);
        inreal(m, io, "NITER", pnums(14), "UNC", 0.F);
    } else if (keywis(m, io, "SIGEX") || keywis(m, io, "EXP")) {
        pnums(8) = 2.F;
        inreal(m, io, "CSS", pnums(7), "UNC", 0.F);
        inreal(m, io, "CFL", pnums(19), "UNC", 0.F);
    } else if (keywis(m, io, "FIL")) {
        pnums(8) = 3.F;
        inreal(m, io, "DIFFC", pnums(9), "UNC", 0.F);
    }
    // CFL limiters in directional and frequency space.
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "CT")) {
        pnums(35) = 1.F;
        inreal(m, io, "CFL", pnums(36), "STA", 0.9F);
    }
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "CS")) {
        pnums(33) = 1.F;
        inreal(m, io, "CFL", pnums(34), "STA", 0.9F);
    }
    // The solver of the wave-induced setup.
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "SETUP")) {
        inreal(m, io, "EPS2", pnums(23), "UNC", 0.F);
        inreal(m, io, "OUTP", pnums(24), "UNC", 0.F);
        inreal(m, io, "NITER", pnums(25), "UNC", 0.F);
    }
    return Flow::kNext;
}

// SETUP [supcor]
Flow setup(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    if (m.swcomm4.kspher != 0) {
        msgerr(m, io, 2, "setup will not be compute correctly with spherical coordinates");
    }
    if (m.m_parall.parll && !c3.oned) {
        msgerr(m, io, 4, "setup is not supported in parallel run");
        return Flow::kReturn;
    }
    if (m.swcomm2.optg == 5) {
        msgerr(m, io, 2, " No setup for unstructured grid");
        c3.lsetup = 0;
        return Flow::kNext;
    }
    c3.lsetup = 1;
    inreal(m, io, "SUPCOR", c3.psetup(2), "UNC", 0.F);
    // Room for the setup and the depths it changes.
    c3.jsetup = c3.mcmvar + 1;
    c3.jdpsav = c3.mcmvar + 2;
    c3.mcmvar = c3.mcmvar + 2;
    c3.alocmp = true;
    return Flow::kNext;
}

// DIFFRACTION [idiffr] [smpar] [smnum] [cgmod]
Flow diffraction(Reader& r) {
    auto& c3 = r.m.swcomm3;
    inintg(r.m, r.io, "IDIFFR", c3.idiffr, "STA", 1);
    inreal(r.m, r.io, "SMPAR", c3.pdiffr(1), "STA", 0.0F);
    inreal(r.m, r.io, "SMNUM", c3.pdiffr(2), "STA", 0.F);
    inreal(r.m, r.io, "CGMOD", c3.pdiffr(3), "STA", 1.F);
    return Flow::kNext;
}

// SURFBEAT [df] [nmax] [emin] UNIFORM|LOGARITHMIC
Flow surfbeat(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& iem = m.swaniem;
    if (m.swcomm3.oned) {
        msgerr(m, io, 2, "surfbeat computation not allowed in 1D mode");
    }
    if (m.swcomm2.optg != 1) {
        msgerr(m, io, 2, "surfbeat only supported for rectilinear grids");
        m.swcomm3.lsrfb = false;
        return Flow::kNext;
    }
    m.swcomm3.lsrfb = true;
    inreal(m, io, "DF", iem.dfiem, "STA", 0.01F);
    inintg(m, io, "NMAX", iem.nmax, "STA", 50000);
    inreal(m, io, "EMIN", iem.e_trsh, "STA", 0.05F);
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "UNIF")) {
        iem.sflog = false;
    }
    if (keywis(m, io, "LOG")) {
        iem.sflog = true;
    }
    return Flow::kNext;
}

// SET [level] [nor] [depmin] [maxmes] [maxerr] [grav] [rho] [cdcap]
// [uscap] [inrhog] [hsrerr] NAUTICAL|CARTESIAN [pwtail] [froudmax]
// [icewind] [excmark] [sort] [nsweep] CURVILINEAR [printf] [prtest]
Flow set(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& o4 = m.ocpcomm4;
    auto& sg = m.swangriddata;
    inreal(m, io, "LEVEL", c3.wlev, "UNC", 0.F);
    inreal(m, io, "NOR", c3.dnorth, "UNC", 0.F);
    inreal(m, io, "DEPMIN", c3.depmin, "UNC", 0.F);
    inintg(m, io, "MAXMES", m.swcomm4.maxmes, "UNC", 0);
    inintg(m, io, "MAXERR", o4.maxerr, "UNC", 0);
    inreal(m, io, "GRAV", c3.grav, "UNC", 0.F);
    inreal(m, io, "RHO", c3.rho, "UNC", 0.F);
    inreal(m, io, "CDCAP", c3.cdcap, "UNC", 0.F);
    inreal(m, io, "USCAP", c3.uscap, "UNC", 0.F);
    inintg(m, io, "INRHOG", m.swcomm1.inrhog, "UNC", 0);
    inreal(m, io, "HSRERR", c3.hsrerr, "UNC", 0.F);
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "NAUT")) {
        c3.bnaut = true;
        m.swcomm1.outpar(4) = 0.F;
    }
    if (keywis(m, io, "CART")) {
        c3.bnaut = false;
    }
    if (o4.itest >= 20) {
        io.write(o4.prtest, "*") << " Set NAUT command: BNAUT=" << c3.bnaut;
    }
    inreal(m, io, "PWTAIL", c3.pwtail(1), "UNC", 0.F);
    if (m.ocpcomm1.chgval) {
        if (c3.pwtail(1) <= 1.F) {
            msgerr(m, io, 3, "Incorrect PWTAIL");
        }
        c3.pwtail(3) = c3.pwtail(1) + 1.F;
    }
    inreal(m, io, "FROUDMAX", c3.pnums(18), "UNC", 0.F);
    inreal(m, io, "ICEWIND", c3.icewind, "UNC", 0.F);
    inintg(m, io, "EXCMARK", sg.excmark, "UNC", 0);
    inreal(m, io, "SORT", sg.usort, "UNC", 0.F);
    inintg(m, io, "NSWEEP", sg.nsweep, "UNC", 0);
    if (keywis(m, io, "CURV")) {
        m.swcomm2.ccurv = true;
    }
    inintg(m, io, "PRINTF", o4.printf, "UNC", 0);
    inintg(m, io, "PRTEST", o4.prtest, "UNC", 0);
    if (sg.usort > -999.F) {
        sg.usort = degcnv(m, io, sg.usort);
        sg.usort = radians(m, sg.usort);
    }
    return Flow::kNext;
}

// SWREAD's IVOTP: the quantities with an integration range in OUTPAR.
constexpr std::array<int, 15> kIvotp = {10, 11, 13, 15, 16, 17, 18, 19, 28, 32, 33, 42, 43, 47, 48};

// QUANTITY <quantities> 'short' 'long' [lexp] [hexp] [excv] [ref] [power]
// [fswell] [fmin] [fmax] [noswll] PROBLEMCOORD|FRAME
Flow quantity(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c1 = m.swcomm1;
    // The quantities, in the list that FRSTQ starts.
    std::vector<int> quantities;
    // The values read last apply to every quantity of the command.
    fortran::Character<6> qovsnm;
    fortran::Character<40> qovlnm;
    fortran::Fixed<float, 10> qr{};
    int ivtype = 0;
    for (;;) {
        svartp(m, io, ivtype);  // 70
        if (ivtype >= 1 && ivtype <= model::Swcomm1::nmovar) {
            quantities.push_back(ivtype);
            incstr(m, io, "SHORT", qovsnm.span(), "STA", " ");
            incstr(m, io, "LONG", qovlnm.span(), "STA", " ");
            inreal(m, io, "LEXP", qr(1), "STA", 999.F);
            inreal(m, io, "HEXP", qr(2), "STA", -999.F);
            inreal(m, io, "EXCV", qr(3), "STA", 999.F);
            double dval = 0.;
            inctim(m, io, m.ocpcomm4.itmopt, "REF", dval, "STA", -9.99E2);
            qr(4) = static_cast<float>(dval);
            inreal(m, io, "POWER", qr(5), "STA", -999.F);
            inreal(m, io, "FSWELL", qr(6), "STA", -999.F);
            inreal(m, io, "FMIN", qr(8), "STA", 999.F);
            inreal(m, io, "FMAX", qr(9), "STA", -999.F);
            inreal(m, io, "NOSWLL", qr(10), "STA", -999.F);
            inkeyw(m, io, "STA", " ");
            if (keywis(m, io, "PROBLEM") || keywis(m, io, "USER")) {
                qr(7) = 0.F;
            } else if (keywis(m, io, "FRAME")) {
                qr(7) = 1.F;
            } else {
                qr(7) = -999.F;
            }
            continue;
        }
        if (ivtype != 999) {
            msgerr(m, io, 2, "unknown quantity ");
        }
        break;
    }
    for (const int quantity : quantities) {
        ivtype = quantity;
        if (qovsnm != " ") {
            c1.ovsnam(ivtype) = qovsnm;
        }
        if (qovlnm != " ") {
            c1.ovlnam(ivtype) = qovlnm;
        }
        if (qr(1) != 999.F) {
            c1.ovlexp(ivtype) = qr(1);
        }
        if (qr(2) != -999.F) {
            c1.ovhexp(ivtype) = qr(2);
        }
        if (qr(3) != 999.F) {
            c1.ovexcv(ivtype) = qr(3);
        }
        if (ivtype == 40 || ivtype == 41) {
            if (m.swcomm3.nstatm == 0) {
                msgerr(m, io, 2, "Time output asked in stationary mode");
            }
        }
        if (ivtype == 41) {
            if (qr(4) != -999.F) {
                c1.outpar(1) = qr(4);
            }
        } else if (ivtype == 42 || ivtype == 43) {
            if (qr(5) != -999.F) {
                c1.outpar(2) = qr(5);
            }
        } else if (ivtype == 17) {
            if (qr(5) != -999.F) {
                c1.outpar(3) = qr(5);
            }
        } else if (ivtype == 44) {
            if (qr(6) != -999.F) {
                c1.outpar(5) = qr(6);
            }
        } else if (ivtype == 100 || ivtype == 110 || ivtype == 120 || ivtype == 130 ||
                   ivtype == 140 || ivtype == 150 || ivtype == 160 || ivtype == 170) {
            if (qr(10) != -999.F) {
                c1.outpar(51) = qr(10);
            }
        }
        const auto found = std::find(kIvotp.begin(), kIvotp.end(), ivtype);
        if (found != kIvotp.end()) {
            // INDX = MINLOC(IVOTP, IVOTP==IVTYPE)
            const auto indx = static_cast<int>(found - kIvotp.begin()) + 1;
            if (qr(8) != 999.F) {
                c1.outpar(indx + 5) = 1.F;
                c1.outpar(indx + 20) = qr(8);
            }
            if (qr(9) != -999.F) {
                c1.outpar(indx + 5) = 1.F;
                c1.outpar(indx + 35) = qr(9);
            }
            if (c1.outpar(indx + 20) > c1.outpar(indx + 35)) {
                msgerr(m, io, 2, "fmin cannot be larger than fmax");
            }
        } else {
            if (qr(8) != 999.F || qr(9) != -999.F) {
                msgerr(m, io, 1, "Integration range not allowed for this quantity");
            }
        }
        if (c1.ovsvty(ivtype) == 2 || c1.ovsvty(ivtype) == 3) {
            // A direction or vector: in problem or frame coordinates.
            if (qr(7) != -999.F) {
                c1.outpar(4) = qr(7);
                if (m.swcomm3.bnaut && c1.ovsvty(ivtype) == 2) {
                    msgerr(m, io, 1, "option not allowed with Nautical convention");
                }
            }
        }
    }
    return Flow::kNext;
}

// CICE ADCICE [wbiceth]
Flow cice(Reader& r) {
    auto& c3 = r.m.swcomm3;
    c3.iice = 1;
    inkeyw(r.m, r.io, "STA", "ADCICE");
    if (keywis(r.m, r.io, "ADCICE")) {
        c3.iice = 2;
        inreal(r.m, r.io, "WBICETH", c3.wbiceth, "STA", 70.0F);
    } else {
        wrnkey(r.m, r.io);
    }
    return Flow::kNext;
}

// BREAKING CONSTANT|VARIABLE|RUESSINK|TG|BKD|ASYMPTOTIC ... DIRECTIONAL
// [spread] FREQDEP [power] [fmin] [fmax]
Flow breaking(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& psurf = c3.psurf;
    inkeyw(m, io, "STA", "CON");
    if (keywis(m, io, "CON")) {
        c3.isurf = 1;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.0F);
        inreal(m, io, "GAMMA", psurf(2), "STA", 0.73F);
    } else if (keywis(m, io, "VAR") || keywis(m, io, "NEL")) {
        c3.isurf = 2;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.5F);
        inreal(m, io, "GAMMIN", psurf(4), "STA", 0.55F);
        inreal(m, io, "GAMMAX", psurf(5), "STA", 0.81F);
        inreal(m, io, "GAMNEG", psurf(6), "STA", 0.73F);
        inreal(m, io, "COEFF1", psurf(7), "STA", 0.88F);
        inreal(m, io, "COEFF2", psurf(8), "STA", 0.012F);
    } else if (keywis(m, io, "RUE")) {
        c3.isurf = 3;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.0F);
        inreal(m, io, "A", psurf(4), "STA", 0.76F);
        inreal(m, io, "B", psurf(5), "STA", 0.29F);
    } else if (keywis(m, io, "TG")) {
        c3.isurf = 4;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.0F);
        inreal(m, io, "GAMMA", psurf(4), "STA", 0.42F);
        inreal(m, io, "POWN", psurf(5), "STA", 4.0F);
    } else if (keywis(m, io, "BKD")) {
        c3.isurf = 6;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.00F);
        inreal(m, io, "GAMMA0", psurf(4), "STA", 0.54F);
        inreal(m, io, "A1", psurf(5), "STA", 7.59F);
        inreal(m, io, "A2", psurf(6), "STA", -8.06F);
        inreal(m, io, "A3", psurf(7), "STA", 8.09F);
        inreal(m, io, "NPNTS", c3.pnums(37), "STA", 95.F);
        // Room for the breaker parameter.
        c3.jgamma = c3.mcmvar + 1;
        c3.mcmvar = c3.mcmvar + 1;
        c3.alocmp = true;
    } else if (keywis(m, io, "ASYM")) {
        c3.isurf = 7;
        inreal(m, io, "ALPHA", psurf(1), "STA", 1.0F);
        inreal(m, io, "GAMMA0", psurf(4), "STA", 0.6F);
        inreal(m, io, "A", psurf(5), "STA", 0.8F);
        c3.jgamma = c3.mcmvar + 1;
        c3.mcmvar = c3.mcmvar + 1;
        c3.alocmp = true;
    }
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "DIR") || c3.isurf == 6) {
        c3.idisrf = 1;
        inreal(m, io, "SPREAD", psurf(15), "STA", 12.5F);
    }
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "FREQD")) {
        c3.ifrsrf = 1;
        inreal(m, io, "POWER", psurf(16), "STA", 2.0F);
        inreal(m, io, "FMIN", psurf(17), "STA", 0.0F);
        inreal(m, io, "FMAX", psurf(18), "STA", 1000.F);
    }
    return Flow::kNext;
}

// The variables that the wind input of Janssen adds to the computation:
// U*, z0, the drag coefficient and the wave stress. JANS of WCAP and GEN3.
void janssen_variables(model::Swcomm3& c3) {
    c3.justar = c3.mcmvar + 1;
    c3.jzel = c3.mcmvar + 2;
    c3.jcdrag = c3.mcmvar + 3;
    c3.jtauw = c3.mcmvar + 4;
    c3.mcmvar = c3.mcmvar + 4;
    c3.alocmp = true;
}

// WCAPPING KOMEN|JANSSEN|LHIG|BJ|KBJ|AB ...
Flow whitecapping(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pwcap = c3.pwcap;
    inkeyw(m, io, "STA", "AB");
    if (keywis(m, io, "KOM")) {
        if (r.saved.wcapset) {
            msgerr(m, io, 4, "whitecapping is already set");
        }
        c3.iwcap = 1;
        r.saved.wcapset = true;
        inreal(m, io, "CDS2", pwcap(1), "UNC", 0.F);
        inreal(m, io, "STPM", pwcap(2), "UNC", 0.F);
        inreal(m, io, "POWST", pwcap(9), "UNC", 0.F);
        inreal(m, io, "DELTA", pwcap(10), "UNC", 0.F);
        inreal(m, io, "POWK", pwcap(11), "UNC", 0.F);
    } else if (keywis(m, io, "JANS")) {
        c3.iwcap = 2;
        inreal(m, io, "CDS1", pwcap(3), "UNC", 0.F);
        inreal(m, io, "DELTA", pwcap(4), "UNC", 0.F);
        pwcap(1) = pwcap(3) * math::pow(pwcap(2), pwcap(9));
        pwcap(10) = pwcap(4);
        janssen_variables(c3);
        inreal(m, io, "PWTAIL", c3.pwtail(1), "STA", 5.F);
        if (c3.pwtail(1) <= 1.F) {
            msgerr(m, io, 3, "Incorrect PWTAIL");
        }
        c3.pwtail(3) = c3.pwtail(1) + 1.F;
    } else if (keywis(m, io, "LHIG")) {
        c3.iwcap = 3;
        inreal(m, io, "CFLHIG", pwcap(5), "UNC", 0.F);
    } else if (keywis(m, io, "BJ")) {
        c3.iwcap = 4;
        inreal(m, io, "BJSTP", pwcap(6), "UNC", 0.F);
        inreal(m, io, "BJALF", pwcap(7), "UNC", 0.F);
    } else if (keywis(m, io, "KBJ")) {
        c3.iwcap = 5;
        inreal(m, io, "BJSTP", pwcap(6), "UNC", 0.F);
        inreal(m, io, "BJALF", pwcap(7), "UNC", 0.F);
        inreal(m, io, "KCONV", pwcap(8), "UNC", 0.F);
    } else if (keywis(m, io, "AB")) {
        c3.iwcap = 7;
        inreal(m, io, "CDS2", pwcap(1), "STA", 5.0E-5F);
        inreal(m, io, "BR", pwcap(12), "STA", 1.75E-3F);
        inkeyw(m, io, "STA", "  ");
        if (keywis(m, io, "CUR")) {
            c3.iwccur = 1;
            inreal(m, io, "CDS3", pwcap(14), "STA", 0.8F);
        }
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// FRICTION JONSWAP CONSTANT [cfjon] | JONSWAP VARIABLE ... | COLLINS
// [cfw] [cfc] | MADSEN [kn] | RIPPLES [s] [d]
Flow friction(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pbot = c3.pbot;
    c3.ibot = 1;
    inkeyw(m, io, "STA", "JON");
    if (keywis(m, io, "JON")) {
        inkeyw(m, io, "STA", "CON");
        if (keywis(m, io, "VAR")) {
            c3.ibot = 4;
            inreal(m, io, "CFJ1", pbot(6), "STA", 0.038F);
            inreal(m, io, "CFJ2", pbot(7), "STA", 0.067F);
            inreal(m, io, "DSP1", pbot(8), "STA", 10.F);
            inreal(m, io, "DSP2", pbot(9), "STA", 30.F);
        } else {
            ignore(m, io, "CON");
            c3.ibot = 1;
            inreal(m, io, "CFJON", pbot(3), "UNC", 0.F);
        }
    } else if (keywis(m, io, "COLL")) {
        c3.ibot = 2;
        inreal(m, io, "CFW", pbot(2), "UNC", 0.F);
        inreal(m, io, "CFC", pbot(1), "UNC", 0.F);
    } else if (keywis(m, io, "MAD")) {
        c3.ibot = 3;
        inreal(m, io, "KN", pbot(5), "UNC", 0.F);
    } else if (keywis(m, io, "RIP")) {
        c3.ibot = 5;
        inreal(m, io, "S", pbot(6), "UNC", 0.F);
        inreal(m, io, "D", pbot(7), "UNC", 0.F);
        // Room for the ripple friction.
        c3.jfrc2 = c3.mcmvar + 1;
        c3.mcmvar = c3.mcmvar + 1;
        c3.alocmp = true;
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// MUD [layer] [rhom] [viscm] [rhow] [viscw]
Flow mud(Reader& r) {
    auto& m = r.m;
    auto& pmud = m.swcomm3.pmud;
    m.swcomm3.imud = 1;
    inreal(m, r.io, "LAYER", pmud(1), "UNC", 0.F);
    inreal(m, r.io, "RHOM", pmud(2), "UNC", 0.F);
    inreal(m, r.io, "VISCM", pmud(3), "UNC", 0.F);
    inreal(m, r.io, "RHOW", pmud(4), "UNC", 0.F);
    inreal(m, r.io, "VISCW", pmud(5), "UNC", 0.F);
    return Flow::kNext;
}

// IC4M2 [aice] [c0] ... [c6]
Flow ic4m2(Reader& r) {
    auto& m = r.m;
    auto& c3 = m.swcomm3;
    c3.iice = 3;
    inreal(m, r.io, "AICE", c3.pice(1), "REQ", 0.F);
    inreal(m, r.io, "C0", c3.psice(2), "REQ", 0.F);
    inreal(m, r.io, "C1", c3.psice(3), "REQ", 0.F);
    inreal(m, r.io, "C2", c3.psice(4), "REQ", 0.F);
    inreal(m, r.io, "C3", c3.psice(5), "REQ", 0.F);
    inreal(m, r.io, "C4", c3.psice(6), "REQ", 0.F);
    inreal(m, r.io, "C5", c3.psice(7), "REQ", 0.F);
    inreal(m, r.io, "C6", c3.psice(8), "REQ", 0.F);
    return Flow::kNext;
}

// ICE [aice] [hice]
Flow ice(Reader& r) {
    auto& c3 = r.m.swcomm3;
    inreal(r.m, r.io, "AICE", c3.pice(1), "REQ", 0.F);
    inreal(r.m, r.io, "HICE", c3.pice(2), "REQ", 0.F);
    return Flow::kNext;
}

// SICE R19 [c0] ... [c6] | D15 [chf] | M18 [chf] | R21B [chf] [npf]
Flow sice(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& psice = c3.psice;
    c3.iice = 3;
    inkeyw(m, io, "STA", "R19");
    if (keywis(m, io, "R19")) {
        inreal(m, io, "C0", psice(2), "STA", 0.F);
        inreal(m, io, "C1", psice(3), "STA", 0.F);
        inreal(m, io, "C2", psice(4), "STA", 1.06e-3F);
        inreal(m, io, "C3", psice(5), "STA", 0.F);
        inreal(m, io, "C4", psice(6), "STA", 2.30e-2F);
        inreal(m, io, "C5", psice(7), "STA", 0.F);
        inreal(m, io, "C6", psice(8), "STA", 0.F);
    } else if (keywis(m, io, "D15")) {
        c3.iice = 4;
        inreal(m, io, "CHF", psice(1), "STA", 0.1F);
    } else if (keywis(m, io, "M18")) {
        c3.iice = 5;
        inreal(m, io, "CHF", psice(1), "STA", 0.059F);
    } else if (keywis(m, io, "R21B")) {
        c3.iice = 6;
        inreal(m, io, "CHF", psice(1), "STA", 2.9F);
        inreal(m, io, "NPF", psice(2), "STA", 4.5F);
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// VEGETATION [iveg] < [height] [diamtr] [nstems] [drag] >
Flow vegetation(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& g = m.m_genarr;
    struct Layer {
        float h;
        float d;
        int n;
        float c;
    };
    inintg(m, io, "IVEG", c3.iveg, "STA", 1);
    c3.ilmax = 0;
    std::vector<Layer> layers;
    for (;;) {
        float hh = 0.F;
        inreal(m, io, "HEIGHT", hh, "REP", -1.F);  // 303
        if (hh == -1.F) {
            break;
        }
        if (hh < 0.F) {
            msgerr(m, io, 2, "height is negative");
            hh = 0.F;
        }
        float dd = 0.F;
        inreal(m, io, "DIAMTR", dd, "REQ", 0.F);
        if (dd < 0.F) {
            msgerr(m, io, 2, "stem diameter is negative");
            dd = 0.F;
        }
        int nn = 0;
        inintg(m, io, "NSTEMS", nn, "REQ", 1);
        if (nn <= 0) {
            msgerr(m, io, 2, "number of stems is negative or zero");
            nn = 1;
        }
        float cc = 0.F;
        inreal(m, io, "DRAG", cc, "REQ", 0.F);
        if (cc < 0.F) {
            msgerr(m, io, 2, "drag coefficient is negative");
            cc = 0.F;
        }
        c3.ilmax = c3.ilmax + 1;
        layers.push_back({hh, dd, nn, cc});
        r.locals.tmpv = true;
    }
    if (c3.ilmax == 0) {
        msgerr(m, io, 2, "No vegetation parameters found");
    }
    if (c3.ilmax > 1 && c3.iveg != 1) {
        msgerr(m, io, 2, "vertical distribution of vegetation is not allowed");
    }
    if (!g.layh.allocated()) {
        g.layh.allocate({c3.ilmax});
    }
    if (!g.vegdil.allocated()) {
        g.vegdil.allocate({c3.ilmax});
    }
    if (!g.vegnsl.allocated()) {
        g.vegnsl.allocate({c3.ilmax});
    }
    if (!g.vegdrl.allocated()) {
        g.vegdrl.allocate({c3.ilmax});
    }
    for (int jj = 1; jj <= c3.ilmax; ++jj) {
        const Layer& layer = layers[static_cast<std::size_t>(jj - 1)];
        g.layh(jj) = layer.h;
        g.vegdil(jj) = layer.d;
        g.vegnsl(jj) = static_cast<float>(layer.n);
        g.vegdrl(jj) = layer.c;
    }
    deallocate(io, r.locals.tmpv, 2734, "tmpv");
    return Flow::kNext;
}

// TURBULENCE [ctb] CURRENT [tbcur]
Flow turbulence(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    c3.iturbv = 1;
    inreal(m, io, "CTB", c3.pturbv(1), "STA", 0.01F);
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "CUR")) {
        inreal(m, io, "TBCUR", c3.pturbv(2), "STA", 0.004F);
        if (m.swcomm2.vartur) {
            msgerr(m, io, 1, "turbulence is read; option CUR ignored");
            c3.pturbv(2) = -1.F;
        } else {
            m.swcomm2.vartur = true;
            // Room for the turbulent viscosity and its gradient.
            c3.mcmvar = c3.mcmvar + 2;
            c3.jturb2 = c3.mcmvar - 1;
            c3.jturb3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else {
        c3.pturbv(2) = -1.F;
    }
    return Flow::kNext;
}

// WIND [vel] [dir] [astd]
Flow wind(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    r.saved.lwindr = 1;
    c3.iwind = r.saved.lwindm;
    if (!m.swcomm2.varwi) {
        m.swcomm2.varwi = false;
        inreal(m, io, "VEL", c3.u10, "REQ", 0.F);
        inreal(m, io, "DIR", c3.wdip, "REQ", 0.F);
        inreal(m, io, "ASTD", c3.castd, "STA", 0.F);
    } else {
        c3.u10 = 0.F;
        c3.wdip = 0.F;
        c3.castd = 0.F;
    }
    c3.wdip = degcnv(m, io, c3.wdip);
    if (c3.iwind == 0) {
        c3.iwind = 4;
    }
    c3.wdip = radians(m, c3.wdip);
    return Flow::kNext;
}

// The wind input's tail: 5 instead of 4, for GEN1, GEN2 and GEN3 JANSSEN.
void wind_tail(model::Modules& m, fortran::Io& io) {
    auto& pwtail = m.swcomm3.pwtail;
    if (eqreal(m, io, pwtail(1), 4.F)) {
        pwtail(1) = 5.F;
        pwtail(3) = pwtail(1) + 1.F;
    }
}

// GEN1 [cf10] [cf20] [cf30] [cf40] [edmlpm] [cdrag] [umin] [cfpm]
Flow gen1(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pwind = c3.pwind;
    c3.igen = 1;
    r.saved.lwindm = 1;
    if (r.saved.lwindr > 0) {
        c3.iwind = r.saved.lwindm;
    }
    c3.iquad = 0;
    c3.iwcap = 0;
    inreal(m, io, "CF10", pwind(1), "UNC", 0.F);
    inreal(m, io, "CF20", pwind(2), "UNC", 0.F);
    inreal(m, io, "CF30", pwind(3), "UNC", 0.F);
    inreal(m, io, "CF40", pwind(4), "UNC", 0.F);
    inreal(m, io, "EDMLPM", pwind(10), "UNC", 0.F);
    inreal(m, io, "CDRAG", pwind(11), "UNC", 0.F);
    inreal(m, io, "UMIN", pwind(12), "UNC", 0.F);
    inreal(m, io, "CFPM", pwind(13), "UNC", 0.F);
    wind_tail(m, io);
    return Flow::kNext;
}

// GEN2 [cf10] [cf20] [cf30] [cf40] [cf50] [cf60] [edmlpm] [cdrag] [umin]
// [cfpm]
Flow gen2(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pwind = c3.pwind;
    c3.igen = 2;
    r.saved.lwindm = 2;
    if (r.saved.lwindr > 0) {
        c3.iwind = r.saved.lwindm;
    }
    c3.iquad = 0;
    c3.iwcap = 0;
    inreal(m, io, "CF10", pwind(1), "UNC", 0.F);
    inreal(m, io, "CF20", pwind(2), "UNC", 0.F);
    inreal(m, io, "CF30", pwind(3), "UNC", 0.F);
    inreal(m, io, "CF40", pwind(4), "UNC", 0.F);
    inreal(m, io, "CF50", pwind(5), "UNC", 0.F);
    inreal(m, io, "CF60", pwind(6), "UNC", 0.F);
    inreal(m, io, "EDMLPM", pwind(10), "UNC", 0.F);
    inreal(m, io, "CDRAG", pwind(11), "UNC", 0.F);
    inreal(m, io, "UMIN", pwind(12), "UNC", 0.F);
    inreal(m, io, "CFPM", pwind(13), "UNC", 0.F);
    wind_tail(m, io);
    return Flow::kNext;
}

// GEN3 JANSSEN|KOMEN|YAN|WESTHUYSEN|BABANIN|ST6 ... DRAG WU|FIT|SWELL AGROW
// [a]
Flow gen3(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& s = r.saved;
    auto& pwcap = c3.pwcap;
    // The wind input formulation, for the wind given or still to come.
    const auto wind_input = [&](int lwindm) {
        s.lwindm = lwindm;
        if (s.lwindr > 0) {
            c3.iwind = s.lwindm;
        }
    };
    c3.igen = 3;
    inkeyw(m, io, "STA", "WESTH");
    if (keywis(m, io, "JANS")) {
        wind_input(4);
        c3.iwcap = 2;
        inreal(m, io, "CDS1", pwcap(3), "UNC", 0.F);
        inreal(m, io, "DELTA", pwcap(4), "UNC", 0.F);
        pwcap(1) = pwcap(3) * math::pow(pwcap(2), pwcap(9));
        pwcap(10) = pwcap(4);
        janssen_variables(c3);
        wind_tail(m, io);
    } else if (keywis(m, io, "YAN")) {
        wind_input(5);
    } else if (keywis(m, io, "WESTH")) {
        wind_input(5);
        c3.iwcap = 7;
        inreal(m, io, "CDS2", pwcap(1), "STA", 5.0E-5F);
        inreal(m, io, "BR", pwcap(12), "STA", 1.75E-3F);
    } else if (keywis(m, io, "BAB")) {
        wind_input(8);
        c3.idrag = 4;
        if (s.wcapset) {
            msgerr(m, io, 4, "whitecapping is already set");
        }
        s.wcapset = true;
        c3.iwcap = 8;
        inreal(m, io, "A1SDS", c3.a1sds, "REQ", 0.F);
        inreal(m, io, "A2SDS", c3.a2sds, "REQ", 0.F);
        inreal(m, io, "P1SDS", c3.p1sds, "REQ", 0.F);
        inreal(m, io, "P2SDS", c3.p2sds, "REQ", 0.F);
        // The legacy swell dissipation.
        c3.rogers = true;
        if (s.swellset) {
            msgerr(m, io, 4, "swell dissipation is already set");
        }
        s.swellset = true;
        inreal(m, io, "CDSV", c3.cdsv, "REQ", 0.F);
        inreal(m, io, "FESWELL", c3.feswell, "REQ", 0.F);
        inkeyw(m, io, "REQ", " ");
        if (keywis(m, io, "UP")) {
            c3.upwards = true;
        } else if (keywis(m, io, "DOWN")) {
            c3.upwards = false;
        } else {
            wrnkey(m, io);
        }
        inkeyw(m, io, "STA", " ");
        c3.vector_tau = keywis(m, io, "VECTAU");
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "TRUE10")) {
            c3.true_u10 = true;
        }
    } else if (keywis(m, io, "ST6")) {
        wind_input(8);
        c3.iwcap = 8;
        inreal(m, io, "A1SDS", c3.a1sds, "UNC", 0.F);
        inreal(m, io, "A2SDS", c3.a2sds, "UNC", 0.F);
        inreal(m, io, "P1SDS", c3.p1sds, "STA", 4.F);
        inreal(m, io, "P2SDS", c3.p2sds, "STA", 4.F);
        inkeyw(m, io, "STA", "UP");
        if (keywis(m, io, "DOWN")) {
            c3.upwards = false;
        } else {
            ignore(m, io, "UP");
            c3.upwards = true;
        }
        inkeyw(m, io, "STA", "HWANG");
        if (keywis(m, io, "HWANG")) {
            c3.idrag = 4;
        } else if (keywis(m, io, "FAN")) {
            c3.idrag = 5;
        } else if (keywis(m, io, "ECMWF")) {
            c3.idrag = 6;
        }
        inkeyw(m, io, "STA", "VECTAU");
        if (keywis(m, io, "VECTAU")) {
            c3.vector_tau = true;
        } else if (keywis(m, io, "SCATAU")) {
            c3.vector_tau = false;
        }
        inkeyw(m, io, "STA", "U10P");
        if (keywis(m, io, "TRUE10")) {
            c3.true_u10 = true;
        } else if (keywis(m, io, "U10P")) {
            inreal(m, io, "WINDSCALING", c3.wndscl, "UNC", 0.F);
        }
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "DEB")) {
            inreal(m, io, "CDFAC", c3.cdfac, "REQ", 1.F);
        }
    } else {
        if (c3.iwcap == 8 || c3.iwind == 8) {
            msgerr(m, io, 1, " * We prefer that you use GEN3 BABANIN. * ");
            msgerr(m, io, 1, " * Example:                             * ");
            msgerr(m, io, 1, "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW");
        } else if (keywis(m, io, "KOM")) {
            wind_input(3);
            c3.iwcap = 1;
            inreal(m, io, "CDS2", pwcap(1), "UNC", 0.F);
            inreal(m, io, "STPM", pwcap(2), "UNC", 0.F);
        }
    }
    if (c3.iwind != 8) {
        inkeyw(m, io, "STA", "  ");
        if (keywis(m, io, "DRAG")) {
            inkeyw(m, io, "STA", "WU");
            if (keywis(m, io, "WU")) {
                c3.idrag = 1;
            } else if (keywis(m, io, "FIT")) {
                c3.idrag = 2;
            } else if (keywis(m, io, "SWELL")) {
                c3.idrag = 3;
            }
        }
    }
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "AGROW")) {
        inreal(m, io, "A", c3.pwind(31), "STA", 0.0015F);
    } else {
        if (c3.nstatm == 1 && m.swcomm2.icond == 0) {
            m.swcomm2.icond = 1;
        }
    }
    if (c3.iwind != 4) {
        // Room for U*.
        c3.justar = c3.mcmvar + 1;
        c3.mcmvar = c3.mcmvar + 1;
        c3.alocmp = true;
    }
    return Flow::kNext;
}

// GEN4: no source terms but the scattering of the QC model, for a
// computation of wave-current interaction.
Flow gen4(Reader& r) {
    auto& m = r.m;
    auto& c3 = m.swcomm3;
    c3.igen = 4;
    c3.iwind = 0;
    c3.iquad = 0;
    c3.iwcap = 0;
    c3.iqcm = 1;
    c3.pscat(1) = 1.F;
    c3.idiffr = 0;
    c3.lsetup = 0;
    c3.pnums(20) = 1.E20F;
    c3.pwtail(1) = 1.E8F;
    for (int i = 2; i <= 10; ++i) {
        c3.pwtail(i) = 0.F;
    }
    m.swcomm4.kspher = 0;
    c3.pnums(21) = 1.F;
    c3.pnums(1) = 0.01F;
    c3.pnums(2) = 0.05F;
    c3.pnums(4) = 99.F;
    return Flow::kNext;
}

// SSWELL ROGERS [cdsv] [feswell] | ARDHUIN [cdsv] | ZIEGER [b1]
Flow sswell(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    if (r.saved.swellset) {
        msgerr(m, io, 4, "swell dissipation is already set");
    }
    r.saved.swellset = true;
    inkeyw(m, io, "STA", "ARD");
    if (keywis(m, io, "ROG")) {
        c3.rogers = true;
        inreal(m, io, "CDSV", c3.cdsv, "STA", 1.2F);
        inreal(m, io, "FESWELL", c3.feswell, "REQ", 0.F);
    } else if (keywis(m, io, "ARD")) {
        c3.ardhuin = true;
        inreal(m, io, "CDSV", c3.cdsv, "STA", 1.2F);
    } else if (keywis(m, io, "ZIE")) {
        c3.zieger = true;
        inreal(m, io, "B1", c3.b1z, "STA", 0.00025F);
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// NEGATINP [rdcoef]
Flow negatinp(Reader& r) {
    inreal(r.m, r.io, "RDCOEF", r.m.swcomm3.rdcoef, "REQ", 0.F);
    return Flow::kNext;
}

// MDIA LAMBDA < [lambda] > CNL4 < [cnl4] > | CNL4_12 < [cnl4_1] [cnl4_2] >
Flow mdia(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& s4 = m.m_snl4;
    auto& rlambda = r.locals.rlambda;
    if (s4.lambda.allocated()) {
        deallocate(io, s4.lambda, 3158, "lambda");
        deallocate(io, s4.cnl4_1, 3158, "cnl4_1");
        deallocate(io, s4.cnl4_2, 3158, "cnl4_2");
    }
    allocate(io, rlambda, {1000}, 3160, "rlambda");
    inkeyw(m, io, "STA", "   ");
    if (keywis(m, io, "LAM")) {
        bool more = true;
        int ilambda = 0;
        while (more) {
            inreal(m, io, "LAMBDA", rlambda(ilambda + 1), "STA", -1.F);
            if (rlambda(ilambda + 1) < 0.F) {
                more = false;
            } else {
                ilambda = ilambda + 1;
            }
        }
        s4.mdia = ilambda;
        allocate(io, s4.lambda, {s4.mdia}, 3174, "lambda");
        for (int i = 1; i <= s4.mdia; ++i) {
            s4.lambda(i) = rlambda(i);
        }
        deallocate(io, rlambda, 3176, "rlambda");
    } else {
        wrnkey(m, io);
    }
    inkeyw(m, io, "STA", "   ");
    allocate(io, s4.cnl4_1, {s4.mdia}, 3181, "cnl4_1");
    allocate(io, s4.cnl4_2, {s4.mdia}, 3181, "cnl4_2");
    if (keywis(m, io, "CNL4_12")) {
        for (int icnl4 = 1; icnl4 <= s4.mdia; ++icnl4) {
            inreal(m, io, "CNL4_1", s4.cnl4_1(icnl4), "REQ", 0.F);
            inreal(m, io, "CNL4_2", s4.cnl4_2(icnl4), "REQ", 0.F);
        }
    } else if (keywis(m, io, "CNL4")) {
        for (int icnl4 = 1; icnl4 <= s4.mdia; ++icnl4) {
            inreal(m, io, "CNL4", s4.cnl4_1(icnl4), "REQ", 0.F);
        }
        s4.cnl4_2 = s4.cnl4_1;
    } else {
        // SWAN leaves CNL4_1 and CNL4_2 undefined; the port takes 0.
        wrnkey(m, io);
    }
    // (2.*PI)**9, which the reference computes once for both.
    const float factor = fortran::powi<9>(2.F * m.swcomm3.pi);
    for (int icnl4 = 1; icnl4 <= s4.mdia; ++icnl4) {
        s4.cnl4_1(icnl4) = s4.cnl4_1(icnl4) * factor;
    }
    for (int icnl4 = 1; icnl4 <= s4.mdia; ++icnl4) {
        s4.cnl4_2(icnl4) = s4.cnl4_2(icnl4) * factor;
    }
    return Flow::kNext;
}

// GROWTH G1|SNYDER1 ... | G2|SNYDER2 ... | G3 JANSSEN [pwtail]|YAN|KOMEN
// AGROW [a]
Flow growth(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pwind = c3.pwind;
    auto& s = r.saved;
    // CF10 to CFPM of GEN1 and GEN2.
    const auto coefficients = [&] {
        inreal(m, io, "CF10", pwind(1), "UNC", 0.F);
        inreal(m, io, "CF20", pwind(2), "UNC", 0.F);
        inreal(m, io, "CF30", pwind(3), "UNC", 0.F);
        inreal(m, io, "CF40", pwind(4), "UNC", 0.F);
        inreal(m, io, "CF50", pwind(5), "UNC", 0.F);
        inreal(m, io, "CF60", pwind(6), "UNC", 0.F);
        inreal(m, io, "CF70", pwind(7), "UNC", 0.F);
        inreal(m, io, "CF80", pwind(8), "UNC", 0.F);
        inreal(m, io, "RHOAW", pwind(9), "UNC", 0.F);
        inreal(m, io, "EDMLPM", pwind(10), "UNC", 0.F);
        inreal(m, io, "CDRAG", pwind(11), "UNC", 0.F);
        inreal(m, io, "UMIN", pwind(12), "UNC", 0.F);
        inreal(m, io, "CFPM", pwind(13), "UNC", 0.F);
    };
    inkeyw(m, io, "STA", "G3");
    if (keywis(m, io, "G1") || keywis(m, io, "SNY1")) {
        c3.igen = 1;
        s.lwindm = 1;
        c3.iquad = 0;
        coefficients();
    } else if (keywis(m, io, "G2") || keywis(m, io, "SNY2")) {
        c3.igen = 2;
        s.lwindm = 2;
        c3.iquad = 0;
        coefficients();
    } else if (keywis(m, io, "G3")) {
        c3.igen = 3;
        inkeyw(m, io, "STA", "KOM");
        if (keywis(m, io, "JANS")) {
            s.lwindm = 4;
            inreal(m, io, "PWTAIL", c3.pwtail(1), "STA", 5.F);
            if (c3.pwtail(1) <= 1.F) {
                msgerr(m, io, 3, "Incorrect PWTAIL");
            }
            c3.pwtail(3) = c3.pwtail(1) + 1.F;
        } else if (keywis(m, io, "YAN")) {
            s.lwindm = 5;
        } else {
            ignore(m, io, "KOM");
            s.lwindm = 3;
        }
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "AGROW")) {
            inreal(m, io, "A", pwind(31), "STA", 0.0015F);
        } else {
            if (c3.nstatm == 1 && m.swcomm2.icond == 0) {
                m.swcomm2.icond = 1;
            }
        }
    } else {
        wrnkey(m, io);
    }
    if (s.lwindr > 0) {
        c3.iwind = s.lwindm;
    }
    return Flow::kNext;
}

// QUADRUPL [iquad] [lambda] [cnl4] [csh1] [csh2] [csh3]
Flow quadruplets(Reader& r) {
    auto& c3 = r.m.swcomm3;
    inintg(r.m, r.io, "IQUAD", c3.iquad, "UNC", 0);
    inreal(r.m, r.io, "LAMBDA", c3.pquad(1), "UNC", 0.0F);
    inreal(r.m, r.io, "CNL4", c3.pquad(2), "UNC", 0.0F);
    inreal(r.m, r.io, "CSH1", c3.pquad(3), "UNC", 0.0F);
    inreal(r.m, r.io, "CSH2", c3.pquad(4), "UNC", 0.0F);
    inreal(r.m, r.io, "CSH3", c3.pquad(5), "UNC", 0.0F);
    return Flow::kNext;
}

// The parameters of the triad formulation ITRIAD, by number.
void triad_parameters(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& ptriad = c3.ptriad;
    if (c3.itriad == 1) {
        inreal(m, io, "TRFAC", ptriad(1), "STA", 1.0F);
        inreal(m, io, "CUTFR", ptriad(2), "STA", -1.F);
        inreal(m, io, "DINT", ptriad(8), "STA", 60.0F);
    } else if (c3.itriad == 2) {
        inreal(m, io, "TRFAC", ptriad(1), "STA", 0.90F);
        inreal(m, io, "A", ptriad(6), "STA", 0.95F);
        inreal(m, io, "B", ptriad(7), "STA", 0.0F);
        inreal(m, io, "DINT", ptriad(8), "STA", -1.F);
    } else if (c3.itriad == 3) {
        inreal(m, io, "TRFAC", ptriad(1), "STA", 1.F);
        inreal(m, io, "DINT", ptriad(8), "STA", -1.F);
    } else if (c3.itriad == 5) {
        inreal(m, io, "TRFAC", ptriad(1), "STA", 4.4F);
        inreal(m, io, "P", ptriad(2), "STA", 4.F / 3.F);
    } else if (c3.itriad == 11) {
        inreal(m, io, "TRFAC", ptriad(1), "STA", 0.05F);
        inreal(m, io, "CUTFR", ptriad(2), "STA", 2.5F);
        ptriad(8) = 0.F;
    }
}

// TRIAD LTA|DCTA|SPB|FTIM ... | [itriad] ... [urcrit] [urslim] [ic]
// COLL|NONC BIPHASE ELDEBERKY|SAPR|DEWIT ... TRANSFER FG|MS|BR|QU
Flow triads(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& ptriad = c3.ptriad;
    c3.itriad = 5;
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "LTA")) {
        c3.itriad = 1;
        triad_parameters(r);
    } else if (keywis(m, io, "DCTA")) {
        c3.itriad = 5;
        triad_parameters(r);
    } else if (keywis(m, io, "SPB")) {
        c3.itriad = 2;
        triad_parameters(r);
    } else if (keywis(m, io, "FTIM")) {
        c3.itriad = 3;
        triad_parameters(r);
    } else {
        // The older form, by number.
        inintg(m, io, "ITRIAD", c3.itriad, "STA", 5);
        triad_parameters(r);
        inreal(m, io, "URCRIT", ptriad(4), "STA", 0.63F);
        inreal(m, io, "URSLIM", ptriad(5), "STA", 0.1F);
        inreal(m, io, "IC", ptriad(10), "STA", -1.F);
    }
    inkeyw(m, io, "STA", "COLL");
    if (keywis(m, io, "NONC")) {
        m.m_snl3.tcoll = false;
    } else {
        ignore(m, io, "COLL");
        m.m_snl3.tcoll = true;
    }
    if (c3.itriad != 5) {
        m.m_snl3.tcoll = true;
    }
    // The biphase.
    c3.ibiph = 1;
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "BIPH")) {
        inkeyw(m, io, "STA", "ELD");
        if (keywis(m, io, "SAPR")) {
            c3.ibiph = 2;
            inreal(m, io, "A", ptriad(9), "STA", 1.0F);
            if (!(ptriad(9) != 0.F)) {
                msgerr(m, io, 2, "[A] should not be set to zero");
            }
        } else if (keywis(m, io, "WIT") || keywis(m, io, "DEWIT")) {
            c3.ibiph = 3;
            inreal(m, io, "LPAR", ptriad(9), "STA", 0.F);
            if (m.swcomm2.optg == 5 && ptriad(9) != 0.F) {
                msgerr(m, io, 2, " filtered De Wit biphase not supported in unstructured grid");
                ptriad(9) = 0.F;
            }
        } else {
            ignore(m, io, "ELD");
            c3.ibiph = 1;
            inreal(m, io, "URCRIT", ptriad(4), "STA", 0.63F);
        }
    }
    // The transfer of energy between the triads' components.
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "TRA") || keywis(m, io, "IC")) {
        inkeyw(m, io, "STA", "QU");
        if (keywis(m, io, "FG")) {
            ptriad(10) = 1.F;
        } else if (keywis(m, io, "MS")) {
            ptriad(10) = 2.F;
        } else if (keywis(m, io, "BR")) {
            ptriad(10) = 3.F;
        } else {
            ignore(m, io, "QU");
            ptriad(10) = 4.F;
        }
    }
    return Flow::kNext;
}

// BRAGG [ibrag] [nreg] [cutoff] FT | FILE 'fname' [idla] [mkx] [mky] [dkx]
// [dky]
Flow bragg(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& b = m.swanbraggscat;
    auto& l = r.locals;
    auto& filenm = m.ocpcomm2.filenm;
    inintg(m, io, "IBRAG", c3.ibrag, "STA", 1);
    inintg(m, io, "NREG", l.nregb, "UNC", 0);
    if (l.nregb < 1) {
        l.nregb = 1;
    }
    c3.pbrag(1) = static_cast<float>(l.nregb);
    inreal(m, io, "CUTOFF", c3.pbrag(2), "STA", 5.F);
    inkeyw(m, io, "STA", "FT");
    bool filb = false;
    int ndsd = 0;
    if (keywis(m, io, "FILE")) {
        // The bottom spectrum from a file.
        filb = true;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        ndsd = 0;
        r.saved.iostat = 0;
        for_(m, io, ndsd, filenm, "OF", r.saved.iostat);
        if (stpnow(m, io)) {
            return Flow::kReturn;
        }
        inkeyw(m, io, "STA", " ");
        inintg(m, io, "IDLA", l.idla, "UNC", 1);
        inintg(m, io, "MKX", b.mkbx, "REQ", 0);
        inintg(m, io, "MKY", b.mkby, "STA", b.mkbx);
        inreal(m, io, "DKX", b.dkbx, "REQ", 0.F);
        inreal(m, io, "DKY", b.dkby, "STA", b.dkbx);
    } else {
        // The bottom spectrum from a Fourier transform of the bottom.
        ignore(m, io, "FT");
        filb = false;
        b.mkbx = l.nregb;
        b.mkby = l.nregb;
    }
    if (filb) {
        b.mkbx = b.mkbx + 1;
        b.mkby = b.mkby + 1;
        if (!b.botspc.allocated()) {
            b.botspc.allocate({b.mkbx, b.mkby});
        }
        // READ (NDSD,*,END=950,ERR=910): IOSTAT < 0 at the end of the file
        // and > 0 after an error.
        constexpr fortran::Handles handles{.end = true, .error = true};
        int iostat = 0;
        const auto row = [&](int jk) {
            fortran::Transfer read = io.read(ndsd, "*", handles);
            for (int ik = 1; ik <= b.mkbx; ++ik) {
                read >> b.botspc(ik, jk);
            }
            return read.finish();
        };
        const auto column = [&](int ik) {
            fortran::Transfer read = io.read(ndsd, "*", handles);
            for (int jk = 1; jk <= b.mkby; ++jk) {
                read >> b.botspc(ik, jk);
            }
            return read.finish();
        };
        switch (l.idla) {
            case 1:
                for (int jk = b.mkby; jk >= 1 && iostat == 0; --jk) {
                    iostat = row(jk);
                }
                break;
            case 2: {
                fortran::Transfer read = io.read(ndsd, "*", handles);
                for (int jk = b.mkby; jk >= 1; --jk) {
                    for (int ik = 1; ik <= b.mkbx; ++ik) {
                        read >> b.botspc(ik, jk);
                    }
                }
                iostat = read.finish();
                break;
            }
            case 3:
                for (int jk = 1; jk <= b.mkby && iostat == 0; ++jk) {
                    iostat = row(jk);
                }
                break;
            case 4: {
                fortran::Transfer read = io.read(ndsd, "*", handles);
                for (int jk = 1; jk <= b.mkby; ++jk) {
                    for (int ik = 1; ik <= b.mkbx; ++ik) {
                        read >> b.botspc(ik, jk);
                    }
                }
                iostat = read.finish();
                break;
            }
            case 5:
                for (int ik = 1; ik <= b.mkbx && iostat == 0; ++ik) {
                    iostat = column(ik);
                }
                break;
            case 6: {
                fortran::Transfer read = io.read(ndsd, "*", handles);
                for (int ik = 1; ik <= b.mkbx; ++ik) {
                    for (int jk = 1; jk <= b.mkby; ++jk) {
                        read >> b.botspc(ik, jk);
                    }
                }
                iostat = read.finish();
                break;
            }
            default:
                break;
        }
        if (iostat != 0) {
            const fortran::Inquiry inquiry = io.inquire_unit(ndsd);
            if (inquiry.named) {
                filenm = inquiry.name;
            }
            if (iostat > 0) {
                msgerr(
                    m, io, 4,
                    "error reading data from bottom spectrum file " + std::string(filenm.view()));
            } else {
                msgerr(
                    m, io, 4,
                    "unexpected end of file in bottom spectrum file " + std::string(filenm.view()));
            }
            return Flow::kReturn;
        }
        io.close(ndsd);
        // The variance of the bottom.
        float varb = 0.F;
        for (int jk = 1; jk <= b.mkby; ++jk) {
            for (int ik = 1; ik <= b.mkbx; ++ik) {
                varb = varb + b.botspc(ik, jk) * b.dkbx * b.dkby;
            }
        }
        io.write(m.ocpcomm4.printf, "(A,(F12.5))") << " bottom variance = " << varb;
    }
    return Flow::kNext;
}

// SCATTERING [iqcm] GRID RFAC [rfac] | GRID K|WNUM [kxlow] [kylow] [kxlen]
// [kylen] [mkxc] [mkyc] TRUNC [alpha] [qmax]
Flow scattering(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    auto& pscat = c3.pscat;
    inintg(m, io, "IQCM", c3.iqcm, "STA", 1);
    inkeyw(m, io, "STA", "  ");
    if (keywis(m, io, "GRI")) {
        inkeyw(m, io, "STA", "WID");
        if (keywis(m, io, "K") || keywis(m, io, "WNUM")) {
            inreal(m, io, "KXLOW", pscat(3), "REQ", 0.F);
            inreal(m, io, "KYLOW", pscat(4), "REQ", 0.F);
            inreal(m, io, "KXLEN", pscat(5), "REQ", 0.F);
            inreal(m, io, "KYLEN", pscat(6), "REQ", 0.F);
            inintg(m, io, "MKXC", m.swanqcm.mkxc, "STA", -1);
            inintg(m, io, "MKYC", m.swanqcm.mkyc, "STA", -1);
        } else {
            ignore(m, io, "WID");
            inreal(m, io, "RFAC", pscat(7), "STA", 1.F);
            if (pscat(7) < 1.F) {
                msgerr(m, io, 3, "[rfac] must be larger or equal 1");
            }
        }
    }
    inkeyw(m, io, "STA", "TRU");
    if (keywis(m, io, "TRU")) {
        inreal(m, io, "ALPHA", pscat(1), "STA", 1.F);
        const bool chgalf = m.ocpcomm1.chgval;
        inreal(m, io, "QMAX ", pscat(2), "UNC", 0.F);
        if (m.ocpcomm1.chgval && !chgalf) {
            pscat(1) = 99999.F;
        }
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// OFF REFRAC|FSHIFT|BREAKING|WCAPPING|QUADRUPL|WINDGROWTH|BNDCHK|RESCALE|
// SOURCES
Flow off(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    auto& c3 = m.swcomm3;
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "REF")) {
        c3.irefr = 0;
    } else if (keywis(m, io, "FSH")) {
        c3.itfre = 0;
    } else if (keywis(m, io, "BRE")) {
        c3.isurf = 0;
    } else if (keywis(m, io, "WCAP")) {
        c3.iwcap = 0;
    } else if (keywis(m, io, "QUAD")) {
        c3.iquad = 0;
    } else if (keywis(m, io, "WINDG")) {
        c3.iwind = 0;
    } else if (keywis(m, io, "BNDCHK")) {
        c3.bndchk = false;
    } else if (keywis(m, io, "RESCALE")) {
        c3.brescl = false;
    } else if (keywis(m, io, "SOURCES")) {
        c3.offsrc = true;
        c3.iwind = 0;
        c3.iquad = 0;
        c3.iwcap = 0;
        c3.isurf = 0;
        c3.itriad = 0;
        c3.ibot = 0;
    } else {
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// The output commands, which SPROUT reads; any other keyword is wrong.
Flow output(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    if (m.ocpcomm1.keywrd == "    ") {
        return Flow::kNext;
    }
    bool found = false;
    sprout(m, io, found, m.m_genarr.depth.data(), m.m_genarr.wlevl.data());
    if (stpnow(m, io)) {
        return Flow::kReturn;
    }
    if (!found) {
        m.ocpcomm4.leverr = std::max(m.ocpcomm4.leverr, 3);
        wrnkey(m, io);
    }
    return Flow::kNext;
}

// One command: the handler of the first keyword that the command's keyword
// matches, in SWAN's order, which decides the abbreviations.
Flow command(Reader& r) {
    auto& m = r.m;
    auto& io = r.io;
    const auto is = [&](std::string_view keyword) { return keywis(m, io, keyword); };
    if (is("STOP")) {
        return stop(r);
    }
    if (is("PROJ")) {
        return project(r);
    }
    if (is("INCL")) {
        return include(r);
    }
    if (is("POOL")) {
        msgerr(m, io, 1, "Keyword POOL is not relevant anymore!");
        return Flow::kNext;
    }
    if (is("TEST")) {
        return test(r);
    }
    if (is("INTE")) {
        inintg(m, io, "INTES", m.swcomm4.intes, "STA", 30);
        return Flow::kNext;
    }
    if (is("COTE")) {
        inintg(m, io, "COTES", m.swcomm4.icotes, "STA", 30);
        return Flow::kNext;
    }
    if (is("OUTE")) {
        inintg(m, io, "ITEST", m.swcomm4.ioutes, "STA", 30);
        return Flow::kNext;
    }
    if (is("OUTP")) {
        return output_options(r);
    }
    if (is("BOT")) {
        msgerr(m, io, 2, "command BOTTOM is replaced by INP BOT");
        return Flow::kNext;
    }
    if (is("MODE")) {
        return mode(r);
    }
    if (is("PROP")) {
        return propagation(r);
    }
    if (is("COORD")) {
        return coordinates(r);
    }
    if (is("COMP")) {
        return compute(r);
    }
    if (is("OBST")) {
        return obstacle(r);
    }
    if (is("INIT")) {
        return initial(r);
    }
    if (is("REST") || is("BACK") || is("HOTF") || is("SAVE")) {
        return hotfile(r);
    }
    if (is("INP")) {
        return input_grid(r);
    }
    if (is("READ")) {
        return read_input(r);
    }
    if (is("CGRID") || is("GRID")) {
        return cgrid(r);
    }
    if (is("BOU")) {
        return boundary(r);
    }
    if (is("LIM")) {
        return limiter(r);
    }
    if (is("NUM")) {
        return numeric(r);
    }
    if (is("SETUP")) {
        return setup(r);
    }
    if (is("DIFFR")) {
        return diffraction(r);
    }
    if (is("SURFB")) {
        return surfbeat(r);
    }
    if (is("SET")) {
        return set(r);
    }
    if (is("QUANT")) {
        return quantity(r);
    }
    if (is("CICE")) {
        return cice(r);
    }
    if (is("BRE")) {
        return breaking(r);
    }
    if (is("WCAP")) {
        return whitecapping(r);
    }
    if (is("FRIC")) {
        return friction(r);
    }
    if (is("MUD")) {
        return mud(r);
    }
    if (is("IC4M2")) {
        return ic4m2(r);
    }
    if (is("ICE")) {
        return ice(r);
    }
    if (is("SICE")) {
        return sice(r);
    }
    if (is("VEGE")) {
        return vegetation(r);
    }
    if (is("TURB")) {
        return turbulence(r);
    }
    if (is("WIND")) {
        return wind(r);
    }
    if (is("GEN1")) {
        return gen1(r);
    }
    if (is("GEN2")) {
        return gen2(r);
    }
    if (is("GEN3")) {
        return gen3(r);
    }
    if (is("GEN4")) {
        return gen4(r);
    }
    if (is("SSWELL")) {
        return sswell(r);
    }
    if (is("NEG")) {
        return negatinp(r);
    }
    if (is("MDIA")) {
        return mdia(r);
    }
    if (is("GROWTH") || is("PARW")) {
        return growth(r);
    }
    if (is("QUAD")) {
        return quadruplets(r);
    }
    if (is("TRI") || is("NL3")) {
        return triads(r);
    }
    if (is("BRAG")) {
        return bragg(r);
    }
    if (is("SCAT") || is("QC")) {
        return scattering(r);
    }
    if (is("OFF")) {
        return off(r);
    }
    return output(r);
}

}  // namespace

void swread(model::Modules& m, fortran::Io& io, std::span<char> comput) {
    static Saved saved;
    static int ient = 0;
    strace(m, io, ient, "SWREAD");
    Locals locals;
    Reader r{m, io, comput, saved, locals};
    auto& c1 = m.ocpcomm1;
    auto& c4 = m.ocpcomm4;
    for (;;) {
        nwline(m, io);  // 100
        if (c1.eltype == "EOF") {
            // The end of an included file: back to the file that included it.
            io.close(saved.incnum(saved.inclev));
            saved.inclev = saved.inclev - 1;
            if (saved.inclev == 0) {
                msgerr(m, io, 4, " unexpected end of command input");
                return;
            }
            c1.eltype = "USED";
            c4.inputf = saved.incnum(saved.inclev);
        }
        if (c4.itest >= 200) {
            io.write(c4.prtest, "*") << " BNAUT NA LABEL 100 IN SWREAD =" << m.swcomm3.bnaut;
        }
        inkeyw(m, io, "REQ", " ");
        if (command(r) == Flow::kReturn) {
            return;
        }
    }
}

}  // namespace barracuda::swan
