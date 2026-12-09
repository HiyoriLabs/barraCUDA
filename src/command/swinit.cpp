// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "command/swinit.hpp"

#include <cmath>
#include <string_view>

#include "command/bugfix.hpp"
#include "command/ocpini.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// Names, units and physical parameters.
void set_names_and_physical_parameters(model::Modules& m) {
    const auto& c1 = m.ocpcomm1;
    auto& c2 = m.ocpcomm2;
    auto& s1 = m.swcomm1;
    auto& s3 = m.swcomm3;
    auto& s4 = m.swcomm4;
    c2.projid = "SWAN";
    c2.projnr = c1.blank;
    c2.projt1 = c1.blank;
    c2.projt2 = c1.blank;
    c2.projt3 = c1.blank;
    s1.fnest = c1.blank;
    s1.fbcr = c1.blank;
    s1.fbcl = c1.blank;
    s1.uh = "m";
    s1.uv = "m/s";
    s1.ut = "sec";
    s1.ul = "m";
    s1.uet = "m3/s";
    s1.udi = "degr";
    s1.ust = "m2/s2";
    s1.uf = "N/m2";
    s1.up = "W/m";
    s1.uap = "W/m2";
    s1.udl = "m2/s";
    s3.grav = 9.81F;
    s3.wlev = 0.F;
    s3.castd = 0.F;
    s3.cdcap = 99999.F;
    s3.uscap = 99999.F;
    s3.pi = 4.F * math::atan(1.F);
    s3.pi2 = 2.F * s3.pi;
    s4.undflw = 1.E-15F;
    s3.dnorth = 90.F;
    s3.degrad = s3.pi / 180.F;
    s3.rho = 1025.F;
    s3.pwtail(1) = 4.F;
    s3.pwtail(2) = 2.5F;
    s3.pwtail(3) = s3.pwtail(1) + 1.F;
    s3.pwtail(4) = 3.F;
}

// Grid point counts, time, boundary conditions, and the input and
// computational grids.
void set_grids(model::Modules& m) {
    auto& s1 = m.swcomm1;
    auto& s2 = m.swcomm2;
    auto& s3 = m.swcomm3;
    auto& tc = m.timecomm;
    auto& bnd = m.m_bndspec;
    auto& par = m.m_parall;
    auto& gd = m.swangriddata;
    s3.mcgrd = 1;
    par.mcgrdgl = 1;
    s3.ngrbnd = 0;
    par.ngrbgl = 0;
    gd.nverts = 0;
    gd.ncells = 0;
    gd.nfaces = 0;
    tc.timco = static_cast<double>(-1.E10F);
    s1.chtime = "    ";
    s2.nbfils = 0;
    s2.nbspec = 0;
    s2.nbgrpt = 0;
    par.nbggl = 0;
    s3.fshape = 2;
    s3.dshape = 2;
    s3.pshape(1) = 3.3F;
    s3.pshape(2) = 0.1F;
    bnd.alobnd = false;
    for (int igrid = 1; igrid <= model::Swcomm2::numgrd; ++igrid) {
        s2.xpg(igrid) = 0.F;
        s2.ypg(igrid) = 0.F;
        s2.alpg(igrid) = 0.F;
        s2.cospg(igrid) = 1.F;
        s2.sinpg(igrid) = 0.F;
        s2.dxg(igrid) = 0.F;
        s2.dyg(igrid) = 0.F;
        s2.mxg(igrid) = 0;
        s2.myg(igrid) = 0;
        s2.leds(igrid) = 0;
        s2.stagx(igrid) = 0.F;
        s2.stagy(igrid) = 0.F;
        s2.excfld(igrid) = -1.E20F;
        s2.ifldyn(igrid) = 0;
        s2.ifltim(igrid) = static_cast<double>(-1.E20F);
    }
    s2.optg = 1;
    s3.mxc = 0;
    s3.myc = 0;
    par.mxcgl = 0;
    par.mycgl = 0;
    par.mxf = 1;
    par.mxl = 0;
    par.myf = 1;
    par.myl = 0;
    s3.msc = 0;
    s3.mdc = 0;
    s3.mtc = 1;
    s3.icomp = 1;
    s3.alpc = 0.F;
    s3.fulcir = true;
    s3.spdir1 = 0.F;
    gd.excmark = 999;
    gd.asort = -999.F;
    gd.usort = -999.F;
    gd.nsweep = -999;
    s2.ccurv = false;
    s3.icmax = 5;
}

// Numerical scheme, iteration counts, physics switches and the MDIA
// defaults.
void set_numerical_scheme(model::Modules& m) {
    auto& s1 = m.swcomm1;
    auto& s2 = m.swcomm2;
    auto& s3 = m.swcomm3;
    auto& od = m.outp_data;
    auto& snl4 = m.m_snl4;
    auto& bnd = m.m_bndspec;
    s3.ncor = 1;
    s3.nstatm = -1;
    s3.nstatc = -1;
    s3.ncompt = 0;
    s3.mxitst = 50;
    s3.mxitns = 1;
    s3.itermx = s3.mxitst;
    s3.icur = 0;
    s3.idif = 0;
    s3.iinc = 0;
    s3.irefr = 1;
    s3.itfre = 1;
    s3.iwind = 0;
    s3.idrag = 1;
    s3.igen = 3;
    s3.iquad = 2;
    s3.iwcap = 7;
    s3.isurf = 1;
    s3.ibot = 0;
    s3.itriad = 0;
    s3.ibiph = 0;
    s3.imud = 0;
    s3.iveg = 0;
    s3.iturbv = 0;
    s3.iice = 0;
    s3.icewind = 0.F;
    s3.ibrag = 0;
    s3.iqcm = 0;
    s2.varwi = false;
    s2.varfr = false;
    s2.varwlv = false;
    s2.varast = false;
    s2.varmud = false;
    s2.varaice = false;
    s2.varhice = false;
    s2.varnpl = false;
    s2.vartur = false;
    s2.varhss = false;
    s2.vartss = false;
    s2.vardss = false;
    s3.u10 = 0.F;
    s3.wdip = 0.F;
    s1.inrhog = 0;
    s3.depmin = 0.05F;
    s3.sy0 = 3.3F;
    s3.sigmag = 0.1F;
    s2.xoffs = 0.F;
    s2.yoffs = 0.F;
    s2.lxoffs = false;
    s2.dyndep = false;
    s2.lwdate = 0;
    // MXOUTAR = 0 sets a local variable that SWINIT never reads.
    bnd.fbs.front().nbs = -999;
    od.lops = false;
    od.lorq = false;
    snl4.mdia = 6;
    // SWAN calls SWINIT once, before anything allocates these arrays.
    snl4.lambda.allocate({snl4.mdia});
    snl4.cnl4_1.allocate({snl4.mdia});
    snl4.cnl4_2.allocate({snl4.mdia});
    snl4.lambda(1) = 0.08F;
    snl4.lambda(2) = 0.09F;
    snl4.lambda(3) = 0.11F;
    snl4.lambda(4) = 0.15F;
    snl4.lambda(5) = 0.16F;
    snl4.lambda(6) = 0.29F;
    snl4.cnl4_1(1) = 8.77F;
    snl4.cnl4_1(2) = -13.82F;
    snl4.cnl4_1(3) = 10.02F;
    snl4.cnl4_1(4) = -15.92F;
    snl4.cnl4_1(5) = 14.41F;
    snl4.cnl4_1(6) = 0.65F;
    for (int i = 1; i <= 6; ++i) {
        snl4.cnl4_2(i) = snl4.cnl4_1(i);
    }
    // (2.*PI)**9. SWAN sets PI from a constant above, with no call between,
    // so GCC folds this power at compile time in extended precision and
    // rounds it once to REAL; REAL multiplications would differ by an ulp.
    // In double, (2*PI)**2 is exact and the rest is far from a rounding tie.
    const double two_pi = 2.0 * static_cast<double>(s3.pi);
    const double two_pi_4 = (two_pi * two_pi) * (two_pi * two_pi);
    const auto factor = static_cast<float>(two_pi_4 * two_pi_4 * two_pi);
    for (int i = 1; i <= 6; ++i) {
        snl4.cnl4_1(i) = snl4.cnl4_1(i) * factor;
    }
    for (int i = 1; i <= 6; ++i) {
        snl4.cnl4_2(i) = snl4.cnl4_2(i) * factor;
    }
}

// Initial conditions, propagation, setup and surf breaking.
void set_initial_conditions(model::Modules& m) {
    auto& s2 = m.swcomm2;
    auto& s3 = m.swcomm3;
    auto& s4 = m.swcomm4;
    auto& iem = m.swaniem;
    s2.icond = 0;
    s3.bnaut = false;
    s3.bndchk = true;
    s3.brescl = true;
    s3.oned = false;
    s3.acupda = true;
    s3.offsrc = false;
    s3.ladds = false;
    s3.lspnar = false;
    s3.hsrerr = 0.1F;
    s4.proj_method = 0;
    s4.propss = 2;
    s4.propsn = 3;
    s4.propsc = 1;
    s4.propsl = 1;
    s4.propfl = 0;
    s4.wavage = 0.F;
    s4.kspher = 0;
    s4.kreptx = 0;
    s4.rearth = 2.E7F / s3.pi;
    s4.lendeg = 2.E7F / 180.F;
    s3.lsetup = 0;
    s3.csetup = true;
    s3.psetup(1) = 0.0F;
    s3.psetup(2) = 0.0F;
    s3.ifrsrf = 0;
    s3.idisrf = 0;
    s3.lsrfb = false;
    iem.sflog = false;
}

// PNUMS: accuracy, diffusion, solver and limiter parameters.
void set_numerical_parameters(model::Modules& m) {
    auto& s3 = m.swcomm3;
    s3.pnums(1) = 0.01F;
    s3.pnums(2) = -1.F;
    s3.pnums(3) = 1000.F;
    s3.pnums(4) = 99.50F;
    s3.pnums(6) = 0.5F;
    s3.pnums(7) = 0.5F;
    s3.pnums(8) = -999.F;
    s3.pnums(9) = 0.01F;
    s3.pnums(12) = 1.E-4F;
    s3.pnums(13) = 0.F;
    s3.pnums(14) = 20.F;
    s3.pnums(23) = 1.E-6F;
    s3.pnums(24) = 0.F;
    s3.pnums(25) = 1000.F;
    s3.pnums(20) = 0.1F;
    s3.pnums(28) = 1.F;
    s3.pnums(5) = 0.F;
    s3.pnums(15) = 0.005F;
    s3.pnums(16) = 1000.F;
    s3.pnums(17) = -999.F;
    s3.pnums(18) = 0.8F;
    s3.pnums(19) = 0.5F * std::sqrt(2.F);
    s3.pnums(21) = 1.F;
    s3.pnums(30) = 0.00F;
    s3.pnums(26) = 0.2F;
    s3.pnums(27) = 2.0F;
    s3.pnums(29) = 0.0F;
    s3.pnums(32) = 1.F;
    s3.pnums(33) = 0.0F;
    s3.pnums(34) = 0.9F;
    s3.pnums(35) = 0.0F;
    s3.pnums(36) = 0.9F;
    s3.pnums(37) = 95.F;
}

// Coefficients of the source terms and of diffraction.
void set_source_term_coefficients(model::Modules& m) {
    auto& s3 = m.swcomm3;
    auto& qcm = m.swanqcm;
    s3.pwcap(1) = 2.36E-5F;
    s3.pwcap(2) = 3.02E-3F;
    s3.pwcap(9) = 2.F;
    s3.pwcap(10) = 1.F;
    s3.pwcap(11) = 1.F;
    s3.pwcap(3) = 4.5F;
    s3.pwcap(4) = 0.5F;
    s3.pwcap(5) = 1.F;
    s3.pwcap(6) = 0.88F;
    s3.pwcap(7) = 1.F;
    s3.pwcap(8) = 0.75F;
    s3.pwcap(12) = 1.75E-3F;
    s3.iwccur = 0;
    s3.pwcap(14) = 0.8F;
    s3.a1sds = 2.8E-6F;
    s3.a2sds = 3.5E-5F;
    s3.p1sds = 4.F;
    s3.p2sds = 4.F;
    s3.upwards = true;
    s3.feswell = 0.F;
    s3.cdsv = 1.2F;
    s3.rdcoef = 0.F;
    s3.wndscl = 32.F;
    s3.cdfac = 1.F;
    s3.b1z = 0.00025F;
    s3.rogers = false;
    s3.ardhuin = true;
    s3.zieger = false;
    s3.fpi = 1.F;
    s3.pbot(1) = 0.0F;
    s3.pbot(2) = 0.015F;
    s3.pbot(3) = 0.038F;
    s3.pbot(4) = -0.08F;
    s3.pbot(5) = 0.05F;
    s3.pbot(6) = 2.65F;
    s3.pbot(7) = 0.0001F;
    s3.psurf(1) = 1.0F;
    s3.psurf(2) = 0.73F;
    s3.pmud(1) = 0.F;
    s3.pmud(2) = 1300.F;
    s3.pmud(3) = 0.0076F;
    s3.pmud(4) = s3.rho;
    s3.pmud(5) = 1.3E-6F;
    s3.pbrag.fill(0.F);
    s3.pbrag(2) = 5.F;
    s3.pscat.fill(0.F);
    s3.pscat(1) = 1.F;
    s3.pscat(2) = 99999.F;
    s3.pscat(7) = 1.F;
    qcm.ncoz = 0;
    qcm.lenwft = 0;
    qcm.lensav = 0;
    qcm.mkxc = -1;
    qcm.mkyc = -1;
    s3.psice.fill(0.F);
    s3.pice.fill(0.F);
    s3.ptriad(1) = 1.0F;
    s3.ptriad(2) = 2.5F;
    s3.ptriad(3) = 10.F;
    s3.ptriad(4) = 0.63F;
    s3.ptriad(5) = 0.1F;
    s3.ptriad(6) = 0.95F;
    s3.ptriad(7) = 0.F;
    s3.ptriad(8) = 60.F;
    s3.ptriad(10) = -1.F;
    s3.pquad(1) = 0.25F;
    s3.pquad(2) = 3.E7F;
    s3.pquad(3) = 5.5F;
    s3.pquad(4) = 0.833F;
    s3.pquad(5) = -1.25F;
    s3.pwind(1) = 188.0F;
    s3.pwind(2) = 0.59F;
    s3.pwind(3) = 0.12F;
    s3.pwind(4) = 250.0F;
    s3.pwind(5) = 0.0023F;
    s3.pwind(6) = -0.223F;
    s3.pwind(7) = 0.F;
    s3.pwind(8) = -0.56F;
    s3.pwind(10) = 0.0036F;
    s3.pwind(11) = 0.00123F;
    s3.pwind(12) = 1.0F;
    s3.pwind(13) = 0.13F;
    s3.pwind(14) = 0.01F;
    s3.pwind(15) = 0.41F;
    s3.pwind(16) = 1.28F;
    s3.pwind(17) = s3.rho;
    s3.pwind(9) = s3.pwind(16) / s3.rho;
    s3.pwind(31) = 0.F;
    s3.vector_tau = true;
    s3.true_u10 = false;
    s3.idiffr = 0;
    s3.pdiffr.fill(0.F);
}

// Pointers into COMPDA and into the source-term plot arrays.
void set_compda_pointers(model::Modules& m) {
    auto& s3 = m.swcomm3;
    s3.jdiss = 2;
    s3.jubot = 3;
    s3.jqb = 4;
    s3.jstp = 5;
    s3.jdhs = 6;
    s3.jdp1 = 7;
    s3.jdp2 = 8;
    s3.jvx1 = 9;
    s3.jvy1 = 10;
    s3.jvx2 = 11;
    s3.jvy2 = 12;
    s3.jvx3 = 13;
    s3.jvy3 = 14;
    s3.jdp3 = 15;
    s3.jwx2 = 16;
    s3.jwy2 = 17;
    s3.jwx3 = 18;
    s3.jwy3 = 19;
    s3.jdtm = 20;
    s3.jleak = 21;
    s3.jwlv1 = 22;
    s3.jwlv3 = 23;
    s3.jwlv2 = 24;
    s3.jhsibc = 25;
    s3.jhs = 26;
    s3.jursel = 27;
    s3.jbotlv = 28;
    s3.jbiph = 29;
    s3.mcmvar = 29;
    s3.jfrc2 = 1;
    s3.jfrc3 = 1;
    s3.justar = 1;
    s3.jzel = 1;
    s3.jtauw = 1;
    s3.jcdrag = 1;
    s3.jastd2 = 1;
    s3.jastd3 = 1;
    s3.jmudl1 = 1;
    s3.jmudl2 = 1;
    s3.jmudl3 = 1;
    s3.jnpla2 = 1;
    s3.jnpla3 = 1;
    s3.jturb2 = 1;
    s3.jturb3 = 1;
    s3.jgamma = 1;
    s3.jaice2 = 1;
    s3.jaice3 = 1;
    s3.jhice2 = 1;
    s3.jhice3 = 1;
    s3.jsetup = 1;
    s3.jdpsav = 1;
    s3.jhss2 = 1;
    s3.jhss3 = 1;
    s3.jtss2 = 1;
    s3.jtss3 = 1;
    s3.jdss2 = 1;
    s3.jdss3 = 1;
    s3.jpbot = 1;
    s3.jdsxb = 1;
    s3.jdsxs = 1;
    s3.jdsxw = 1;
    s3.jdsxm = 1;
    s3.jdsxv = 1;
    s3.jdsxt = 1;
    s3.jdsxi = 1;
    s3.jdsxl = 1;
    s3.jgenr = 1;
    s3.jgsxw = 1;
    s3.jreds = 1;
    s3.jrsxq = 1;
    s3.jrsxt = 1;
    s3.jrsxb = 1;
    s3.jrsxc = 1;
    s3.jtran = 1;
    s3.jtsxg = 1;
    s3.jtsxt = 1;
    s3.jtsxs = 1;
    s3.jrads = 1;
    s3.jpwnds = 1;
    s3.jpwndd = 2;
    s3.jpwcap = 3;
    s3.jpbtfr = 4;
    s3.jpwbrk = 5;
    s3.jp4s = 6;
    s3.jp4d = 7;
    s3.jptri = 8;
    s3.jpvegt = 9;
    s3.jpturb = 10;
    s3.jpmud = 11;
    s3.jpice = 13;
    s3.jpbrag = 14;
    s3.jpqcs = 15;
    s3.mtsvar = 15;
    s3.jpswel = 1;
}

// Test output control, obstacles and output.
void set_test_and_output_control(model::Modules& m) {
    auto& c4 = m.ocpcomm4;
    auto& s1 = m.swcomm1;
    auto& s3 = m.swcomm3;
    auto& s4 = m.swcomm4;
    auto& od = m.outp_data;
    c4.itest = 1;
    s4.intes = 0;
    s4.icotes = 0;
    s4.ioutes = 0;
    c4.ltrace = false;
    s4.testfl = false;
    s4.nptst = 0;
    s4.nptsta = 1;
    s4.lxdmp = -1;
    s4.lydmp = 0;
    s4.negmes = 0;
    s4.maxmes = 200;
    s4.ifpar = 0;
    s4.ifs1d = 0;
    s4.ifs2d = 0;
    s3.numobs = 0;
    s1.iubotr = 0;
    od.nreoq = 0;
    od.upvdf.fill(0);
}

// Properties of the output quantities.
void set_output_quantities(model::Modules& m) {
    auto& s1 = m.swcomm1;
    for (int ivt = 1; ivt <= model::Swcomm1::nmovar; ++ivt) {
        s1.ovkeyw(ivt) = "XXXX";
    }
    // One call per IVTYPE block of SWINIT. Assignment truncates a keyword or
    // long name that is longer than its variable, as in Fortran.
    const auto quantity = [&s1](int ivtype, std::string_view keyw, std::string_view snam,
                                std::string_view lnam, std::string_view unit, int svty, float llim,
                                float ulim, float lexp, float hexp, float excv) {
        s1.ovkeyw(ivtype) = keyw;
        s1.ovsnam(ivtype) = snam;
        s1.ovlnam(ivtype) = lnam;
        s1.ovunit(ivtype) = unit;
        s1.ovsvty(ivtype) = svty;
        s1.ovllim(ivtype) = llim;
        s1.ovulim(ivtype) = ulim;
        s1.ovlexp(ivtype) = lexp;
        s1.ovhexp(ivtype) = hexp;
        s1.ovexcv(ivtype) = excv;
    };
    quantity(1, "XP", "Xp", "X user coordinate", s1.ul.view(), 1, -1.E10F, 1.E10F, -1.E10F, 1.E10F,
             -1.E10F);
    quantity(2, "YP", "Yp", "Y user coordinate", s1.ul.view(), 1, -1.E10F, 1.E10F, -1.E10F, 1.E10F,
             -1.E10F);
    quantity(3, "DIST", "Dist", "distance along output curve", s1.ul.view(), 1, 0.F, 1.E10F, 0.F,
             1.E10F, -99.F);
    quantity(4, "DEP", "Depth", "Depth", s1.uh.view(), 1, -1.E4F, 1.E4F, -100.F, 100.F, -99.F);
    quantity(5, "VEL", "Vel", "Current velocity", s1.uv.view(), 3, -100.F, 100.F, -2.F, 2.F, 0.F);
    quantity(6, "UBOT", "Ubot", "RMS of maxima of orbital velocity near the bottom", s1.uv.view(),
             1, 0.F, 10.F, 0.F, 1.F, -10.F);
    quantity(7, "DISS", "Dissip", "Energy dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(8, "QB", "Qb", "Fraction breaking waves", " ", 1, 0.F, 1.F, 0.F, 1.F, -1.F);
    quantity(9, "LEA", "Leak", "Energy leak over spectral boundaries", "m2/s", 1, 0.F, 1000.F, 0.F,
             100.F, -9.F);
    quantity(10, "HS", "Hsig", "Significant wave height", s1.uh.view(), 1, 0.F, 100.F, 0.F, 10.F,
             -9.F);
    quantity(11, "TM01", "Tm01", "Average absolute wave period", s1.ut.view(), 1, 0.F, 1000.F, 0.F,
             100.F, -9.F);
    quantity(12, "RTP", "RTpeak", "Relative peak period", s1.ut.view(), 1, 0.F, 1000.F, 0.F, 100.F,
             -9.F);
    quantity(13, "DIR", "Dir", "Average wave direction", s1.udi.view(), 2, 0.F, 360.F, 0.F, 360.F,
             -999.F);
    quantity(14, "PDI", "PkDir", "direction of the peak of the spectrum", s1.udi.view(), 2, 0.F,
             360.F, 0.F, 360.F, -999.F);
    quantity(15, "TDI", "TDir", "direction of the energy transport", s1.udi.view(), 2, 0.F, 360.F,
             0.F, 360.F, -999.F);
    quantity(16, "DSPR", "Dspr", "directional spreading", s1.udi.view(), 1, 0.F, 360.F, 0.F, 60.F,
             -9.F);
    quantity(17, "WLEN", "Wlen", "Average wave length", s1.ul.view(), 1, 0.F, 1000.F, 0.F, 200.F,
             -9.F);
    quantity(18, "STEE", "Steepn", "Wave steepness", " ", 1, 0.F, 1.F, 0.F, 0.1F, -9.F);
    quantity(19, "TRA", "Transp", "Wave energy transport", "m3/s", 3, -100.F, 100.F, -10.F, 10.F,
             0.F);
    quantity(20, "FOR", "WForce", "Wave driven force per unit surface", s1.uf.view(), 3, -1.E5F,
             1.E5F, -10.F, 10.F, -9.F);
    quantity(21, "AAAA", "AcDens", "spectral action density", "m2s", 5, 0.F, 1000.F, 0.F, 100.F,
             -99.F);
    quantity(22, "EEEE", "EnDens", "spectral energy density", "m2", 5, 0.F, 1000.F, 0.F, 100.F,
             -99.F);
    quantity(23, "AAAA", "Aux", "auxiliary variable", " ", 1, -1.E10F, 1.E10F, -1.E10F, 1.E10F,
             -1.E10F);
    quantity(24, "XC", "Xc", "X computational grid coordinate", " ", 1, 0.F, 1000.F, 0.F, 100.F,
             -9.F);
    quantity(25, "YC", "Yc", "Y computational grid coordinate", " ", 1, 0.F, 1000.F, 0.F, 100.F,
             -9.F);
    quantity(26, "WIND", "Windv", "Wind velocity at 10 m above sea level", s1.uv.view(), 3, -100.F,
             100.F, -50.F, 50.F, 0.F);
    quantity(27, "FRC", "FrCoef", "Bottom friction coefficient", " ", 1, 0.F, 1.F, 0.F, 1.F, -9.F);
    quantity(28, "RTM01", "RTm01", "Average relative wave period", s1.ut.view(), 1, 0.F, 1000.F,
             0.F, 100.F, -9.F);
    quantity(29, "EEEE", "EnDens", "energy density integrated over direction", "m2", 5, 0.F, 1000.F,
             0.F, 100.F, -99.F);
    quantity(30, "DHS", "dHs", "difference in Hs between iterations", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 1.F, -9.F);
    quantity(31, "DRTM01", "dTm", "difference in Tm between iterations", s1.ut.view(), 1, 0.F,
             100.F, 0.F, 2.F, -9.F);
    quantity(32, "TM02", "Tm02", "Zero-crossing period", s1.ut.view(), 1, 0.F, 1000.F, 0.F, 100.F,
             -9.F);
    quantity(33, "FSPR", "FSpr", "Frequency spectral width (Kappa)", " ", 1, 0.F, 1.F, 0.F, 1.F,
             -9.F);
    quantity(34, "URMS", "Urms", "RMS of orbital velocity near the bottom", s1.uv.view(), 1, 0.F,
             10.F, 0.F, 1.F, -9.F);
    quantity(35, "UFRI", "Ufric", "Friction velocity", s1.uv.view(), 1, 0.F, 10.F, 0.F, 1.F, -9.F);
    quantity(36, "ZLEN", "Zlen", "Zero velocity thickness of boundary layer", s1.ul.view(), 1, 0.F,
             1.F, 0.F, 1.F, -9.F);
    quantity(37, "TAUW", "TauW", "    ", " ", 1, 0.F, 10.F, 0.F, 1.F, -9.F);
    quantity(38, "CDRAG", "Cdrag", "Drag coefficient", " ", 1, 0.F, 1.F, 0.F, 1.F, -9.F);
    quantity(39, "SETUP", "Setup", "Setup due to waves", "m", 1, -1.F, 1.F, -1.F, 1.F, -9.F);
    quantity(40, "TIME", "Time", "Date-time", " ", 1, 0.F, 1.F, 0.F, 1.F, -99999.F);
    quantity(41, "TSEC", "Tsec", "Time in seconds from reference time", "s", 1, 0.F, 100000.F,
             -100000.F, 1000000.F, -99999.F);
    quantity(42, "PER", "Period", "Average absolute wave period", s1.ut.view(), 1, 0.F, 1000.F, 0.F,
             100.F, -9.F);
    quantity(43, "RPER", "RPer", "Average relative wave period", s1.ut.view(), 1, 0.F, 1000.F, 0.F,
             100.F, -9.F);
    quantity(44, "HSWE", "Hswell", "Wave height of swell part", s1.uh.view(), 1, 0.F, 100.F, 0.F,
             10.F, -9.F);
    quantity(45, "URSELL", "Ursell", "Ursell number", " ", 1, 0.F, 1.F, 0.F, 1.F, -9.F);
    quantity(46, "ASTD", "ASTD", "Air-Sea temperature difference", "K", 1, -50.F, 50.F, -10.F, 10.F,
             -99.F);
    quantity(47, "TMM10", "Tm_10", "Average absolute wave period", s1.ut.view(), 1, 0.F, 1000.F,
             0.F, 100.F, -9.F);
    quantity(48, "RTMM10", "RTm_10", "Average relative wave period", s1.ut.view(), 1, 0.F, 1000.F,
             0.F, 100.F, -9.F);
    quantity(49, "DIFPAR", "DifPar", "Diffraction parameter", " ", 1, -50.F, 50.F, -10.F, 10.F,
             -99.F);
    quantity(50, "TMBOT", "TmBot", "Near bottom wave period", s1.ut.view(), 1, 0.F, 1000.F, 0.F,
             100.F, -9.F);
    quantity(51, "WATL", "Watlev", "Water level", s1.uh.view(), 1, -1.E4F, 1.E4F, -100.F, 100.F,
             -99.F);
    quantity(52, "BOTL", "Botlev", "Bottom level", s1.uh.view(), 1, -1.E4F, 1.E4F, -100.F, 100.F,
             -99.F);
    quantity(53, "TPS", "TPsmoo", "Relative peak period (smooth)", s1.ut.view(), 1, 0.F, 1000.F,
             0.F, 100.F, -9.F);
    quantity(54, "DISB", "Sfric", "Bottom friction dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F,
             -9.F);
    quantity(55, "DISSU", "Ssurf", "Surf breaking dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F,
             -9.F);
    quantity(56, "DISW", "Swcap", "Whitecapping dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F,
             -9.F);
    quantity(57, "DISV", "Sveg", "Vegetation dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(58, "QP", "Qp", "Peakedness", " ", 1, 0.F, 1.F, 0.F, 1.F, -9.F);
    quantity(59, "BFI", "BFI", "Benjamin-Feir index", " ", 1, 0.F, 1000.F, 0.F, 1000.F, -9.F);
    quantity(60, "GENE", "Genera", "Energy generation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(61, "GENW", "Swind", "Wind source term", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(62, "REDI", "Redist", "Energy redistribution", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F,
             -9.F);
    quantity(63, "REDQ", "Snl4", "Total absolute 4-wave interaction", "m2/s", 1, 0.F, 1000.F, 0.F,
             0.1F, -9.F);
    quantity(64, "REDT", "Snl3", "Total absolute 3-wave interaction", "m2/s", 1, 0.F, 1000.F, 0.F,
             0.1F, -9.F);
    quantity(65, "PROPA", "Propag", "Energy propagation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(66, "PROPX", "Propxy", "xy-propagation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(67, "PROPT", "Propth", "theta-propagation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(68, "PROPS", "Propsi", "sigma-propagation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(69, "RADS", "Radstr", "Radiation stress", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(70, "NPL", "Nplant", "Plants per m2", "1/m2", 1, 0.F, 1000.F, 0.F, 100.F, -9.F);
    quantity(71, "LWAVP", "Lwavp", "Peak wave length", s1.ul.view(), 1, 0.F, 1000.F, 0.F, 200.F,
             -9.F);
    quantity(72, "DISTU", "Stur", "Turbulent dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(73, "TURB", "Turb", "Turbulent viscosity", "m2/s", 1, 0.F, 10.F, 0.F, 100.F, -99.F);
    quantity(74, "DISM", "Smud", "Fluid mud dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(75, "DISSW", "Sswell", "Swell dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(76, "DISI", "Sice", "Sea ice dissipation", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F, -9.F);
    quantity(77, "AICE", "aice", "ice concentration (fraction)", " ", 1, 0.F, 1.0F, 0.F, 1.0F,
             -9.F);
    quantity(78, "HICE", "hice", "ice thickness", "m", 1, 0.F, 100.F, 0.F, 10.F, -9.F);
    quantity(79, "REDB", "Sbragg", "Total absolute Bragg scattering", "m2/s", 1, 0.F, 1000.F, 0.F,
             0.1F, -9.F);
    quantity(80, "REDC", "Sqc", "Total absolute QC scattering", "m2/s", 1, 0.F, 1000.F, 0.F, 0.1F,
             -9.F);
    quantity(81, "HBIG", "HBig", "Bound ig wave height", s1.uh.view(), 1, 0.F, 100.F, 0.F, 10.F,
             -9.F);
    quantity(82, "GAMMA", "Gamma", "Breaker index", " ", 1, 0.F, 1.F, 0.F, 1.F, -9.F);
    quantity(83, "BIPH", "Biph", "Biphase", s1.udi.view(), 1, 0.F, 360.F, 0.F, 60.F, -999.F);
    quantity(100, "PTHS", "HsPT01", "Wave height of partition 01", s1.uh.view(), 1, 0.F, 100.F, 0.F,
             10.F, -9.F);
    quantity(101, "PT02HS", "HsPT02", "Wave height of partition 02", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(102, "PT03HS", "HsPT03", "Wave height of partition 03", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(103, "PT04HS", "HsPT04", "Wave height of partition 04", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(104, "PT05HS", "HsPT05", "Wave height of partition 05", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(105, "PT06HS", "HsPT06", "Wave height of partition 06", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(106, "PT07HS", "HsPT07", "Wave height of partition 07", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(107, "PT08HS", "HsPT08", "Wave height of partition 08", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(108, "PT09HS", "HsPT09", "Wave height of partition 09", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(109, "PT10HS", "HsPT10", "Wave height of partition 10", s1.uh.view(), 1, 0.F, 100.F,
             0.F, 10.F, -9.F);
    quantity(110, "PTRTP", "TpPT01", "Relative peak period of partition 01", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(111, "PT02RTP", "TpPT02", "Relative peak period of partition 02", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(112, "PT03RTP", "TpPT03", "Relative peak period of partition 03", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(113, "PT04RTP", "TpPT04", "Relative peak period of partition 04", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(114, "PT05RTP", "TpPT05", "Relative peak period of partition 05", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(115, "PT06RTP", "TpPT06", "Relative peak period of partition 06", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(116, "PT07RTP", "TpPT07", "Relative peak period of partition 07", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(117, "PT08RTP", "TpPT08", "Relative peak period of partition 08", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(118, "PT09RTP", "TpPT09", "Relative peak period of partition 09", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(119, "PT10RTP", "TpPT10", "Relative peak period of partition 10", s1.ut.view(), 1, 0.F,
             1000.F, 0.F, 100.F, -9.F);
    quantity(120, "PTWLEN", "WlPT01", "Average wave length of partition 01", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(121, "PT02WLEN", "WlPT02", "Average wave length of partition 02", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(122, "PT03WLEN", "WlPT03", "Average wave length of partition 03", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(123, "PT04WLEN", "WlPT04", "Average wave length of partition 04", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(124, "PT05WLEN", "WlPT05", "Average wave length of partition 05", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(125, "PT06WLEN", "WlPT06", "Average wave length of partition 06", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(126, "PT07WLEN", "WlPT07", "Average wave length of partition 07", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(127, "PT08WLEN", "WlPT08", "Average wave length of partition 08", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(128, "PT09WLEN", "WlPT09", "Average wave length of partition 09", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(129, "PT10WLEN", "WlPT10", "Average wave length of partition 10", s1.ul.view(), 1, 0.F,
             1000.F, 0.F, 200.F, -9.F);
    quantity(130, "PTDIR", "DrPT01", "Average wave direction of partition 01", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(131, "PT02DIR", "DrPT02", "Average wave direction of partition 02", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(132, "PT03DIR", "DrPT03", "Average wave direction of partition 03", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(133, "PT04DIR", "DrPT04", "Average wave direction of partition 04", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(134, "PT05DIR", "DrPT05", "Average wave direction of partition 05", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(135, "PT06DIR", "DrPT06", "Average wave direction of partition 06", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(136, "PT07DIR", "DrPT07", "Average wave direction of partition 07", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(137, "PT08DIR", "DrPT08", "Average wave direction of partition 08", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(138, "PT09DIR", "DrPT09", "Average wave direction of partition 09", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(139, "PT10DIR", "DrPT10", "Average wave direction of partition 10", s1.udi.view(), 2,
             0.F, 360.F, 0.F, 360.F, -999.F);
    quantity(140, "PTDSPR", "DsPT01", "Directional spreading of partition 01", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(141, "PT02DSPR", "DsPT02", "Directional spreading of partition 02", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(142, "PT03DSPR", "DsPT03", "Directional spreading of partition 03", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(143, "PT04DSPR", "DsPT04", "Directional spreading of partition 04", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(144, "PT05DSPR", "DsPT05", "Directional spreading of partition 05", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(145, "PT06DSPR", "DsPT06", "Directional spreading of partition 06", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(146, "PT07DSPR", "DsPT07", "Directional spreading of partition 07", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(147, "PT08DSPR", "DsPT08", "Directional spreading of partition 08", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(148, "PT09DSPR", "DsPT09", "Directional spreading of partition 09", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(149, "PT10DSPR", "DsPT10", "Directional spreading of partition 10", s1.udi.view(), 1,
             0.F, 360.F, 0.F, 60.F, -9.F);
    quantity(150, "PTWFRAC", "WfPT01", "Wind fraction of partition 01", " ", 1, 0.F, 1.F, 0.F, 1.F,
             -9.F);
    quantity(151, "PT02WFRAC", "WfPT02", "Wind fraction of partition 02", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(152, "PT03WFRAC", "WfPT03", "Wind fraction of partition 03", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(153, "PT04WFRAC", "WfPT04", "Wind fraction of partition 04", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(154, "PT05WFRAC", "WfPT05", "Wind fraction of partition 05", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(155, "PT06WFRAC", "WfPT06", "Wind fraction of partition 06", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(156, "PT07WFRAC", "WfPT07", "Wind fraction of partition 07", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(157, "PT08WFRAC", "WfPT08", "Wind fraction of partition 08", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(158, "PT09WFRAC", "WfPT09", "Wind fraction of partition 09", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(159, "PT10WFRAC", "WfPT10", "Wind fraction of partition 10", " ", 1, 0.F, 1.F, 0.F,
             1.F, -9.F);
    quantity(160, "PTSTEE", "StPT01", "Wave steepness of partition 01", " ", 1, 0.F, 1.F, 0.F, 0.1F,
             -9.F);
    quantity(161, "PT02STEE", "StPT02", "Wave steepness of partition 02", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(162, "PT03STEE", "StPT03", "Wave steepness of partition 03", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(163, "PT04STEE", "StPT04", "Wave steepness of partition 04", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(164, "PT05STEE", "StPT05", "Wave steepness of partition 05", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(165, "PT06STEE", "StPT06", "Wave steepness of partition 06", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(166, "PT07STEE", "StPT07", "Wave steepness of partition 07", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(167, "PT08STEE", "StPT08", "Wave steepness of partition 08", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(168, "PT09STEE", "StPT09", "Wave steepness of partition 09", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(169, "PT10STEE", "StPT10", "Wave steepness of partition 10", " ", 1, 0.F, 1.F, 0.F,
             0.1F, -9.F);
    quantity(170, "PARTIT", "PARTIT", "Spectral partions of all parameters", s1.uh.view(), 1, 0.F,
             100.F, 0.F, 10.F, -9.F);
    quantity(171, "NPART", "Npart", "Number of spectral partions", s1.uh.view(), 1, 0.F, 100.F, 0.F,
             10.F, -9.F);
}

// Parameters for computing output quantities.
void set_output_parameters(model::Modules& m) {
    auto& s1 = m.swcomm1;
    s1.outpar(1) = 0.F;
    s1.outpar(2) = 1.F;
    s1.outpar(3) = 1.F;
    s1.outpar(4) = 0.F;
    s1.outpar(5) = 0.1F;
    s1.outpar(51) = 5.F;
    for (int i = 6; i <= 20; ++i) {
        s1.outpar(i) = 0.F;
    }
    for (int i = 21; i <= 35; ++i) {
        s1.outpar(i) = 0.F;
    }
    for (int i = 36; i <= 50; ++i) {
        s1.outpar(i) = 1000.F;
    }
}
}  // namespace

void swinit(model::Modules& m, fortran::Io& io, const Clock& clock, int& inerr) {
    auto& c2 = m.ocpcomm2;
    auto& c3 = m.ocpcomm3;
    const auto& c4 = m.ocpcomm4;
    c2.vertxt = m.ocpcomm1.blank;
    c3.vernum = 41.51F;
    fortran::write_internal(c2.vertxt.span(), "(F5.2)") << c3.vernum;
    bugfix(m, 'A');
    bugfix(m, 'B');
    ocpini(m, io, clock, "swaninit", true, inerr);
    if (inerr > 0) {
        return;
    }
    if (stpnow(m, io)) {
        return;
    }
    io.write(c4.printf,
             "(/,20X,'---------------------------------------',"
             "/,20X,'                 SWAN',"
             "/,20X,'SIMULATION OF WAVES IN NEAR SHORE AREAS',"
             "/,20X,'         VERSION NUMBER ', A,"
             "/,20X,'---------------------------------------',//)")
        << c2.vertxt;
    if (c4.screen != c4.printf && m.m_parall.iammaster) {
        io.write(c4.screen, "(/, ' SWAN is preparing computation',/)");
    }

    set_names_and_physical_parameters(m);
    set_grids(m);
    set_numerical_scheme(m);
    set_initial_conditions(m);
    set_numerical_parameters(m);
    set_source_term_coefficients(m);
    set_compda_pointers(m);
    set_test_and_output_control(m);
    set_output_quantities(m);
    set_output_parameters(m);
}

}  // namespace barracuda::swan
