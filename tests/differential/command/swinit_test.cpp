// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINIT against the reference, on a fixed clock. Besides what the scenario
// harness compares, the port's side runs SWAN's SWINIT again, from the same
// starting state, in a subdirectory, and compares every module variable the
// two leave. Cases: without an initialisation file, which OCPINI writes;
// from a state in which every variable SWINIT sets holds something else;
// with the print and screen units the same; not master; tracing, with test
// output; and the early returns, when OCPINI fails and when STPNOW stops it.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "command/clock.hpp"
#include "command/swinit.hpp"
#include "fortran/io_probe.hpp"
#include "reference_clock.hpp"
#include "scenario.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swinit_(int* inerr);

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;
using differential::command::FixedClock;
using differential::command::Outputs;
using differential::command::set_reference_time;

constexpr LocalTime kTime = {2024, 5, 17, 9, 3, 7, 250};

struct Case {
    std::string what;
    // The initialisation file, if there is one.
    std::string init{};
    // Whether the command file exists.
    bool input = true;
    std::function<void(model::Modules&)> setup{};
};

void write_file(const std::string& name, const std::string& text) {
    std::ofstream file(name, std::ios::binary);
    file << text;
}

// Gives every variable that SWINIT sets a value other than the one it sets.
void poison(model::Modules& m) {
    m.ocpcomm2.projid = "poison";
    m.ocpcomm2.projnr = "poison";
    m.ocpcomm2.projt1 = "poison";
    m.ocpcomm2.projt2 = "poison";
    m.ocpcomm2.projt3 = "poison";
    m.swcomm1.fnest = "poison";
    m.swcomm1.fbcr = "poison";
    m.swcomm1.fbcl = "poison";
    m.swcomm1.uh = "poison";
    m.swcomm1.uv = "poison";
    m.swcomm1.ut = "poison";
    m.swcomm1.ul = "poison";
    m.swcomm1.uet = "poison";
    m.swcomm1.udi = "poison";
    m.swcomm1.ust = "poison";
    m.swcomm1.uf = "poison";
    m.swcomm1.up = "poison";
    m.swcomm1.uap = "poison";
    m.swcomm1.udl = "poison";
    m.swcomm3.grav = 42.42F;
    m.swcomm3.wlev = 42.42F;
    m.swcomm3.castd = 42.42F;
    m.swcomm3.cdcap = 42.42F;
    m.swcomm3.uscap = 42.42F;
    m.swcomm3.pi = 42.42F;
    m.swcomm3.pi2 = 42.42F;
    m.swcomm4.undflw = 42.42F;
    m.swcomm3.dnorth = 42.42F;
    m.swcomm3.degrad = 42.42F;
    m.swcomm3.rho = 42.42F;
    m.swcomm3.pwtail.fill(42.42F);
    m.swcomm3.mcgrd = 4242;
    m.m_parall.mcgrdgl = 4242;
    m.swcomm3.ngrbnd = 4242;
    m.m_parall.ngrbgl = 4242;
    m.swangriddata.nverts = 4242;
    m.swangriddata.ncells = 4242;
    m.swangriddata.nfaces = 4242;
    m.timecomm.timco = 42.42;
    m.swcomm1.chtime = "poison";
    m.swcomm2.nbfils = 4242;
    m.swcomm2.nbspec = 4242;
    m.swcomm2.nbgrpt = 4242;
    m.m_parall.nbggl = 4242;
    m.swcomm3.fshape = 4242;
    m.swcomm3.dshape = 4242;
    m.swcomm3.pshape.fill(42.42F);
    m.m_bndspec.alobnd = true;
    m.m_bndspec.fbs.front().nbs = 4242;
    m.swcomm2.xpg.fill(42.42F);
    m.swcomm2.ypg.fill(42.42F);
    m.swcomm2.alpg.fill(42.42F);
    m.swcomm2.cospg.fill(42.42F);
    m.swcomm2.sinpg.fill(42.42F);
    m.swcomm2.dxg.fill(42.42F);
    m.swcomm2.dyg.fill(42.42F);
    m.swcomm2.mxg.fill(4242);
    m.swcomm2.myg.fill(4242);
    m.swcomm2.leds.fill(4242);
    m.swcomm2.stagx.fill(42.42F);
    m.swcomm2.stagy.fill(42.42F);
    m.swcomm2.excfld.fill(42.42F);
    m.swcomm2.ifldyn.fill(4242);
    m.swcomm2.ifltim.fill(42.42);
    m.swcomm2.optg = 4242;
    m.swcomm3.mxc = 4242;
    m.swcomm3.myc = 4242;
    m.m_parall.mxcgl = 4242;
    m.m_parall.mycgl = 4242;
    m.m_parall.mxf = 4242;
    m.m_parall.mxl = 4242;
    m.m_parall.myf = 4242;
    m.m_parall.myl = 4242;
    m.swcomm3.msc = 4242;
    m.swcomm3.mdc = 4242;
    m.swcomm3.mtc = 4242;
    m.swcomm3.icomp = 4242;
    m.swcomm3.alpc = 42.42F;
    m.swcomm3.fulcir = false;
    m.swcomm3.spdir1 = 42.42F;
    m.swangriddata.excmark = 4242;
    m.swangriddata.asort = 42.42F;
    m.swangriddata.usort = 42.42F;
    m.swangriddata.nsweep = 4242;
    m.swcomm2.ccurv = true;
    m.swcomm3.icmax = 4242;
    m.swcomm3.ncor = 4242;
    m.swcomm3.nstatm = 4242;
    m.swcomm3.nstatc = 4242;
    m.swcomm3.ncompt = 4242;
    m.swcomm3.mxitst = 4242;
    m.swcomm3.mxitns = 4242;
    m.swcomm3.itermx = 4242;
    m.swcomm3.icur = 4242;
    m.swcomm3.idif = 4242;
    m.swcomm3.iinc = 4242;
    m.swcomm3.irefr = 4242;
    m.swcomm3.itfre = 4242;
    m.swcomm3.iwind = 4242;
    m.swcomm3.idrag = 4242;
    m.swcomm3.igen = 4242;
    m.swcomm3.iquad = 4242;
    m.swcomm3.iwcap = 4242;
    m.swcomm3.isurf = 4242;
    m.swcomm3.ibot = 4242;
    m.swcomm3.itriad = 4242;
    m.swcomm3.ibiph = 4242;
    m.swcomm3.imud = 4242;
    m.swcomm3.iveg = 4242;
    m.swcomm3.iturbv = 4242;
    m.swcomm3.iice = 4242;
    m.swcomm3.icewind = 42.42F;
    m.swcomm3.ibrag = 4242;
    m.swcomm3.iqcm = 4242;
    m.swcomm2.varwi = true;
    m.swcomm2.varfr = true;
    m.swcomm2.varwlv = true;
    m.swcomm2.varast = true;
    m.swcomm2.varmud = true;
    m.swcomm2.varaice = true;
    m.swcomm2.varhice = true;
    m.swcomm2.varnpl = true;
    m.swcomm2.vartur = true;
    m.swcomm2.varhss = true;
    m.swcomm2.vartss = true;
    m.swcomm2.vardss = true;
    m.swcomm3.u10 = 42.42F;
    m.swcomm3.wdip = 42.42F;
    m.swcomm1.inrhog = 4242;
    m.swcomm3.depmin = 42.42F;
    m.swcomm3.sy0 = 42.42F;
    m.swcomm3.sigmag = 42.42F;
    m.swcomm2.xoffs = 42.42F;
    m.swcomm2.yoffs = 42.42F;
    m.swcomm2.lxoffs = true;
    m.swcomm2.dyndep = true;
    m.swcomm2.lwdate = 4242;
    m.outp_data.lops = true;
    m.outp_data.lorq = true;
    m.m_snl4.mdia = 4242;
    m.swcomm2.icond = 4242;
    m.swcomm3.bnaut = true;
    m.swcomm3.bndchk = false;
    m.swcomm3.brescl = false;
    m.swcomm3.oned = true;
    m.swcomm3.acupda = false;
    m.swcomm3.offsrc = true;
    m.swcomm3.ladds = true;
    m.swcomm3.lspnar = true;
    m.swcomm3.hsrerr = 42.42F;
    m.swcomm4.proj_method = 4242;
    m.swcomm4.propss = 4242;
    m.swcomm4.propsn = 4242;
    m.swcomm4.propsc = 4242;
    m.swcomm4.propsl = 4242;
    m.swcomm4.propfl = 4242;
    m.swcomm4.wavage = 42.42F;
    m.swcomm4.kspher = 4242;
    m.swcomm4.kreptx = 4242;
    m.swcomm4.rearth = 42.42F;
    m.swcomm4.lendeg = 42.42F;
    m.swcomm3.lsetup = 4242;
    m.swcomm3.csetup = false;
    m.swcomm3.psetup.fill(42.42F);
    m.swcomm3.ifrsrf = 4242;
    m.swcomm3.idisrf = 4242;
    m.swcomm3.lsrfb = true;
    m.swaniem.sflog = true;
    m.swcomm3.pnums.fill(42.42F);
    m.swcomm3.pwcap.fill(42.42F);
    m.swcomm3.iwccur = 4242;
    m.swcomm3.a1sds = 42.42F;
    m.swcomm3.a2sds = 42.42F;
    m.swcomm3.p1sds = 42.42F;
    m.swcomm3.p2sds = 42.42F;
    m.swcomm3.upwards = false;
    m.swcomm3.feswell = 42.42F;
    m.swcomm3.cdsv = 42.42F;
    m.swcomm3.rdcoef = 42.42F;
    m.swcomm3.wndscl = 42.42F;
    m.swcomm3.cdfac = 42.42F;
    m.swcomm3.b1z = 42.42F;
    m.swcomm3.rogers = true;
    m.swcomm3.ardhuin = false;
    m.swcomm3.zieger = true;
    m.swcomm3.fpi = 42.42F;
    m.swcomm3.pbot.fill(42.42F);
    m.swcomm3.psurf.fill(42.42F);
    m.swcomm3.pmud.fill(42.42F);
    m.swcomm3.pbrag.fill(42.42F);
    m.swcomm3.pscat.fill(42.42F);
    m.swanqcm.ncoz = 4242;
    m.swanqcm.lenwft = 4242;
    m.swanqcm.lensav = 4242;
    m.swanqcm.mkxc = 4242;
    m.swanqcm.mkyc = 4242;
    m.swcomm3.psice.fill(42.42F);
    m.swcomm3.pice.fill(42.42F);
    m.swcomm3.ptriad.fill(42.42F);
    m.swcomm3.pquad.fill(42.42F);
    m.swcomm3.pwind.fill(42.42F);
    m.swcomm3.vector_tau = false;
    m.swcomm3.true_u10 = true;
    m.swcomm3.idiffr = 4242;
    m.swcomm3.pdiffr.fill(42.42F);
    m.swcomm3.jdiss = 4242;
    m.swcomm3.jubot = 4242;
    m.swcomm3.jqb = 4242;
    m.swcomm3.jstp = 4242;
    m.swcomm3.jdhs = 4242;
    m.swcomm3.jdp1 = 4242;
    m.swcomm3.jdp2 = 4242;
    m.swcomm3.jvx1 = 4242;
    m.swcomm3.jvy1 = 4242;
    m.swcomm3.jvx2 = 4242;
    m.swcomm3.jvy2 = 4242;
    m.swcomm3.jvx3 = 4242;
    m.swcomm3.jvy3 = 4242;
    m.swcomm3.jdp3 = 4242;
    m.swcomm3.jwx2 = 4242;
    m.swcomm3.jwy2 = 4242;
    m.swcomm3.jwx3 = 4242;
    m.swcomm3.jwy3 = 4242;
    m.swcomm3.jdtm = 4242;
    m.swcomm3.jleak = 4242;
    m.swcomm3.jwlv1 = 4242;
    m.swcomm3.jwlv3 = 4242;
    m.swcomm3.jwlv2 = 4242;
    m.swcomm3.jhsibc = 4242;
    m.swcomm3.jhs = 4242;
    m.swcomm3.jursel = 4242;
    m.swcomm3.jbotlv = 4242;
    m.swcomm3.jbiph = 4242;
    m.swcomm3.mcmvar = 4242;
    m.swcomm3.jfrc2 = 4242;
    m.swcomm3.jfrc3 = 4242;
    m.swcomm3.justar = 4242;
    m.swcomm3.jzel = 4242;
    m.swcomm3.jtauw = 4242;
    m.swcomm3.jcdrag = 4242;
    m.swcomm3.jastd2 = 4242;
    m.swcomm3.jastd3 = 4242;
    m.swcomm3.jmudl1 = 4242;
    m.swcomm3.jmudl2 = 4242;
    m.swcomm3.jmudl3 = 4242;
    m.swcomm3.jnpla2 = 4242;
    m.swcomm3.jnpla3 = 4242;
    m.swcomm3.jturb2 = 4242;
    m.swcomm3.jturb3 = 4242;
    m.swcomm3.jgamma = 4242;
    m.swcomm3.jaice2 = 4242;
    m.swcomm3.jaice3 = 4242;
    m.swcomm3.jhice2 = 4242;
    m.swcomm3.jhice3 = 4242;
    m.swcomm3.jsetup = 4242;
    m.swcomm3.jdpsav = 4242;
    m.swcomm3.jhss2 = 4242;
    m.swcomm3.jhss3 = 4242;
    m.swcomm3.jtss2 = 4242;
    m.swcomm3.jtss3 = 4242;
    m.swcomm3.jdss2 = 4242;
    m.swcomm3.jdss3 = 4242;
    m.swcomm3.jpbot = 4242;
    m.swcomm3.jdsxb = 4242;
    m.swcomm3.jdsxs = 4242;
    m.swcomm3.jdsxw = 4242;
    m.swcomm3.jdsxm = 4242;
    m.swcomm3.jdsxv = 4242;
    m.swcomm3.jdsxt = 4242;
    m.swcomm3.jdsxi = 4242;
    m.swcomm3.jdsxl = 4242;
    m.swcomm3.jgenr = 4242;
    m.swcomm3.jgsxw = 4242;
    m.swcomm3.jreds = 4242;
    m.swcomm3.jrsxq = 4242;
    m.swcomm3.jrsxt = 4242;
    m.swcomm3.jrsxb = 4242;
    m.swcomm3.jrsxc = 4242;
    m.swcomm3.jtran = 4242;
    m.swcomm3.jtsxg = 4242;
    m.swcomm3.jtsxt = 4242;
    m.swcomm3.jtsxs = 4242;
    m.swcomm3.jrads = 4242;
    m.swcomm3.jpwnds = 4242;
    m.swcomm3.jpwndd = 4242;
    m.swcomm3.jpwcap = 4242;
    m.swcomm3.jpbtfr = 4242;
    m.swcomm3.jpwbrk = 4242;
    m.swcomm3.jp4s = 4242;
    m.swcomm3.jp4d = 4242;
    m.swcomm3.jptri = 4242;
    m.swcomm3.jpvegt = 4242;
    m.swcomm3.jpturb = 4242;
    m.swcomm3.jpmud = 4242;
    m.swcomm3.jpice = 4242;
    m.swcomm3.jpbrag = 4242;
    m.swcomm3.jpqcs = 4242;
    m.swcomm3.mtsvar = 4242;
    m.swcomm3.jpswel = 4242;
    m.swcomm4.intes = 4242;
    m.swcomm4.icotes = 4242;
    m.swcomm4.ioutes = 4242;
    m.swcomm4.testfl = true;
    m.swcomm4.nptst = 4242;
    m.swcomm4.nptsta = 4242;
    m.swcomm4.lxdmp = 4242;
    m.swcomm4.lydmp = 4242;
    m.swcomm4.negmes = 4242;
    m.swcomm4.maxmes = 4242;
    m.swcomm4.ifpar = 4242;
    m.swcomm4.ifs1d = 4242;
    m.swcomm4.ifs2d = 4242;
    m.swcomm3.numobs = 4242;
    m.swcomm1.iubotr = 4242;
    m.outp_data.nreoq = 4242;
    m.outp_data.upvdf.fill(4242);
    m.swcomm1.outpar.fill(42.42F);
    m.swcomm1.ovkeyw.fill("poison");
    m.swcomm1.ovsnam.fill("poison");
    m.swcomm1.ovlnam.fill("poison");
    m.swcomm1.ovunit.fill("poison");
    m.swcomm1.ovsvty.fill(4242);
    m.swcomm1.ovllim.fill(42.42F);
    m.swcomm1.ovulim.fill(42.42F);
    m.swcomm1.ovlexp.fill(42.42F);
    m.swcomm1.ovhexp.fill(42.42F);
    m.swcomm1.ovexcv.fill(42.42F);
}

// Copies the files of the current directory into a new subdirectory.
void copy_files(const fs::path& directory) {
    fs::create_directory(directory);
    for (const fs::directory_entry& entry : fs::directory_iterator(".")) {
        if (entry.is_regular_file()) {
            fs::copy_file(entry.path(), directory / entry.path().filename());
        }
    }
}

// Runs SWAN's SWINIT from start in the subdirectory "reference", which
// copy_files made, with its standard output going to a file there, and
// returns the module state it leaves.
std::unique_ptr<model::Modules> reference_swinit(const model::Modules& start) {
    const fs::path here = fs::current_path();
    fs::current_path("reference");
    const int saved = ::dup(STDOUT_FILENO);
    const int file = ::open("stdout", O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (saved < 0 || file < 0) {
        throw std::runtime_error("cannot send SWINIT's standard output to a file");
    }
    (void)::dup2(file, STDOUT_FILENO);
    (void)::close(file);
    differential::store(start);
    set_reference_time(kTime);
    int inerr = -7;
    swinit_(&inerr);
    (void)differential::io::reference_flush(6);
    (void)::dup2(saved, STDOUT_FILENO);
    (void)::close(saved);
    auto state = std::make_unique<model::Modules>(start);
    differential::load(*state);
    fs::current_path(here);
    return state;
}

class Swinit : public differential::command::ScenarioTest {
protected:
    void initialising(const Case& c) {
        expect_same({.setup =
                         [&c](model::Modules& m) {
                             if (!c.init.empty()) {
                                 write_file("swaninit", c.init);
                             }
                             if (c.input) {
                                 write_file("INPUT", "PROJECT 'p' '1'\n");
                             }
                             if (c.setup) {
                                 c.setup(m);
                             }
                         },
                     .swan =
                         [](Outputs& out) {
                             set_reference_time(kTime);
                             int inerr = -7;
                             swinit_(&inerr);
                             out.add("INERR", inerr);
                         },
                     .port =
                         [](model::Modules& m, fortran::Io& io, Outputs& out) {
                             copy_files("reference");
                             const auto start = std::make_unique<model::Modules>(m);
                             const FixedClock clock(kTime);
                             int inerr = -7;
                             swinit(m, io, clock, inerr);
                             out.add("INERR", inerr);
                             // SWAN's side has no such lines, so any is a failure.
                             for (const std::string& line :
                                  differential::differences(*reference_swinit(*start), m)) {
                                 out.add("module variable differs", line);
                             }
                         }},
                    c.what);
    }
};

TEST_F(Swinit, MatchesReference) {
    // Version 4, with the print file and the screen on unit 7.
    const std::string same_units =
        "4                                       version of initialisation file\n"
        "Delft University of Technology          name of institute\n"
        "3                                       command file ref. number\n"
        "INPUT                                   command file name\n"
        "7                                       print file ref. number\n"
        "PRINT                                   print file name\n"
        "7                                       test file ref. number\n"
        "                                        test file name\n"
        "7                                       screen ref. number\n"
        "99999                                   highest file ref. number\n"
        "$                                       comment identifier\n"
        "\t                                       TAB character\n"
        "\\                                       dir sep char in input file\n"
        "/                                       dir sep char replacing previous one\n"
        "1                                       default time coding option\n";
    const std::vector<Case> cases = {
        {.what = "no initialisation file"},
        {.what = "every variable it sets holding something else", .setup = poison},
        {.what = "the same print and screen units", .init = same_units},
        {.what = "not master", .setup = [](model::Modules& m) { m.m_parall.iammaster = false; }},
        {.what = "tracing, with test output",
         .setup =
             [](model::Modules& m) {
                 m.ocpcomm4.ltrace = true;
                 m.ocpcomm4.itrace = 1;
                 m.ocpcomm4.itest = 100;
             }},
        {.what = "no command file", .input = false},
        {.what = "stopped by STPNOW", .setup = [](model::Modules& m) { m.ocpcomm4.leverr = 4; }},
    };
    for (const Case& c : cases) {
        initialising(c);
    }
}

}  // namespace
}  // namespace barracuda::swan
