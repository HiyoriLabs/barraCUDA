#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWAN's module variables (swmod1.ftn, swmod2.ftn, SwanIEM.ftn90,
// SwanGriddata.ftn90, SwanGridobjects.ftn90, SwanCompdata.ftn90,
// SwanQCM.ftn90 and m_constants.f90 after switch.pl -unix, and those of
// mod_xnl4v5.f90 and m_fileio.f90 in xnldata.hpp), one struct per module,
// with SWAN's names in lower case. Ported routines take the structs they
// read and write, in place of the USE statements.
//
// A name that is a C++ keyword gets a trailing underscore: EXPORT is export_.
//
// Members start as Fortran static storage does: zero, false, NUL characters,
// or the module's own initial value. PARAMETERs are static constexpr members.
//
// A linked list of derived types (OPSDAT and ORQDAT in OUTP_DATA; BSPCDAT,
// BSDAT and BGPDAT in M_BNDSPEC; OBSTDAT in M_OBSTA) is a vector of its
// nodes in list order. Element 0 is the module's head variable (FOPS, FORQ,
// ...), which exists even while the list is empty, as a SAVE variable does;
// the module's flag (LOPS, LORQ, ...) says whether it holds a node. SWAN only
// appends, through a cursor that points at the last node, so
//     IF (.NOT.LOPS) THEN
//        FOPS = OPSTMP; COPS => FOPS; LOPS = .TRUE.
//     ELSE
//        COPS%NEXTOPS => OPSTMP; COPS => OPSTMP
//     END IF
// becomes
//     if (!m.lops) { m.fops.assign(1, opstmp); m.lops = true; }
//     else { m.fops.push_back(opstmp); }
// and a walk along NEXTOPS from FOPS is a loop over the vector. A POINTER
// array component is an Array, unallocated where SWAN leaves the pointer
// disassociated.
//
// A module that the sweep reads (model/sweep.hpp) and that has allocatable
// arrays keeps its other variables in a base struct, ...Values, which the
// sweep's view of the module shares.

#include <vector>

#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "model/xnldata.hpp"

namespace barracuda::model {

// MODULE OCPCOMM1
struct Ocpcomm1 {
    static constexpr int lineln = 180;
    fortran::Character<4> blank{};
    fortran::Character<1> comid{};
    fortran::Character<lineln> eltext{};
    fortran::Character<4> eltype{};
    fortran::Character<lineln> kaart{};
    fortran::Character<1> kar{};
    fortran::Character<8> keywrd{};
    fortran::Character<1> tabc{};
    int elint{};
    int karnr{};
    int lencst{};
    double elreal{};
    bool chgval{};
    int refday{};
};

// MODULE OCPCOMM2
struct Ocpcomm2 {
    static constexpr int lenfnm = 140;
    fortran::Character<1> dirch1{};
    fortran::Character<1> dirch2{};
    fortran::Character<lenfnm> filea{};
    fortran::Character<lenfnm> fileb{};
    fortran::Character<lenfnm> filenm{};
    fortran::Character<40> inst{};
    fortran::Character<16> projid{};
    fortran::Character<4> projnr{};
    fortran::Character<72> projt1{};
    fortran::Character<72> projt2{};
    fortran::Character<72> projt3{};
    fortran::Character<36> ptitle{};
    fortran::Character<20> vertxt{};
};

// MODULE OCPCOMM3
struct Ocpcomm3 {
    int mxq{};
    int myq{};
    float dxq{};
    float dyq{};
    float vernum{};
};

// MODULE OCPCOMM4
struct Ocpcomm4 {
    static constexpr int inan = -1073750760;
    static constexpr float rnan = -1.07374515E+09f;
    int export_{};
    int funhi{};
    int funlo{};
    int hiopen{};
    int import{};
    int inputf{};
    int itmopt{};
    int iunmax{};
    int iunmin{};
    int printf{};
    int prtest{};
    int screen{};
    int itest{};
    int itrace{};
    int leverr{};
    int maxerr{};
    bool ltrace{};
};

// MODULE SWCOMM1
struct Swcomm1 {
    static constexpr int nmovar = 171;
    static constexpr int moutpa = 51;
    fortran::Character<20> chtime{};
    fortran::Character<36> fbcl{};
    fortran::Character<36> fbcr{};
    fortran::Character<36> fnest{};
    fortran::Fixed<fortran::Character<8>, nmovar> ovkeyw;
    fortran::Fixed<fortran::Character<40>, nmovar> ovlnam;
    fortran::Fixed<fortran::Character<6>, nmovar> ovsnam;
    fortran::Fixed<fortran::Character<16>, nmovar> ovunit;
    fortran::Character<8> sname{};
    fortran::Character<6> uap{};
    fortran::Character<6> ud{};
    fortran::Character<6> udi{};
    fortran::Character<6> udl{};
    fortran::Character<6> uet{};
    fortran::Character<6> uf{};
    fortran::Character<6> uh{};
    fortran::Character<6> ul{};
    fortran::Character<6> up{};
    fortran::Character<6> ust{};
    fortran::Character<6> ut{};
    fortran::Character<6> uv{};
    int errpts{};
    int inrhog{};
    int iubotr{};
    fortran::Fixed<int, nmovar> ovsvty;
    int spcpow{};
    float akpowr{};
    float alcq{};
    float alpq{};
    float coscq{};
    float cospq{};
    float dxk{};
    float dyk{};
    fortran::Fixed<float, nmovar> ovexcv;
    fortran::Fixed<float, nmovar> ovlexp;
    fortran::Fixed<float, nmovar> ovllim;
    fortran::Fixed<float, nmovar> ovhexp;
    fortran::Fixed<float, nmovar> ovulim;
    float sincq{};
    float sinpq{};
    float xpq{};
    float xqlen{};
    float xqp{};
    float ypq{};
    float yqlen{};
    float yqp{};
    fortran::Fixed<float, moutpa> outpar;
};

// MODULE SWCOMM2
struct Swcomm2 {
    static constexpr int numgrd = 18;
    int icond{};
    fortran::Fixed<int, numgrd> igtype;
    fortran::Fixed<int, numgrd> leds;
    fortran::Fixed<int, numgrd> mxg;
    fortran::Fixed<int, numgrd> myg;
    int lwdate{};
    int optg{};
    int nbfils{};
    int nbspec{};
    int nbgrpt{};
    double rdtim{};
    fortran::Fixed<float, numgrd> alpg;
    fortran::Fixed<float, numgrd> cospg;
    float cosvc{};
    float coswc{};
    fortran::Fixed<float, numgrd> dxg;
    fortran::Fixed<float, numgrd> dyg;
    fortran::Fixed<float, numgrd> excfld;
    fortran::Fixed<float, numgrd> sinpg;
    float sinvc{};
    float sinwc{};
    fortran::Fixed<float, numgrd> stagx;
    fortran::Fixed<float, numgrd> stagy;
    float xoffs{};
    fortran::Fixed<float, numgrd> xpg;
    float yoffs{};
    fortran::Fixed<float, numgrd> ypg;
    bool cvleft{};
    bool lxoffs{};
    bool varfr{};
    bool varwi{};
    bool varwlv{};
    bool dyndep{};
    bool varast{};
    bool varnpl{};
    bool vartur{};
    bool varmud{};
    bool ccurv{};
    bool varaice{};
    bool varhice{};
    bool varhss{};
    bool vartss{};
    bool vardss{};
    fortran::Fixed<int, numgrd> ifldyn;
    fortran::Fixed<int, numgrd> iflidl;
    fortran::Fixed<int, numgrd> iflifm;
    fortran::Fixed<int, numgrd> iflnhf;
    fortran::Fixed<int, numgrd> iflnhd;
    fortran::Fixed<int, numgrd> iflnds;
    fortran::Fixed<int, numgrd> iflndf;
    fortran::Fixed<double, numgrd> iflbeg;
    fortran::Fixed<double, numgrd> iflint;
    fortran::Fixed<double, numgrd> iflend;
    fortran::Fixed<double, numgrd> ifltim;
    fortran::Fixed<float, numgrd> iflfac;
    fortran::Fixed<fortran::Character<40>, numgrd> iflfrm;
};

// MODULE SWCOMM3
struct Swcomm3 {
    static constexpr int mbot = 10;
    static constexpr int mdiffr = 10;
    static constexpr int mdisp = 8;
    static constexpr int mgenr = 1;
    static constexpr int mreds = 4;
    static constexpr int mtrnp = 3;
    static constexpr int micmax = 13;
    static constexpr int mmud = 10;
    static constexpr int mnums = 40;
    static constexpr int mquad = 10;
    static constexpr int msetup = 2;
    static constexpr int mshape = 5;
    static constexpr int msppar = 5;
    static constexpr int msurf = 20;
    static constexpr int mtriad = 10;
    static constexpr int mwcap = 15;
    static constexpr int mwind = 40;
    static constexpr int mturbv = 5;
    static constexpr int msice = 8;
    static constexpr int mice = 2;
    static constexpr int mbrag = 5;
    static constexpr int mscat = 10;
    int jabin{};
    int jablk{};
    int jaold{};
    int jastd2{};
    int jastd3{};
    int jgamma{};
    int jcdrag{};
    int jdhs{};
    int jdis0{};
    int jdis1{};
    int jdiss{};
    int jdpsav{};
    int jdp1{};
    int jdp2{};
    int jdp3{};
    int jdtm{};
    int jfrc2{};
    int jfrc3{};
    int jgen0{};
    int jgen1{};
    int jred0{};
    int jred1{};
    int jtra0{};
    int jtra1{};
    int jdsxb{};
    int jdsxl{};
    int jdsxs{};
    int jdsxw{};
    int jdsxm{};
    int jdsxv{};
    int jdsxt{};
    int jgsxw{};
    int jgenr{};
    int jrsxq{};
    int jrsxt{};
    int jreds{};
    int jrads{};
    int jtsxg{};
    int jtsxt{};
    int jtsxs{};
    int jtran{};
    int jhs{};
    int jhsibc{};
    int jleak{};
    int jlek1{};
    int jmat5{};
    int jmat6{};
    int jmatd{};
    int jmatl{};
    int jmatr{};
    int jmatu{};
    int jp4d{};
    int jp4s{};
    int jpbtfr{};
    int jptri{};
    int jpwbrk{};
    int jpwcap{};
    int jpwndd{};
    int jpwnds{};
    int jpmud{};
    int jmudl1{};
    int jmudl2{};
    int jmudl3{};
    int jpvegt{};
    int jnpla2{};
    int jnpla3{};
    int jpturb{};
    int jturb2{};
    int jturb3{};
    int jqb{};
    int jsetup{};
    int jstp{};
    int jtauw{};
    int jubot{};
    int justar{};
    int jvx1{};
    int jvx2{};
    int jvx3{};
    int jvy1{};
    int jvy2{};
    int jvy3{};
    int jwlv1{};
    int jwlv2{};
    int jwlv3{};
    int jwx2{};
    int jwx3{};
    int jwy2{};
    int jwy3{};
    int jzel{};
    int jpbot{};
    int mcmvar{};
    int mtsvar{};
    int jursel{};
    int jbiph{};
    int jbotlv{};
    int mswmatr{};
    int mlswmat{};
    int jpswel{};
    int jaice2{};
    int jaice3{};
    int jhice2{};
    int jhice3{};
    int jpice{};
    int jdsxi{};
    int jhss2{};
    int jhss3{};
    int jtss2{};
    int jtss3{};
    int jdss2{};
    int jdss3{};
    int jpbrag{};
    int jrsxb{};
    int jpqcs{};
    int jrsxc{};
    fortran::Fixed<int, micmax> ixcgrd;
    fortran::Fixed<int, micmax> iycgrd;
    fortran::Fixed<int, micmax> kcgrd;
    int icomp{};
    int mcgrd{};
    int mdc{};
    int mdc4ma{};
    int mdc4mi{};
    int mmcgr{};
    int msc{};
    int msc4ma{};
    int msc4mi{};
    int mtc{};
    int mxc{};
    int myc{};
    int nx{};
    int ny{};
    int ngrbnd{};
    int ilmax{};
    fortran::Fixed<float, micmax> coslat;
    fortran::Fixed<float, 100> rdfsin;
    float alcp{};
    float alpc{};
    float cospc{};
    float ddir{};
    float dx{};
    float dxrp{};
    float dy{};
    float dyrp{};
    float frintf{};
    float frinth{};
    float shig{};
    float sinpc{};
    float slow{};
    float spdir1{};
    float spdir2{};
    float xclen{};
    float xcp{};
    float xpc{};
    float yclen{};
    float ycp{};
    float ypc{};
    float xcgmin{};
    float xcgmax{};
    float ycgmin{};
    float ycgmax{};
    bool fulcir{};
    bool alocmp = false;
    float castd{};
    float cdcap{};
    float uscap{};
    float degrad{};
    float dnorth{};
    float grav{};
    float pi{};
    float pi2{};
    fortran::Fixed<float, 10> pwtail;
    float rho{};
    float wlev{};
    float icewind{};
    int dshape{};
    int fshape{};
    int icmax{};
    int ibot{};
    int icor{};
    int icur{};
    int idbr{};
    int idif{};
    int igen{};
    int iinc{};
    int ipre{};
    int iquad{};
    int irefr{};
    int isurf{};
    int itermx{};
    int itfre{};
    int itriad{};
    int ibiph{};
    int iwcap{};
    int iwind{};
    int lsetup{};
    int idrag{};
    int mxitst{};
    int mxitns{};
    int ncor{};
    int nstatc{};
    int nstatm{};
    int numobs{};
    int ncompt{};
    int idiffr{};
    int iwccur{};
    int imud{};
    int iveg{};
    int iturbv{};
    int ibrag{};
    int iqcm{};
    int ifrsrf{};
    int idisrf{};
    int iice{};
    float depmin{};
    fortran::Fixed<float, mbot> pbot;
    fortran::Fixed<float, mnums> pnums;
    fortran::Fixed<float, msetup> psetup;
    fortran::Fixed<float, mshape> pshape;
    fortran::Fixed<float, msurf> psurf;
    fortran::Fixed<float, mtriad> ptriad;
    fortran::Fixed<float, mwcap> pwcap;
    fortran::Fixed<float, mwind> pwind;
    float sigmag{};
    fortran::Fixed<float, msppar> spparm;
    float sy0{};
    float u10{};
    float wdic{};
    float wdip{};
    float hsrerr{};
    fortran::Fixed<float, mquad> pquad;
    fortran::Fixed<double, 300, 5> rcompt;
    fortran::Fixed<float, mdiffr> pdiffr;
    fortran::Fixed<float, mmud> pmud;
    fortran::Fixed<float, mturbv> pturbv;
    fortran::Fixed<float, mbrag> pbrag;
    fortran::Fixed<float, msice> psice;
    fortran::Fixed<float, mice> pice;
    fortran::Fixed<float, mscat> pscat;
    float wbiceth{};
    bool acupda{};
    bool bndchk{};
    bool bnaut{};
    bool oned{};
    bool brescl{};
    bool offsrc{};
    bool ladds{};
    bool csetup{};
    bool lspnar{};
    bool lsrfb{};
    bool runmade = false;
    bool modgam = true;
    float a1sds{};
    float a2sds{};
    float p1sds{};
    float p2sds{};
    float cdsv{};
    float feswell{};
    float rdcoef{};
    float b1z{};
    float wndscl{};
    float cdfac{};
    bool upwards{};
    bool vector_tau{};
    bool true_u10{};
    bool rogers{};
    bool zieger{};
    bool ardhuin{};
    float fpi{};
};

// MODULE SWCOMM4
struct Swcomm4 {
    int icotes{};
    int intes{};
    int ioutes{};
    int iptst{};
    int ifpar{};
    int ifs1d{};
    int ifs2d{};
    int lxdmp{};
    int lydmp{};
    int maxmes{};
    int negmes{};
    int nptst{};
    int nptsta{};
    float undflw{};
    bool testfl{};
    int propsc{};
    int kspher{};
    int kreptx{};
    int propsl{};
    int propss{};
    int propsn{};
    int proj_method{};
    int propfl{};
    float wavage{};
    float rearth{};
    float lendeg{};
};

// MODULE TIMECOMM
struct Timecomm {
    double tinic{};
    double dt{};
    double tfinc{};
    double timco{};
    int ifacmx{};
    int ifacmy{};
    float begbou{};
    float timerb{};
    float tintbo{};
};

// MODULE M_WCAP
struct MWcapValues {
    float actot{};
    float edrktot{};
    float ektot{};
    float etot1{};
    float etot2{};
    float etot4{};
    float km_wam{};
    float km01{};
    float sigm_wam{};
    float sigm_10{};
    float sigm01{};
};
struct MWcap : MWcapValues {
    fortran::Array<float, 2> sigpow;
};

// TYPE OPSDAT in OUTP_DATA: an output point set.
struct Opsdat {
    fortran::Character<1> pstype{};
    fortran::Character<8> psname{};
    fortran::Fixed<int, 2> opi;
    fortran::Fixed<float, 5> opr;
    int mip{};
    fortran::Array<float, 1> xp;
    fortran::Array<float, 1> yp;
    fortran::Array<float, 1> xq;
    fortran::Array<float, 1> yq;
};

// TYPE ORQDAT in OUTP_DATA: an output request.
struct Orqdat {
    fortran::Character<4> rqtype{};
    fortran::Character<8> psname{};
    fortran::Fixed<int, 4> oqi;
    fortran::Fixed<double, 2> oqr;
    fortran::Array<int, 1> ivtyp;
    fortran::Array<float, 1> fac;
};

// MODULE OUTP_DATA
struct OutpData {
    static constexpr int max_outp_req = 250;
    fortran::Character<1> out_comment = "%";
    bool lcompgrd{};
    fortran::Character<40> flt_block = "(6E12.4)";
    fortran::Character<40> flt_table = "(E11.4)";
    fortran::Character<40> fix_spec = "(200(1X,I4))";
    fortran::Character<40> flt_blkp = "(6E17.9)";
    int fld_table = 12;
    int dec_block = 4;
    int dec_spec = 4;
    fortran::Fixed<fortran::Character<Ocpcomm2::lenfnm>, max_outp_req> outp_files;
    int nreoq = 0;
    fortran::Fixed<int, max_outp_req> upvdf;
    fortran::Fixed<int, max_outp_req> ntvtk = fortran::filled<int, max_outp_req>(-1);
    fortran::Fixed<fortran::Character<Ocpcomm2::lenfnm>, max_outp_req> vtkdir;
    fortran::Character<1024> vtkline{};
    fortran::Character<25> xmllin1 = "<?xml version=\"1.0\"?>";
    fortran::Character<5> xmllin2 = "<!--";
    fortran::Character<5> xmllin3 = "-->";
    fortran::Character<80> pvdlin1 =
        "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">";
    fortran::Character<15> pvdlin2 = "  <Collection>";
    fortran::Character<15> pvdlin3 = "  </Collection>";
    fortran::Character<10> pvdlin4 = "</VTKFile>";
    std::vector<Opsdat> fops = std::vector<Opsdat>(1);
    bool lops = false;
    std::vector<Orqdat> forq = std::vector<Orqdat>(1);
    bool lorq = false;
};

// MODULE M_SNL4
struct MSnl4Values {
    int mdia = 1;
};
struct MSnl4 : MSnl4Values {
    fortran::Array<float, 1> af11;
    fortran::Array<float, 1> cnl4_1;
    fortran::Array<float, 1> cnl4_2;
    fortran::Array<float, 1> lambda;
};

// MODULE M_SNL3
struct MSnl3Values {
    int msc4d{};
    fortran::Fixed<int, 3, 2> ism;
    fortran::Fixed<int, 3, 2> ism1;
    fortran::Fixed<int, 3> isp;
    fortran::Fixed<int, 3> isp1;
    fortran::Fixed<float, 3, 2> wism;
    fortran::Fixed<float, 3, 2> wism1;
    fortran::Fixed<float, 3> wisp;
    fortran::Fixed<float, 3> wisp1;
    bool tcoll{};
};
struct MSnl3 : MSnl3Values {
    fortran::Array<float, 1> bphtmp;
    fortran::Array<float, 2> qtri1;
    fortran::Array<float, 3> qtri2;
};

// TYPE BSPCDAT in M_BNDSPEC: a boundary condition file.
struct Bspcdat {
    fortran::Fixed<int, 20> bfiled;
    fortran::Array<int, 1> bsploc;
    fortran::Array<float, 1> bspdir;
    fortran::Array<float, 1> bspfrq;
};

// TYPE BSDAT in M_BNDSPEC: boundary spectrum parameters.
struct Bsdat {
    int nbs{};
    int fshape{};
    int dshape{};
    fortran::Fixed<float, 4> spparm;
};

// TYPE BGPDAT in M_BNDSPEC: a boundary grid point.
struct Bgpdat {
    fortran::Fixed<int, 6> bgp;
};

// MODULE M_BNDSPEC
struct MBndspec {
    bool alobnd{};
    std::vector<Bspcdat> fbndfil = std::vector<Bspcdat>(1);
    bool lbfils = false;
    std::vector<Bsdat> fbs = std::vector<Bsdat>(1);
    bool lbs = false;
    std::vector<Bgpdat> fbgp = std::vector<Bgpdat>(1);
    bool lbgp = false;
};

// TYPE OBSTDAT in M_OBSTA: an obstacle.
struct Obstdat {
    int trtype{};
    fortran::Fixed<float, 3> trcoef;
    fortran::Array<float, 1> trcf1d;
    fortran::Array<float, 2> trcf2d;
    int rftyp1{};
    int rftyp2{};
    int rftyp3{};
    fortran::Fixed<float, 6> rfcoef;
    int fbtyp1{};
    int fbtyp2{};
    fortran::Fixed<float, 3> fbcoef;
    int igtyp{};
    fortran::Fixed<float, 7> igcoef;
    fortran::Array<float, 1> igfrqd;
    int ncrpts{};
    fortran::Array<float, 1> xcrp;
    fortran::Array<float, 1> ycrp;
};

// MODULE M_OBSTA. FOBSTAC's flag is LOBST, a SAVE variable of SWREAD, and
// NUMOBS counts the obstacles.
struct MObsta {
    bool obstdone{};
    std::vector<Obstdat> fobstac = std::vector<Obstdat>(1);
};

// MODULE M_GENARR
struct MGenarr {
    fortran::Array<int, 2> kgrpnt;
    fortran::Array<int, 1> kgrbnd;
    fortran::Array<int, 1> xytst;
    fortran::Array<float, 3> ac2;
    fortran::Array<float, 2> xcgrid;
    fortran::Array<float, 2> ycgrid;
    fortran::Array<float, 1> spcsig;
    fortran::Array<float, 2> spcdir;
    fortran::Array<float, 1> depth;
    fortran::Array<float, 1> fric;
    fortran::Array<float, 1> uxb;
    fortran::Array<float, 1> uyb;
    fortran::Array<float, 1> wxi;
    fortran::Array<float, 1> wyi;
    fortran::Array<float, 1> wlevl;
    fortran::Array<float, 1> astdf;
    fortran::Array<float, 1> mudlf;
    fortran::Array<float, 1> nplaf;
    fortran::Array<float, 1> turbf;
    fortran::Array<float, 1> aicef;
    fortran::Array<float, 1> hicef;
    fortran::Array<float, 1> layh;
    fortran::Array<float, 1> vegdil;
    fortran::Array<float, 1> vegdrl;
    fortran::Array<float, 1> vegnsl;
    fortran::Array<float, 1> hssf;
    fortran::Array<float, 1> tssf;
    fortran::Array<float, 1> dssf;
};

// MODULE M_PARALL
struct MParallValues {
    static constexpr int master = 1;
    static constexpr int ihalox = 3;
    static constexpr int ihaloy = 3;
    int inode{};
    int nproc{};
    int swchar{};
    int swint{};
    int swreal{};
    int swmax{};
    int swmin{};
    int swsum{};
    bool iammaster{};
    bool parll{};
    int mcgrdgl{};
    int mxcgl{};
    int mycgl{};
    int mxf{};
    int mxl{};
    int myf{};
    int myl{};
    int ngrbgl{};
    int nbggl{};
    float xclmax{};
    float xclmin{};
    float yclmax{};
    float yclmin{};
    int lenspo = 1000;
    bool lmxf{};
    bool lmxl{};
    bool lmyf{};
    bool lmyl{};
};
struct MParall : MParallValues {
    fortran::Array<int, 1> iblkad;
    fortran::Array<int, 1> iweig;
    fortran::Array<int, 2> kgrpgl;
    fortran::Array<int, 1> kgrbgl;
    fortran::Array<float, 2> xgrdgl;
    fortran::Array<float, 2> ygrdgl;
};

// MODULE SwanBraggScat, from SwanBraggScat.ftn90.
struct SwanBraggScat {
    int mkbx{};
    int mkby{};
    float dkbx{};
    float dkby{};
    fortran::Array<float, 2> botspc;
    fortran::Array<float, 1> dpmean;
    fortran::Array<float, 3> fb;
    fortran::Array<float, 4> fbdxy;
};

// MODULE M_DIFFR
struct MDiffr {
    fortran::Array<float, 1> difparam;
    fortran::Array<float, 1> difpardx;
    fortran::Array<float, 1> difpardy;
};

// MODULE SwanIEM
struct SwanIemValues {
    int nf{};
    int nff{};
    int nif{};
    int nmax{};
    int ntf = -9;
    float dfiem{};
    float e_trsh{};
    bool sflog{};
};
struct SwanIem : SwanIemValues {
    fortran::Array<int, 1> iss;
    fortran::Array<int, 1> iwt;
    fortran::Array<int, 1> itt;
    fortran::Array<float, 2> e0;
    fortran::Array<float, 3> ebig;
    fortran::Array<float, 1> freq;
};

// MODULE SwanGriddata
struct SwanGriddata {
    static constexpr int meth_adcirc = 1;
    static constexpr int meth_triangle = 2;
    static constexpr int meth_easy = 3;
    int grid_generator{};
    int ncells{};
    int ncellsg{};
    int nfaces{};
    int nverts{};
    int nvertsg{};
    fortran::Array<int, 2> kvertc;
    fortran::Array<int, 2> kvertf;
    fortran::Array<int, 1> ivertg;
    fortran::Array<int, 1> vmark;
    int excmark{};
    int nsweep{};
    float asort{};
    float maxgsiz{};
    float mingsiz{};
    float usort{};
    fortran::Array<float, 1> xcugrd;
    fortran::Array<float, 1> xcugrdgl;
    fortran::Array<float, 1> ycugrd;
    fortran::Array<float, 1> ycugrdgl;
};

// TYPE geomtype in SwanGridobjects: the geometry of a cell at one of its
// vertices.
struct Geomtype {
    float det{};
    float dx1{};
    float dx2{};
    float dy1{};
    float dy2{};
    float rdx1{};
    float rdx2{};
    float rdy1{};
    float rdy2{};
    float th1{};
    float th2{};
};

// TYPE facetype in SwanGridobjects
struct Facetype {
    fortran::Fixed<int, 9> atti;
    fortran::Fixed<float, 8> attr;
};

// TYPE celltype in SwanGridobjects
struct Celltype {
    int nov{};
    int nof{};
    bool active{};
    fortran::Fixed<Geomtype, 5> geom;
    fortran::Fixed<Facetype, 5> face;
    fortran::Fixed<int, 7> atti;
    fortran::Fixed<float, 5> attr;
    fortran::Fixed<int, 5> updated;
};

// TYPE verttype in SwanGridobjects: a vertex and the cells around it.
struct Verttype {
    int noc{};
    bool active{};
    bool fullupdated{};
    fortran::Fixed<Celltype, 10> cell;
    fortran::Fixed<int, 6> atti;
    fortran::Fixed<float, 2> attr;
    fortran::Fixed<int, 10> updated;
};

// TYPE gridtype in SwanGridobjects. SWAN allocates its pointer arrays once
// (SwanGridTopology) and never points them elsewhere, so here they are
// allocatables, not allocated where SWAN's are not associated.
struct Gridtype {
    fortran::Array<Verttype, 1> vert_grid;
    fortran::Array<Celltype, 1> cell_grid;
    fortran::Array<Facetype, 1> face_grid;
};

// MODULE SwanGridobjects
struct SwanGridobjects {
    static constexpr int minvertcell = 4;
    static constexpr int maxvertcell = 10;
    static constexpr int maxvertatti = 6;
    static constexpr int vertid = 1;
    static constexpr int vmarker = 2;
    static constexpr int vbc = 3;
    static constexpr int vertf1 = 4;
    static constexpr int vertf2 = 5;
    static constexpr int bpol = 6;
    static constexpr int maxvertattr = 2;
    static constexpr int vertx = 1;
    static constexpr int verty = 2;
    static constexpr int mincellvert = 3;
    static constexpr int maxcellvert = 5;
    static constexpr int mincellface = 3;
    static constexpr int maxcellface = 5;
    static constexpr int maxcellatti = 7;
    static constexpr int cellid = 1;
    static constexpr int cmarker = 2;
    static constexpr int nextcell = 3;
    static constexpr int cellrect = 4;
    static constexpr int cellv1 = 5;
    static constexpr int cellv2 = 6;
    static constexpr int cellv3 = 7;
    static constexpr int maxcellattr = 5;
    static constexpr int cellarea = 1;
    static constexpr int cellcx = 2;
    static constexpr int cellcy = 3;
    static constexpr int cellccx = 4;
    static constexpr int cellccy = 5;
    static constexpr int maxfaceatti = 9;
    static constexpr int faceid = 1;
    static constexpr int fmarker = 2;
    static constexpr int facev1 = 3;
    static constexpr int facev2 = 4;
    static constexpr int facec1 = 5;
    static constexpr int facec2 = 6;
    static constexpr int facecl = 7;
    static constexpr int facecr = 8;
    static constexpr int fbtype = 9;
    static constexpr int maxfaceattr = 8;
    static constexpr int facelen = 1;
    static constexpr int facenormx = 2;
    static constexpr int facenormy = 3;
    static constexpr int facemx = 4;
    static constexpr int facemy = 5;
    static constexpr int facedistc = 6;
    static constexpr int facedistg = 7;
    static constexpr int facelinpf = 8;
    Gridtype gridobject;
};

static_assert(decltype(Facetype::atti)::kSize == SwanGridobjects::maxfaceatti);
static_assert(decltype(Facetype::attr)::kSize == SwanGridobjects::maxfaceattr);
static_assert(decltype(Celltype::geom)::kSize == SwanGridobjects::maxcellvert);
static_assert(decltype(Celltype::face)::kSize == SwanGridobjects::maxcellface);
static_assert(decltype(Celltype::atti)::kSize == SwanGridobjects::maxcellatti);
static_assert(decltype(Celltype::attr)::kSize == SwanGridobjects::maxcellattr);
static_assert(decltype(Celltype::updated)::kSize == SwanGridobjects::maxcellvert);
static_assert(decltype(Verttype::cell)::kSize == SwanGridobjects::maxvertcell);
static_assert(decltype(Verttype::atti)::kSize == SwanGridobjects::maxvertatti);
static_assert(decltype(Verttype::attr)::kSize == SwanGridobjects::maxvertattr);
static_assert(decltype(Verttype::updated)::kSize == SwanGridobjects::maxvertcell);

// MODULE SwanCompdata
struct SwanCompdata {
    int nbpol{};
    fortran::Fixed<int, 10000> nbpt;
    fortran::Fixed<int, Swcomm3::micmax> vs;
    fortran::Array<int, 2> blist;
    fortran::Array<int, 2> bmark;
    fortran::Array<int, 2> bvertg;
    fortran::Array<int, 2> flist;
    fortran::Array<int, 2> fptr;
    fortran::Array<int, 1> nfront;
    fortran::Array<int, 2> vlist;
};

// MODULE M_CONSTANTS, the constants of the XNL quadruplets
struct MConstants {
    float sqrtg{};
    float gsq{};
    float nu{};
    float d_water{};
    float d_air{};
    float trshdep{};
    float pih{};
    float dera{};
    float rade{};
    float expmin{};
    float expmax{};
    float sqrt2{};
};

// MODULE SwanQCM
struct SwanQcm {
    int mkxc{};
    int mkyc{};
    int mxd{};
    int myd{};
    int ncoz{};
    int lensav{};
    int lensvd{};
    int lenwfd{};
    int lenwft{};
    fortran::Array<float, 1> disbk0;
    fortran::Array<float, 1> disbk1;
    fortran::Array<float, 1> kx;
    fortran::Array<float, 1> ky;
    fortran::Array<float, 1> xpsc;
    fortran::Array<float, 1> xpd;
    fortran::Array<float, 1> ypd;
    fortran::Array<float, 1> kxd;
    fortran::Array<float, 1> kyd;
};

// MODULE SWPARTMD (SwanSpectPart.ftn): the neighbours of each bin of the MK
// by MTH spectra SWPART last partitioned.
struct Swpartmd {
    int mk = -1;
    int mth = -1;
    fortran::Array<int, 2> neigh;
};

// Every module, for code that needs the whole program state, such as the
// main program and the parity tests.
struct Modules {
    Ocpcomm1 ocpcomm1;
    Ocpcomm2 ocpcomm2;
    Ocpcomm3 ocpcomm3;
    Ocpcomm4 ocpcomm4;
    Swcomm1 swcomm1;
    Swcomm2 swcomm2;
    Swcomm3 swcomm3;
    Swcomm4 swcomm4;
    Timecomm timecomm;
    MWcap m_wcap;
    OutpData outp_data;
    MSnl4 m_snl4;
    MSnl3 m_snl3;
    MBndspec m_bndspec;
    MObsta m_obsta;
    MGenarr m_genarr;
    MParall m_parall;
    SwanBraggScat swanbraggscat;
    MDiffr m_diffr;
    SwanIem swaniem;
    SwanGriddata swangriddata;
    SwanGridobjects swangridobjects;
    SwanCompdata swancompdata;
    MConstants m_constants;
    SwanQcm swanqcm;
    MXnldata m_xnldata;
    MFileio m_fileio;
    Swpartmd swpartmd;
};

}  // namespace barracuda::model
