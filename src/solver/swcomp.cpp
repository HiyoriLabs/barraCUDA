// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.f.

#include "solver/swcomp.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/unported.hpp"
#include "grid/numstr.hpp"
#include "grid/txpbla.hpp"
#include "output/pltsrc.hpp"
#include "physics/fac3ww.hpp"
#include "physics/fac4ww.hpp"
#include "physics/m_xnldata.hpp"
#include "service/cfft2.hpp"
#include "service/swbroadc.hpp"
#include "service/swcollect.hpp"
#include "solver/init_constants.hpp"
#include "solver/insac.hpp"
#include "solver/source.hpp"
#include "solver/swmtlb.hpp"
#include "solver/swprset.hpp"

namespace barracuda::swan {

namespace {

using fortran::Array;
using fortran::Bounds;

// The first and last row of a sweep, and the first and last point of each
// row, from the sweep's quadrant (SWPDIR) and the subdomain's halo.
struct Sweep {
    int ksx = 0;
    int ksy = 0;
    int ix1 = 0;
    int ix2 = 0;
    int iy1 = 0;
    int iy2 = 0;
};

Sweep sweep_range(const model::Modules& m, int swpdir) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    constexpr int ihalox = model::MParall::ihalox;
    constexpr int ihaloy = model::MParall::ihaloy;
    const bool repeats = m.swcomm4.kreptx != 0;
    Sweep s;
    if (swpdir == 1) {
        s.ksx = -1;
        s.ksy = -1;
        s.ix1 = repeats ? 1 : (par.lmxf ? 2 : 2 - 1 + ihalox);
        s.ix2 = mxc;
        s.iy1 = 2;
        s.iy2 = myc;
        if (!par.lmxl) {
            s.ix2 = s.ix2 - ihalox;
        }
        if (!par.lmyf) {
            s.iy1 = s.iy1 - 1 + ihaloy;
        }
        if (!par.lmyl) {
            s.iy2 = s.iy2 - ihaloy;
        }
    } else if (swpdir == 2) {
        s.ksx = +1;
        s.ksy = -1;
        s.ix1 = repeats ? mxc : (par.lmxl ? mxc - 1 : mxc - 1 + 1 - ihalox);
        s.ix2 = 1;
        s.iy1 = 2;
        s.iy2 = myc;
        if (!par.lmxf) {
            s.ix2 = s.ix2 + ihalox;
        }
        if (!par.lmyf) {
            s.iy1 = s.iy1 - 1 + ihaloy;
        }
        if (!par.lmyl) {
            s.iy2 = s.iy2 - ihaloy;
        }
    } else if (swpdir == 3) {
        s.ksx = +1;
        s.ksy = +1;
        s.ix1 = repeats ? mxc : (par.lmxl ? mxc - 1 : mxc - 1 + 1 - ihalox);
        s.ix2 = 1;
        s.iy1 = myc - 1;
        s.iy2 = 1;
        if (!par.lmxf) {
            s.ix2 = s.ix2 + ihalox;
        }
        if (!par.lmyl) {
            s.iy1 = s.iy1 + 1 - ihaloy;
        }
        if (!par.lmyf) {
            s.iy2 = s.iy2 + ihaloy;
        }
    } else if (swpdir == 4) {
        s.ksx = -1;
        s.ksy = +1;
        s.ix1 = repeats ? 1 : (par.lmxf ? 2 : 2 - 1 + ihalox);
        s.ix2 = mxc;
        s.iy1 = myc - 1;
        s.iy2 = 1;
        if (!par.lmxl) {
            s.ix2 = s.ix2 - ihalox;
        }
        if (!par.lmyl) {
            s.iy1 = s.iy1 + 1 - ihaloy;
        }
        if (!par.lmyf) {
            s.iy2 = s.iy2 + ihaloy;
        }
    }
    return s;
}

// The number of passes of DO I = first, last, step.
int trips(int first, int last, int step) {
    const int n = (last - first + step) / step;
    return n > 0 ? n : 0;
}

}  // namespace

void swcomp(model::Modules& m, fortran::Io& io, const Solver& solver, const float* ac1_,
            float* ac2_, float* compda_, const float* spcdir_, const float* spcsig_,
            const int* xytst_, int it, const int* kgrpnt_, const float* xcgrid_,
            const float* ycgrid_, const int* cross_) {
    auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& c2 = m.swcomm2;
    const auto& o4 = m.ocpcomm4;
    const auto& par = m.m_parall;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<float, 2> compda(compda_, {mcgrd, c3.mcmvar});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::Index{2} * c4.nptst});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});

    Snapshots* const snapshots = solver.snapshots;
    const Fields fields{.mdc = mdc,
                        .msc = msc,
                        .mcgrd = mcgrd,
                        .mcmvar = c3.mcmvar,
                        .ac2 = ac2_,
                        .compda = compda_};
    std::vector<GridPoint> visited;

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "SWCOMP");
    }

    if (it == 1 && o4.itest >= 1) {
        swprset(m, io, spcsig_, spcdir_);
    }

    if (c4.nptst > 0) {
        for (int ii = 1; ii <= c4.nptst; ++ii) {
            io.write(o4.printf, "(' Test points :',3I5)")
                << ii << xytst(2 * ii - 1) + par.mxf - 2 << xytst(2 * ii) + par.myf - 2;
        }
    }

    // The coefficients of the quadruplets. Without them SWAN leaves XIS
    // undefined, yet SWIND4 reads it. The reference is built with
    // -finit-local-zero, which makes it zero, and so does the port.
    float xis = 0.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    fortran::Fixed<int, 24> wwint{};
    fortran::Fixed<float, 8> wwawg{};
    fortran::Fixed<float, 8> wwswg{};
    if (c3.iquad >= 1) {
        fac4ww(m, io, xis, snlc1, dal1, dal2, dal3, spcsig_, wwint.data(), wwawg.data(),
               wwswg.data());
    }

    // The coefficients of the triads.
    if (c3.itriad > 0) {
        if (it == 1 || c2.dyndep) {
            fac3ww(m, io, compda.at(1, c3.jdp2), spcsig_);
        }
    }

    // The layout of SWMATR and LSWMAT.
    c3.jmatd = 1;
    c3.jmatr = 2;
    c3.jmatl = 3;
    c3.jmatu = 4;
    c3.jmat5 = 5;
    c3.jmat6 = 6;
    c3.jdis0 = 7;
    c3.jdis1 = c3.jdis0 + c3.mdisp;
    c3.jgen0 = c3.jdis1 + c3.mdisp;
    c3.jgen1 = c3.jgen0 + c3.mgenr;
    c3.jred0 = c3.jgen1 + c3.mgenr;
    c3.jred1 = c3.jred0 + c3.mreds;
    c3.jtra0 = c3.jred1 + c3.mreds;
    c3.jtra1 = c3.jtra0 + c3.mtrnp;
    c3.jaold = c3.jtra1 + c3.mtrnp;
    c3.jlek1 = c3.jaold + 1;
    c3.mswmatr = c3.jlek1;
    c3.jabin = 1;
    c3.jablk = 2;
    c3.mlswmat = 2;

    // The points of the stencil. SWAN also sets LSTCP, the number of rows
    // its MPI build exchanges.
    if (c4.propsc == 3) {
        c3.icmax = 13;
    } else if (c4.propsc == 2) {
        c3.icmax = 7;
    } else {
        c3.icmax = 5;
    }

    // The work arrays. The port's start zero, as SWAN sets CAX to QTL2 and
    // the stopping criterion's arrays; SWAN leaves the others undefined until
    // they are set.
    Array<float, 1> hsac1({mcgrd}, 99999.F);
    Array<float, 1> hsac2({mcgrd});
    Array<float, 1> sacc1({mcgrd});
    Array<float, 1> sacc2({mcgrd});
    Array<float, 1> hsac0({mcgrd});
    Array<float, 1> hsdifc({mcgrd});
    Array<float, 1> sacc0({mcgrd});
    Array<float, 1> tmdifc({mcgrd});
    Array<int, 1> islmin({mcgrd});
    Array<int, 1> nflim({mcgrd});
    Array<int, 1> nrscal({mcgrd});

    const std::array<Bounds, 3> spectra{Bounds(mdc), Bounds(msc), Bounds(mcgrd)};
    const std::array<Bounds, 3> none3{Bounds(0), Bounds(0), Bounds(0)};
    Array<float, 3> memnl4(c3.iquad >= 3 ? spectra : none3);
    Array<float, 3> membrg(c3.ibrag == 3 ? spectra : none3);
    Array<float, 3> memqcm(c3.iqcm > 0 ? spectra : none3);
    Array<float, 3> memqcb(c3.isurf > 0 && c3.igen == 4 ? spectra : none3);
    Array<float, 3> memsina(c3.iwind == 8 ? spectra : none3);
    Array<float, 3> memsinb(c3.iwind == 8 ? spectra : none3);

    // The source terms at the test points, and PLTSRC with their planes.
    Array<float, 4> swtsda({mdc, msc, c4.nptsta, c3.mtsvar});
    const auto plot_sources = [&] {
        const auto plane = [&](int jp) { return swtsda.at(1, 1, 1, jp); };
        pltsrc(m, io, plane(c3.jpwnds), plane(c3.jpwndd), plane(c3.jpwcap), plane(c3.jpbtfr),
               plane(c3.jpwbrk), plane(c3.jp4s), plane(c3.jp4d), plane(c3.jptri), plane(c3.jpvegt),
               plane(c3.jpturb), plane(c3.jpmud), plane(c3.jpice), plane(c3.jpbrag),
               plane(c3.jpqcs), plane(c3.jpswel), ac2_, spcsig_, compda.at(1, c3.jdp2), xytst_,
               kgrpnt_);
    };

    int mstpda = 0;
    Array<float, 2> setpda;
    if (c3.lsetup > 0) {
        mstpda = 23;
        setpda.allocate({mcgrd, mstpda});
    } else {
        setpda.allocate({0, 0});
    }

    std::vector<SweepPoint> points;

    // An error of CFFT2I, which XERFFT has stopped the program at before
    // CFFT2I could return one.
    const auto fft_initialization = [&](int ierr) {
        if (ierr != 0) {
            const fortran::Character<20> chars = numstr(ierr, model::Ocpcomm4::rnan, "(I6)");
            int if1 = 0;
            int il1 = 0;
            txpbla(chars.view(), if1, il1);
            const fortran::Character<80> msgstr(
                "something went wrong with the FFT initialization - return code is " +
                std::string(chars.substr(if1, il1)));
            msgerr(m, io, 4, msgstr.view());
        }
    };

    // The quasi-coherent model, which a backend may refuse before its arrays
    // and the plans of its transforms are set up.
    if (c3.iqcm > 0 || c3.igen == 4) {
        solver.backend->admit_quasi_coherent(m, true);
    }

    // The arrays of QC scattering: the work arrays of its FFTs, which CFFT2I
    // sets up, and the Fourier-transformed modulations of relative frequency,
    // group velocity and ambient current, which start at zero.
    const auto& qcm = m.swanqcm;
    Array<double, 2> rft;
    Array<double, 2> sft;
    Array<std::complex<double>, 2> cft;
    Array<double, 1> wft;
    Array<double, 1> wsave;
    Array<float, 3> sigft;
    Array<float, 3> cgft;
    Array<std::complex<float>, 2> uxft;
    Array<std::complex<float>, 2> uyft;
    if (c3.iqcm > 0) {
        rft.allocate({qcm.ncoz, qcm.ncoz});
        sft.allocate({qcm.ncoz, qcm.ncoz});
        cft.allocate({qcm.ncoz, qcm.ncoz});

        wft.allocate({qcm.lenwft});
        wsave.allocate({qcm.lensav});

        int ierr = 0;
        cfft2i(io, qcm.ncoz, qcm.ncoz, wsave.data(), qcm.lensav, ierr);
        fft_initialization(ierr);

        sigft.allocate({qcm.ncoz, qcm.ncoz, msc});
        cgft.allocate({qcm.ncoz, qcm.ncoz, msc});
        uxft.allocate({qcm.ncoz, qcm.ncoz});
        uyft.allocate({qcm.ncoz, qcm.ncoz});
    } else {
        rft.allocate({0, 0});
        sft.allocate({0, 0});
        cft.allocate({0, 0});
        wft.allocate({0});
        wsave.allocate({0});
        sigft.allocate({0, 0, 0});
        cgft.allocate({0, 0, 0});
        uxft.allocate({0, 0});
        uyft.allocate({0, 0});
    }

    // The arrays of QC surf breaking: the work arrays of its FFTs.
    Array<std::complex<double>, 2> cfd;
    Array<double, 1> wfd;
    Array<double, 1> wsavd;
    if (c3.isurf > 0 && c3.igen == 4) {
        cfd.allocate({qcm.myd, qcm.mxd});

        wfd.allocate({qcm.lenwfd});
        wsavd.allocate({qcm.lensvd});

        int ierr = 0;
        cfft2i(io, qcm.myd, qcm.mxd, wsavd.data(), qcm.lensvd, ierr);
        fft_initialization(ierr);
    } else {
        cfd.allocate({0, 0});
        wfd.allocate({0});
        wsavd.allocate({0});
    }

    if (c3.iqcm > 0) {
        sigft.fill(0.F);
        cgft.fill(0.F);
        uxft.fill({0.F, 0.F});
        uyft.fill({0.F, 0.F});
    }

    int i1grd = 0;
    int i2grd = 0;
    int i1myc = 0;
    int i2myc = 0;
    swmtlb(m, io, 1, mcgrd, i1grd, i2grd);
    swmtlb(m, io, 1, c3.myc, i1myc, i2myc);

    // The integral parameters of the first guess.
    insac(m, io, ac2_, spcsig_, compda.at(1, c3.jdp2), hsac2.data(), sacc2.data(), kgrpnt_, i1myc,
          i2myc);

    // The backend, which runs the work at the grid points and keeps SWOMPU's
    // work arrays. From here until fetch() the backend may hold SWCOMP's
    // arrays in memory of its own.
    ComputeBackend& backend = *solver.backend;
    backend.start(m, {.ac1 = ac1_,
                      .ac2 = ac2_,
                      .compda = compda_,
                      .spcdir = spcdir_,
                      .spcsig = spcsig_,
                      .xytst = xytst_,
                      .it = it,
                      .kgrpnt = kgrpnt_,
                      .xcgrid = xcgrid_,
                      .ycgrid = ycgrid_,
                      .cross = cross_,
                      .snlc1 = snlc1,
                      .dal1 = dal1,
                      .dal2 = dal2,
                      .dal3 = dal3,
                      .xis = xis,
                      .wwint = wwint.data(),
                      .wwawg = wwawg.data(),
                      .wwswg = wwswg.data(),
                      .swtsda = swtsda.data(),
                      .memnl4 = memnl4.data(),
                      .membrg = membrg.data(),
                      .memqcm = memqcm.data(),
                      .memqcb = memqcb.data(),
                      .islmin = islmin.data(),
                      .nflim = nflim.data(),
                      .nrscal = nrscal.data(),
                      .memsina = memsina.data(),
                      .memsinb = memsinb.data(),
                      .convergence = {.hsacc0 = hsac0.data(),
                                      .hsacc1 = hsac1.data(),
                                      .hsacc2 = hsac2.data(),
                                      .sacc0 = sacc0.data(),
                                      .sacc1 = sacc1.data(),
                                      .sacc2 = sacc2.data(),
                                      .hsdifc = hsdifc.data(),
                                      .tmdifc = tmdifc.data()},
                      .i1grd = i1grd,
                      .i2grd = i2grd,
                      .i1myc = i1myc,
                      .i2myc = i2myc,
                      .sigft = sigft.data(),
                      .cgft = cgft.data(),
                      .uxft = uxft.data(),
                      .uyft = uyft.data(),
                      .cft = cft.data(),
                      .rft = rft.data(),
                      .sft = sft.data(),
                      .wft = wft.data(),
                      .wsave = wsave.data(),
                      .cfd = cfd.data(),
                      .wfd = wfd.data(),
                      .wsavd = wsavd.data()});

    // A stationary run with GEN3 wind input starts with an iteration of GEN2
    // physics.
    const bool precor = gen2_first_guess(c3, c2);

    if (c3.iquad == 51 || c3.iquad == 52 || c3.iquad == 53) {
        init_constants(m);
        // The depths of every point but the dummy one, as XNL_INIT gets them,
        // for the backend before XNL_INIT touches any file.
        const float* depths = compda.at(2, c3.jdp2);
        backend.admit_exact_quadruplets(m, io, depths, mcgrd - 1);
        const int ixquad = c3.iquad - 50;
        if (par.iammaster) {
            io.write(o4.screen, "*") << "GurboQuad initialization";
            io.write(o4.screen, "*") << "gravity               :" << c3.grav;
            io.write(o4.screen, "*") << "pftail                :" << c3.pwtail(1);
            io.write(o4.screen, "*") << "number of sigma values:" << msc;
            io.write(o4.screen, "*") << "number of directions  :" << mdc;
            io.write(o4.screen, "*") << "IQ_QUAD               :" << ixquad;
        }

        const int ixgrid = 3;
        // The directions in degrees, the array temporary SPCDIR(:,1)*180./PI.
        const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
        Array<float, 1> dird({mdc});
        for (int id = 1; id <= mdc; ++id) {
            dird(id) = (spcdir(id, 1) * 180.F) / c3.pi;
        }
        // SWAN ignores the error that XNL_INIT returns.
        int iqerr = 0;
        xnl_init(m, io, spcsig_, dird.data(), msc, mdc, -c3.pwtail(1), c3.grav, depths, mcgrd - 1,
                 ixquad, ixgrid, par.inode, iqerr);
        backend.prepare_exact_quadruplets(m, io, iqerr);
    }

    int kwind = 0;
    int kwcap = 0;
    int kquad = 0;
    float grwold = 0.F;
    float alfat = 0.F;
    // SWAN leaves ACCUR undefined if PNUMS(21) is neither 0 nor 1; zero, as
    // -finit-local-zero makes it in the reference.
    float accur = 0.F;
    int inocnv = 0;
    for (int iter = 1; iter <= c3.itermx; ++iter) {
        int inocnt = 0;

        // What the iteration accumulates starts at zero.
        backend.start_iteration(m);

        inocnv = 0;

        if (precor) {
            if (iter == 1) {
                kwind = c3.iwind;
                kwcap = c3.iwcap;
                kquad = c3.iquad;
                grwold = c3.pnums(20);
                alfat = c3.pnums(30);
                // GEN2 wind input, no limiter.
                c3.iwind = 2;
                c3.iwcap = 0;
                c3.iquad = 0;
                c3.pnums(20) = 1.E22F;
                c3.pnums(30) = 0.F;
            } else if (iter == 2) {
                c3.iwind = kwind;
                c3.iwcap = kwcap;
                c3.iquad = kquad;
                c3.pnums(20) = grwold;
                c3.pnums(30) = alfat;
            }
        }

        if (precor && iter <= 2) {
            io.write(o4.printf, "*") << " -----------------------------------------"
                                     << "----------------------";
            if (iter == 1) {
                io.write(o4.printf, "*") << " First guess by 2nd generation model"
                                         << " flags for first iteration:";
            } else if (iter == 2) {
                io.write(o4.printf, "*") << " Options given by user are activated"
                                         << " for proceeding calculation:";
            }
            io.write(o4.printf, "('  ITER    ',I4,' GRWMX    ',E12.4,' ALFA     ',E12.4)")
                << iter << c3.pnums(20) << c3.pnums(30);
            io.write(o4.printf, "('  IWIND   ',I4,' IWCAP   ',I4,' IQUAD   ',I4)")
                << c3.iwind << c3.iwcap << c3.iquad;
            io.write(o4.printf, "('  ITRIAD  ',I4,' IBOT    ',I4,' ISURF   ',I4)")
                << c3.itriad << c3.ibot << c3.isurf;
            io.write(o4.printf,
                     "('  IVEG    ',I4,' ITURBV  ',I4,' IMUD    ',I4,'        IBRAG ',I4)")
                << c3.iveg << c3.iturbv << c3.imud << c3.ibrag;
            io.write(o4.printf, "('  IICE    ',I4,' ICEWIND   ',F5.2)") << c3.iice << c3.icewind;
            io.write(o4.printf, "*") << " -----------------------------------------"
                                     << "----------------------";
        }

        if (c3.idiffr > 0) {
            backend.diffraction_parameters(m, io);
        }

        // De Wit's biphase averaged over the grid, SWBIPM, by the backend,
        // which may hold the arrays it reads. SWAN declares SWBIPM's HSIBC
        // INTEGER, so it reads the bits of the REAL column.
        if (c3.ibiph == 3) {
            std::vector<int> hsibc(static_cast<std::size_t>(mcgrd));
            for (int ip = 1; ip <= mcgrd; ++ip) {
                hsibc[static_cast<std::size_t>(ip - 1)] = std::bit_cast<int>(compda(ip, c3.jhsibc));
            }
            backend.smooth_biphase(m, io, hsibc.data());
        }

        // The four sweeps, one quadrant of directions each.
        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            const Sweep s = sweep_range(m, swpdir);
            const int ksx = s.ksx;
            int ksy = s.ksy;
            int iy1 = s.iy1;
            int iy2 = s.iy2;
            const float ddx = ksx < 0 ? +c3.dx : -c3.dx;
            const float ddy = ksy < 0 ? +c3.dy : -c3.dy;
            int iystep = ksy;
            if (c3.oned) {
                iy1 = 1;
                iy2 = 1;
                ksy = 0;
                iystep = 1;
            }

            if (o4.screen != o4.printf) {
                if (c3.nstatc == 1) {
                    if (par.iammaster) {
                        io.write(o4.screen,
                                 "('+time ', A18, ', step ',I6, '; iteration ',I4, '; sweep ',I1)")
                            << m.swcomm1.chtime << it << iter << swpdir;
                    }
                } else {
                    io.write(o4.printf, "(' iteration ', I4, '; sweep ', I1)") << iter << swpdir;
                    if (par.iammaster) {
                        if (swpdir == 1) {
                            io.write(o4.screen, "(' iteration ', I4, '; sweep ', I1)")
                                << iter << swpdir;
                        } else {
                            io.write(o4.screen, "('+iteration ', I4, '; sweep ', I1)")
                                << iter << swpdir;
                        }
                    }
                }
            }

            // The rows run along the longer side of the global grid in
            // parallel; the wavefront of subdomains JNODE belongs to runs
            // from JWFRS to JWFRE.
            int js = 0;
            int je = 0;
            int incj = 0;
            int is = 0;
            int ie = 0;
            int inci = 0;
            int jsd = 0;
            int jed = 0;
            int jnode = 0;
            int jwfrs = 0;
            int jwfre = 0;
            const int first = par.inode;
            const int last = par.nproc + 1 - par.inode;
            if (par.mxcgl > par.mycgl || !par.parll) {
                js = iy1;
                je = iy2;
                incj = -iystep;
                is = s.ix1;
                ie = s.ix2;
                inci = -ksx;
                const bool forward = swpdir == 1 || swpdir == 2;
                jsd = forward ? je - 1 : js - 1;
                jed = forward ? js - 1 : je - 1;
                jnode = swpdir == 1 || swpdir == 4 ? first : last;
                jwfrs = forward ? 0 : par.nproc - 1;
                jwfre = forward ? par.nproc - 1 : 0;
            } else {
                js = s.ix1;
                je = s.ix2;
                incj = -ksx;
                is = iy1;
                ie = iy2;
                inci = -iystep;
                const bool forward = swpdir == 1 || swpdir == 4;
                jsd = forward ? je - 1 : js - 1;
                jed = forward ? js - 1 : je - 1;
                jnode = swpdir == 1 || swpdir == 2 ? first : last;
                jwfrs = forward ? 0 : par.nproc - 1;
                jwfre = forward ? par.nproc - 1 : 0;
            }

            // The points in SWAN's order, row after row, with the anti-diagonal
            // each lies on.
            points.clear();
            const int nrows = trips(js + jwfrs, je + jwfre, incj);
            for (int row = 0, jdum = js + jwfrs; row < nrows; ++row, jdum += incj) {
                const int jj = jdum - jnode + 1;
                if (jnode < jdum - jsd || jnode > jdum - jed) {
                    continue;
                }
                const int npoints = trips(is, ie, inci);
                for (int point = 0, ii = is; point < npoints; ++point, ii += inci) {
                    const bool rows_in_y = par.mxcgl > par.mycgl || !par.parll;
                    points.push_back({.ix = rows_in_y ? ii : jj,
                                      .iy = rows_in_y ? jj : ii,
                                      .diagonal = row + point});
                }
            }
            backend.sweep(m, io,
                          {.iter = iter,
                           .swpdir = swpdir,
                           .ksx = ksx,
                           .ksy = ksy,
                           .ddx = ddx,
                           .ddy = ddy,
                           .points = points},
                          inocnt);
            if (snapshots != nullptr) {
                backend.fetch();
                visited.clear();
                for (const SweepPoint& point : points) {
                    visited.push_back(
                        {.ix = point.ix, .iy = point.iy, .kc = kgrpnt(point.ix, point.iy)});
                }
                snapshots->sweep(iter, swpdir, visited, fields);
            }
        }

        inocnv = inocnv + inocnt;

        // How often the limiter and the rescaling acted.
        if (o4.itest >= 30) {
            int nwetp = 0;
            for (int ip = 2; ip <= mcgrd; ++ip) {
                if (compda(ip, c3.jdp2) > c3.depmin) {
                    nwetp = nwetp + 1;
                }
            }
            int mxnfl = nflim(1);
            int npfl = 0;
            int mnisl = islmin(1);
            int mxnfr = nrscal(1);
            int npfr = 0;
            for (int ip = 1; ip <= mcgrd; ++ip) {
                mxnfl = std::max(mxnfl, nflim(ip));
                npfl += nflim(ip) > 0 ? 1 : 0;
                mnisl = std::min(mnisl, islmin(ip));
                mxnfr = std::max(mxnfr, nrscal(ip));
                npfr += nrscal(ip) > 0 ? 1 : 0;
            }

            int nvarw = 0;
            if (c3.iqcm != 0) {
                for (int ip = 2; ip <= mcgrd; ++ip) {
                    if (compda(ip, c3.jdp2) > c3.depmin) {
                        float varw = 0.F;
                        for (int isc = 1; isc <= msc; ++isc) {
                            for (int id = 1; id <= mdc; ++id) {
                                varw = varw + ac2(id, isc, ip);
                            }
                        }
                        if (varw < 0.F) {
                            nvarw = nvarw + 1;
                        }
                    }
                }
            }

            constexpr std::string_view use =
                "(1X,'use of ',A9,' in ',F6.2,' % of wet points with maximum in spectral space = ',"
                "I4)";
            constexpr std::string_view lowest =
                "(1X,'lowest frequency occured above which limiter is applied = ',F7.4,' Hz')";
            constexpr std::string_view occurence =
                "(1X,'occurence of ',A17,' in ',F6.2,' % of wet points')";
            const bool to_screen = c3.nstatc == 0 && par.iammaster;
            float frac = static_cast<float>(npfl) * 100.F / static_cast<float>(nwetp);
            if (npfl > 0) {
                io.write(o4.printf, use) << "limiter" << frac << mxnfl;
            }
            if (to_screen && npfl > 0) {
                io.write(o4.screen, use) << "limiter" << frac << mxnfl;
            }
            if (npfl > 0) {
                io.write(o4.printf, lowest) << spcsig(mnisl) / c3.pi2;
            }
            if (to_screen && npfl > 0) {
                io.write(o4.screen, lowest) << spcsig(mnisl) / c3.pi2;
            }
            frac = static_cast<float>(npfr) * 100.F / static_cast<float>(nwetp);
            if (npfr > 0) {
                io.write(o4.printf, use) << "rescaling" << frac << mxnfr;
            }
            if (to_screen && npfr > 0) {
                io.write(o4.screen, use) << "rescaling" << frac << mxnfr;
            }
            if (c3.iqcm != 0) {
                frac = static_cast<float>(nvarw) * 100.F / static_cast<float>(nwetp);
                if (nvarw > 0) {
                    io.write(o4.printf, occurence) << "negative variance" << frac;
                }
                if (to_screen && nvarw > 0) {
                    io.write(o4.screen, occurence) << "negative variance" << frac;
                }
            }
        }

        // The source terms at the test points, after each iteration of a
        // stationary run.
        if (c4.nptst > 0 && c3.nstatm == 0) {
            for (const int unit : {c4.ifpar, c4.ifs1d, c4.ifs2d}) {
                if (unit > 0) {
                    io.write(unit, "(I4, T41, 'iteration')") << iter;
                }
            }
            plot_sources();
        }

        // The wave-induced set-up.
        if (c3.lsetup > 0) {
            backend.setup(m, io, mstpda, setpda.data());
        }

        // The stopping criterion: the share of wet points where the
        // iteration has converged.
        if (c3.pnums(21) == 0.F) {
            accur = backend.stopping_criterion(m, io, StoppingCriterion::kAccur);
        } else if (c3.pnums(21) == 1.F) {
            accur = backend.stopping_criterion(m, io, StoppingCriterion::kStopc);
        }

        if (c3.pnums(21) == 1.F && iter == 1) {
            constexpr std::string_view first_iteration =
                "(' not possible to compute, first iteration',/)";
            io.write(o4.printf, first_iteration);
            if (c3.nstatc == 0 && par.iammaster) {
                io.write(o4.screen, first_iteration);
            }
        } else {
            constexpr std::string_view accuracy =
                "(' accuracy OK in ',F6.2,' % of wet grid points (',F6.2,' % required)',/ )";
            io.write(o4.printf, accuracy) << accur << c3.pnums(4);
            if (c3.nstatc == 0 && par.iammaster) {
                io.write(o4.screen, accuracy) << accur << c3.pnums(4);
            }
        }

        if (o4.itest >= 30) {
            if ((c2.dyndep || c3.icur == 1) && inocnv != 0) {
                io.write(o4.printf, "(2X,'SIP solver: no convergence in ',I4,' gridpoints')")
                    << inocnv;
            }
        }

        // --- store QC bulk dissipation for the next iteration
        if (c3.isurf > 0 && c3.igen == 4) {
            // --- make it global first and then scatter it to all nodes
            swcollect(m, io, m.swanqcm.disbk0.data(), m.swanqcm.disbk1.data(), false);
            swbroadc(m, io, m.swanqcm.disbk0.data(), m.m_parall.mcgrdgl, m.m_parall.swreal);
        }

        if (snapshots != nullptr) {
            backend.fetch();
            snapshots->iteration(iter, accur, fields);
        }

        // The breaker index stops adapting once the accuracy reaches
        // PNUMS(37).
        if (c3.modgam && accur >= c3.pnums(37)) {
            c3.modgam = false;
        }

        if ((iter != 1 || c3.pnums(21) == 0.F) && accur >= c3.pnums(4)) {
            break;
        }
    }

    // SWCOMP's arrays back where the output reads them.
    backend.fetch();

    if (!c3.csetup) {
        constexpr std::string_view no_setup = "(1X,'no convergence in set-up calculation')";
        io.write(o4.printf, no_setup);
        if (o4.screen != o4.printf && c3.nstatc == 0 && par.iammaster) {
            io.write(o4.screen, no_setup);
        }
    }

    // The source terms at the test points, after each time step.
    if (c4.nptst > 0 && c3.nstatm == 1) {
        for (const int unit : {c4.ifpar, c4.ifs1d, c4.ifs2d}) {
            if (unit > 0) {
                io.write(unit, "(A, T41, 'date-time')") << m.swcomm1.chtime;
            }
        }
        plot_sources();
    }
}

}  // namespace barracuda::swan
