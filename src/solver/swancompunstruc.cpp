// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanCompUnstruc.ftn90, as switch.pl -unix makes it: a serial
// program, whose !$OMP directives and !$ lines are comments, so its thread
// number TID is 1 and nothing reads it. The work at the vertices, the body of
// its VERTLOOP, is swanvertex.cpp's, which the backend runs.

#include "solver/swancompunstruc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "output/pltsrc.hpp"
#include "physics/fac3ww.hpp"
#include "physics/fac4ww.hpp"
#include "service/cfft2.hpp"
#include "service/swreduce.hpp"
#include "solver/swanconvaccur.hpp"
#include "solver/swanconvstopc.hpp"
#include "solver/swprset.hpp"

namespace barracuda::swan {

namespace {

using fortran::Array;
using fortran::Bounds;

// The number of iterations after which a full circle takes one sweep.
constexpr int itswp = 4;
// SWAN's level of debug output, a PARAMETER: none.
constexpr int idebug = 0;

// ALLOCATE with STAT=: stat is zero, or not when the memory runs out.
template <typename T, std::size_t Rank>
void allocate_stat(Array<T, Rank>& array, const std::array<Bounds, Rank>& bounds, int& stat) {
    try {
        array.allocate(bounds);
        stat = 0;
    } catch (const std::bad_alloc&) {
        stat = 1;
    }
}

// MAXVAL, COUNT(MASK=A>0) and MINVAL of an INTEGER array of n elements.
int maxval(const Array<int, 1>& a, int n) {
    int result = std::numeric_limits<int>::min();
    for (int i = 1; i <= n; ++i) {
        result = std::max(result, a(i));
    }
    return result;
}

int count_positive(const Array<int, 1>& a, int n) {
    int result = 0;
    for (int i = 1; i <= n; ++i) {
        if (a(i) > 0) {
            result = result + 1;
        }
    }
    return result;
}

int minval(const Array<int, 1>& a, int n) {
    int result = std::numeric_limits<int>::max();
    for (int i = 1; i <= n; ++i) {
        result = std::min(result, a(i));
    }
    return result;
}

}  // namespace

void swancompunstruc(model::Modules& m, fortran::Io& io, const Solver& solver, float* ac2_,
                     const float* ac1_, float* compda_, const float* spcsig_, const float* spcdir_,
                     const int* xytst_, const int* cross_, int it) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanCompUnstruc");
    }
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto& c2 = m.swcomm2;
    const auto& o4 = m.ocpcomm4;
    const auto& par = m.m_parall;
    const auto& grid = m.swangriddata;
    const auto& cd = m.swancompdata;
    const int nverts = grid.nverts;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, nverts});
    const fortran::ArrayView<float, 2> compda(compda_, {nverts, c3.mcmvar});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {c4.nptst});

    Snapshots* const snapshots = solver.snapshots;
    const Fields fields{.mdc = mdc,
                        .msc = msc,
                        .mcgrd = nverts,
                        .mcmvar = c3.mcmvar,
                        .ac2 = ac2_,
                        .compda = compda_};
    std::vector<GridPoint> visited;

    // the vertex objects; the cells are swanvertex's
    auto& vert = m.swangridobjects.gridobject.vert_grid;

    // some initializations: the size of the stencil, and IXCGRD(1) and
    // IYCGRD(1), which make SINTGRL and SOURCE compute the Ursell number and
    // the quadruplets once in each vertex during an iteration
    c3.icmax = 3;
    c4.propsl = c4.propsc;
    c3.ixcgrd(1) = -9999;
    c3.iycgrd(1) = -9999;

    // all the settings of the run
    if (it == 1 && o4.itest > 0) {
        swprset(m, io, spcsig_, spcdir_);
    }

    // the test points
    if (c4.nptst > 0) {
        const int nptst = c4.nptst;
        for (int j = 1; j <= nptst; ++j) {
            io.write(o4.printf, "(' Test points :',2i7)") << j << xytst(j);
        }
    }

    // the arrays of the whole computation (SWAN's shared arrays)
    Array<int, 1> islmin({nverts});
    Array<int, 1> nflim({nverts});
    Array<int, 1> nrscal({nverts});

    Array<float, 1> hscurr({nverts});
    Array<float, 1> hsprev({nverts});
    Array<float, 1> hsdifc({nverts});
    Array<float, 1> tmcurr({nverts});
    Array<float, 1> tmprev({nverts});
    Array<float, 1> tmdifc({nverts});
    Array<float, 1> temp({nverts});

    Array<float, 4> swtsda({mdc, msc, c4.nptsta, c3.mtsvar});
    // PLTSRC with the source terms at the test points. On an unstructured
    // grid it reads no KGRPNT, for which SWAN passes DUMMY.
    const auto plot_sources = [&] {
        const auto plane = [&](int jp) { return swtsda.at(1, 1, 1, jp); };
        pltsrc(m, io, plane(c3.jpwnds), plane(c3.jpwndd), plane(c3.jpwcap), plane(c3.jpbtfr),
               plane(c3.jpwbrk), plane(c3.jp4s), plane(c3.jp4d), plane(c3.jptri), plane(c3.jpvegt),
               plane(c3.jpturb), plane(c3.jpmud), plane(c3.jpice), plane(c3.jpbrag),
               plane(c3.jpqcs), plane(c3.jpswel), ac2_, spcsig_, compda.at(1, c3.jdp2), xytst_,
               nullptr);
    };

    const std::array<Bounds, 3> spectra{Bounds(mdc), Bounds(msc), Bounds(nverts)};
    const std::array<Bounds, 3> none{Bounds(0), Bounds(0), Bounds(0)};
    int istat = 0;

    Array<float, 3> memnl4;
    if (c3.iquad > 2) {
        allocate_stat(memnl4, spectra, istat);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanCompUnstruc: array memnl4 ");
            return;
        }
    } else {
        memnl4.allocate(none);
    }

    Array<float, 3> membrg;
    if (c3.ibrag == 3) {
        allocate_stat(membrg, spectra, istat);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanCompUnstruc: array membrg ");
            return;
        }
    } else {
        membrg.allocate(none);
    }

    Array<float, 3> memqcm;
    if (c3.iqcm > 0) {
        allocate_stat(memqcm, spectra, istat);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanCompUnstruc: array memqcm ");
            return;
        }
    } else {
        memqcm.allocate(none);
    }

    Array<float, 3> memqcb;
    if (c3.isurf > 0 && c3.igen == 4) {
        allocate_stat(memqcb, spectra, istat);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanCompUnstruc: array memqcb ");
            return;
        }
    } else {
        memqcb.allocate(none);
    }

    Array<float, 3> memsina;
    Array<float, 3> memsinb;
    if (c3.iwind == 8) {
        istat = 0;
        allocate_stat(memsina, spectra, istat);
        if (istat == 0) {
            allocate_stat(memsinb, spectra, istat);
        }
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanCompUnstruc: array memsin ");
            return;
        }
    } else {
        memsina.allocate(none);
        memsinb.allocate(none);
    }

    // SWAN's automatic arrays: URMSTOP, of which SINTGRL sets and SOURCE
    // reads the element of each vertex, and the infinity norms of SWACC
    Array<float, 1> urmstop({nverts});
    fortran::Fixed<float, 2> acnrms{};

    // the initial values of the arrays of the stopping criteria and the test
    // points; SWAN leaves those of the others undefined, and sets them before
    // it reads them
    hscurr.fill(0.F);
    hsprev.fill(99999.F);
    hsdifc.fill(0.F);
    tmcurr.fill(0.F);
    tmprev.fill(0.F);
    tmdifc.fill(0.F);

    swtsda.fill(0.F);

    // SWAN's parallel region starts here. The work arrays of the vertices
    // (its private arrays) are the backend's, which ComputeBackend::start
    // allocates (VertexWork), but the QC model's: the work arrays of the FFTs
    // of its scattering and of its surf breaking, and the transforms of the
    // modulations by depth and current, which start at zero as ALLOCATE
    // leaves them here. CFFT2I returns no error for SWAN to report: XERFFT
    // stops the program first.
    const auto& qcm = m.swanqcm;
    int ierror = 0;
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
        cfft2i(io, qcm.ncoz, qcm.ncoz, wsave.data(), qcm.lensav, ierror);
        sigft.allocate({qcm.ncoz, qcm.ncoz, msc});
        cgft.allocate({qcm.ncoz, qcm.ncoz, msc});
        uxft.allocate({qcm.ncoz, qcm.ncoz});
        uyft.allocate({qcm.ncoz, qcm.ncoz});
    }
    Array<std::complex<double>, 2> cfd;
    Array<double, 1> wfd;
    Array<double, 1> wsavd;
    if (c3.isurf > 0 && c3.igen == 4) {
        cfd.allocate({qcm.myd, qcm.mxd});
        wfd.allocate({qcm.lenwfd});
        wsavd.allocate({qcm.lensvd});
        cfft2i(io, qcm.myd, qcm.mxd, wsavd.data(), qcm.lensvd, ierror);
    }

    // the ranges of the arrays of the quadruplets, and their coefficients.
    // Without them SWAN leaves XIS undefined, which SWIND4 reads; the
    // reference is built with -finit-local-zero, which makes it zero, and so
    // does the port.
    float xis = 0.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    fortran::Fixed<int, 24> wwint{};
    fortran::Fixed<float, 8> wwawg{};
    fortran::Fixed<float, 8> wwswg{};
    if (c3.iquad > 0) {
        fac4ww(m, io, xis, snlc1, dal1, dal2, dal3, spcsig_, wwint.data(), wwawg.data(),
               wwswg.data());
    }

    // the frequency- and space-dependent data of the triads
    if (c3.itriad > 0) {
        if (it == 1 || c2.dyndep) {
            fac3ww(m, io, compda.at(1, c3.jdp2), spcsig_);
        }
    }

    // the active and inactive (dry) vertices
    float nwetp = 0.F;
    for (int kvert = 1; kvert <= nverts; ++kvert) {
        if (compda(kvert, c3.jdp2) > c3.depmin) {
            vert(kvert).active = true;
            nwetp = nwetp + 1.F;
        } else {
            vert(kvert).active = false;
        }
    }
    if (it == 1 && o4.itest > 0) {
        io.write(o4.printf, "(' Number of active points = ',i6,' (fillings-degree: ',f6.2,' %)')")
            << fortran::nint(nwetp) << (nwetp * 100.F) / static_cast<float>(nverts);
    }

    // A first guess of the action density, with the 2nd generation mode, if
    // the 3rd generation mode is employed with wind, but not in a
    // nonstationary run (NSTATC > 0) or a hotstart (ICOND = 4).
    bool fguess = false;
    if (c3.iwind > 2 && c3.nstatc == 0 && c2.icond != 4) {
        fguess = true;
    } else {
        fguess = false;
    }

    // The backend, which runs the work at the vertices and keeps its work
    // arrays. From here until fetch() the backend may hold the computation's
    // arrays in memory of its own.
    Computation computation;
    computation.ac1 = ac1_;
    computation.ac2 = ac2_;
    computation.compda = compda_;
    computation.spcdir = spcdir_;
    computation.spcsig = spcsig_;
    computation.xytst = xytst_;
    computation.it = it;
    computation.cross = cross_;
    computation.snlc1 = snlc1;
    computation.dal1 = dal1;
    computation.dal2 = dal2;
    computation.dal3 = dal3;
    computation.xis = xis;
    computation.wwint = wwint.data();
    computation.wwawg = wwawg.data();
    computation.wwswg = wwswg.data();
    computation.swtsda = swtsda.data();
    computation.memnl4 = memnl4.data();
    computation.membrg = membrg.data();
    computation.memqcm = memqcm.data();
    computation.memqcb = memqcb.data();
    computation.islmin = islmin.data();
    computation.nflim = nflim.data();
    computation.nrscal = nrscal.data();
    computation.memsina = memsina.data();
    computation.memsinb = memsinb.data();
    computation.urmstop = urmstop.data();
    computation.acnrms = acnrms.data();
    computation.sigft = sigft.data();
    computation.cgft = cgft.data();
    computation.uxft = uxft.data();
    computation.uyft = uyft.data();
    computation.cft = cft.data();
    computation.rft = rft.data();
    computation.sft = sft.data();
    computation.wft = wft.data();
    computation.wsave = wsave.data();
    computation.cfd = cfd.data();
    computation.wfd = wfd.data();
    computation.wsavd = wsavd.data();
    ComputeBackend& backend = *solver.backend;
    backend.start(m, computation);

    constexpr std::string_view use =
        "(1x,'use of ',a9,' in ',f6.2,' % of active vertices with maximum in spectral space = ',"
        "i4)";
    constexpr std::string_view lowest =
        "(1x,'lowest frequency occured above which limiter is applied = ',f7.4,' Hz')";
    constexpr std::string_view accuracy =
        "(' accuracy OK in ',f6.2,' % of wet grid points (',f6.2,' % required)',/ )";
    constexpr std::string_view first_iteration =
        "('       not possible to compute accuracy, first iteration',/)";
    constexpr std::string_view criterion_heading =
        "(7x,'Rho            ','Maxnorm   ','  Stoppingcrit.')";
    constexpr std::string_view no_criterion =
        "('       norm less then 1e-20, no stopping criterion',/)";
    constexpr std::string_view criterion = "(1x,ss,'  ',1pe13.6e2,'  ',1pe13.6e2,'  ',1pe13.6e2,/)";
    constexpr std::string_view iteration_line = "(' iteration ', i4)";
    constexpr std::string_view per_iteration = "(i4, t41, 'iteration')";
    constexpr std::string_view per_time_step = "(a , t41, 'date-time')";

    // SWAN's locals that carry over from one iteration to the next.
    // SwanConvStopc's ACCUR is INTENT(INOUT); with PNUMS(21) 2 nothing sets
    // ACCUR, and the snapshots report it as it is.
    float accur = 0.F;
    float acnrmo = 0.F;
    float stopcr = 0.F;
    float rhof = 0.F;
    fortran::Fixed<float, 5> usrset{};
    std::vector<int> vertices;

    const int itermx = c3.itermx;
    for (int iter = 1; iter <= itermx; ++iter) {
        // What the iteration accumulates at the vertices starts at zero.
        backend.start_vertex_iteration(m);

        int inocnt = 0;

        int inocnv = 0;

        acnrms(1) = -9999.F;
        acnrms(2) = -9999.F;

        // During the first iteration, the first guess of the action density
        // comes from the 2nd generation mode; after it, the user's settings
        // are used again.
        if (fguess) {
            if (iter == 1) {
                // the user's settings of the 3rd generation mode; surf
                // breaking, bottom friction and triads may still be active
                usrset(1) = static_cast<float>(c3.iwind);
                usrset(2) = static_cast<float>(c3.iwcap);
                usrset(3) = static_cast<float>(c3.iquad);
                usrset(4) = c3.pnums(20);
                usrset(5) = c3.pnums(30);

                // the settings of the first guess: no limiter and no
                // under-relaxation
                c3.iwind = 2;
                c3.iwcap = 0;
                c3.iquad = 0;
                c3.pnums(20) = 1.E22F;
                c3.pnums(30) = 0.F;

                io.write(o4.printf,
                         "(// ' Settings of 2nd generation mode as first guess are used:')");
            } else if (iter == 2) {
                // the user's settings again
                c3.iwind = static_cast<int>(usrset(1));
                c3.iwcap = static_cast<int>(usrset(2));
                c3.iquad = static_cast<int>(usrset(3));
                c3.pnums(20) = usrset(4);
                c3.pnums(30) = usrset(5);

                io.write(o4.printf,
                         "(// ' User-defined settings of 3rd generation mode is re-used:')");
            }

            if (iter < 3) {
                io.write(o4.printf, "(' ITER  ',i4,'    GRWMX ',e12.4,'    ALFA   ',e12.4)")
                    << iter << c3.pnums(20) << c3.pnums(30);
                io.write(o4.printf, "(' IWIND ',i4,'    IWCAP ',i4   ,'            IQUAD  ',i4)")
                    << c3.iwind << c3.iwcap << c3.iquad;
                io.write(o4.printf, "(' ISURF ',i4,'    IBOT  ',i4   ,'            ITRIAD ',i4)")
                    << c3.isurf << c3.ibot << c3.itriad;
                io.write(o4.printf,
                         "(' IVEG  ',i4,'    ITURBV',i4   ,'            IMUD   ',i4/   "
                         "' IICE  ',i4,'    IBRAG ',i4   )")
                    << c3.iveg << c3.iturbv << c3.imud << c3.iice << c3.ibrag;
            }
        }

        // the diffraction parameter and its derivatives, SwanDiffPar, by the
        // backend, which may hold the arrays it reads
        if (c3.idiffr != 0) {
            backend.diffraction_parameters(m, io);
        }

        // De Wit's biphase, unfiltered on a mesh, SWBIPM, by the backend, which
        // may hold the arrays it reads. SWAN declares SWBIPM's HSIBC INTEGER,
        // so it reads the bits of the REAL column.
        if (c3.ibiph == 3) {
            std::vector<int> hsibc(static_cast<std::size_t>(nverts));
            for (int iv = 1; iv <= nverts; ++iv) {
                hsibc[static_cast<std::size_t>(iv - 1)] = std::bit_cast<int>(compda(iv, c3.jhsibc));
            }
            backend.smooth_biphase(m, io, hsibc.data());
        }

        // No cell of an active vertex tagged yet; a dry vertex's all, with its
        // spectrum zero.
        backend.tag_vertices(m);

        if (o4.screen != o4.printf) {
            if (c3.nstatc == 1) {
                if (par.iammaster) {
                    io.write(o4.screen, "('+time ', a18, ', step ',i6, '; iteration ',i4)")
                        << m.swcomm1.chtime << it << iter;
                }
            } else {
                io.write(o4.printf, iteration_line) << iter;
                if (par.iammaster) {
                    io.write(o4.screen, iteration_line) << iter;
                }
            }
        }

        // the number of sweeps through the grid
        int n = 0;
        if (iter < itswp) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
            n = grid.nsweep;
        } else if (!c3.fulcir) {
            n = grid.nsweep;
        } else {
            n = 1;
        }

        float sdir = grid.asort + (c3.pi / static_cast<float>(n));

        for (int swpdir = 1; swpdir <= n; ++swpdir) {
            // the vertices of the sweep's wavefronts, front after front, in
            // SWAN's order (FRONTLOOP and VERTLOOP)
            vertices.clear();
            const int nfront = cd.nfront(swpdir);
            for (int ifront = 1; ifront <= nfront; ++ifront) {
                const int kfirst = cd.fptr(ifront, swpdir);
                const int klast = cd.fptr(ifront + 1, swpdir) - 1;
                for (int kvert = kfirst; kvert <= klast; ++kvert) {
                    vertices.push_back(cd.flist(kvert, swpdir));
                }
            }
            backend.sweep_vertices(
                m, io, {.iter = iter, .swpdir = swpdir, .n = n, .sdir = sdir, .vertices = vertices},
                inocnt);
            if (snapshots != nullptr) {
                backend.fetch();
                visited.clear();
                for (const int ivert : vertices) {
                    visited.push_back({.ix = ivert, .iy = 1, .kc = ivert});
                }
                snapshots->sweep(iter, swpdir, visited, fields);
            }

            sdir = sdir + (c3.pi2 / static_cast<float>(n));
        }

        // the sum of the vertices where the SIP solver did not converge
        inocnv = inocnv + inocnt;

        // The exchange of action densities with the neighbouring subdomains
        // in a parallel run. CALL SwanUvExchgR ( TEMP ) is a !METIS line, a
        // comment in the serial build.
        if (c3.acupda && par.parll) {
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    for (int iv = 1; iv <= nverts; ++iv) {
                        temp(iv) = ac2(id, is, iv);
                    }
                    for (int iv = 1; iv <= nverts; ++iv) {
                        ac2(id, is, iv) = temp(iv);
                    }
                }
            }
        }

        // the source terms at the test points, per iteration, which PLTSRC
        // reads with AC2 on the host
        if (c4.nptst > 0 && c3.nstatm == 0) {
            backend.fetch();
            if (c4.ifpar > 0) {
                io.write(c4.ifpar, per_iteration) << iter;
            }
            if (c4.ifs1d > 0) {
                io.write(c4.ifs1d, per_iteration) << iter;
            }
            if (c4.ifs2d > 0) {
                io.write(c4.ifs2d, per_iteration) << iter;
            }
            plot_sources();
        }

        // The statistics below read the sweeps' counts at the vertices,
        // NRSCAL, NFLIM and ISLMIN, on the host.
        if (o4.itest >= 30 || idebug == 1) {
            backend.fetch();
        }

        // the vertices where the rescaling acted (for debugging)
        if (o4.itest >= 30 || idebug == 1) {
            nwetp = 0.F;
            for (int ivert = 1; ivert <= nverts; ++ivert) {
                if (vert(ivert).active) {
                    nwetp = nwetp + 1.F;
                }
            }
            swreduce(m, io, &nwetp, 1, par.swreal, par.swsum);

            int mxnfr = maxval(nrscal, nverts);
            int npfr = count_positive(nrscal, nverts);

            // the global reductions of a parallel run
            swreduce(m, io, &npfr, 1, par.swint, par.swsum);
            swreduce(m, io, &mxnfr, 1, par.swint, par.swmax);

            const float frac = (static_cast<float>(npfr) * 100.F) / nwetp;
            if (npfr > 0) {
                io.write(o4.printf, use) << "rescaling" << frac << mxnfr;
            }
            if (c3.nstatc == 0 && npfr > 0 && par.iammaster) {
                io.write(o4.screen, use) << "rescaling" << frac << mxnfr;
            }
        }

        // the vertices where the limiter acted (for debugging)
        if (o4.itest >= 30 || idebug == 1) {
            nwetp = 0.F;
            for (int ivert = 1; ivert <= nverts; ++ivert) {
                if (vert(ivert).active) {
                    nwetp = nwetp + 1.F;
                }
            }
            swreduce(m, io, &nwetp, 1, par.swreal, par.swsum);

            int mxnfl = maxval(nflim, nverts);
            int npfl = count_positive(nflim, nverts);

            // the global reductions of a parallel run
            swreduce(m, io, &npfl, 1, par.swint, par.swsum);
            swreduce(m, io, &mxnfl, 1, par.swint, par.swmax);

            const float frac = (static_cast<float>(npfl) * 100.F) / nwetp;
            if (npfl > 0) {
                io.write(o4.printf, use) << "limiter" << frac << mxnfl;
            }
            if (c3.nstatc == 0 && npfl > 0 && par.iammaster) {
                io.write(o4.screen, use) << "limiter" << frac << mxnfl;
            }

            int mnisl = minval(islmin, nverts);

            swreduce(m, io, &mnisl, 1, par.swint, par.swmin);

            if (npfl > 0) {
                io.write(o4.printf, lowest) << spcsig(mnisl) / c3.pi2;
            }
            if (c3.nstatc == 0 && npfl > 0 && par.iammaster) {
                io.write(o4.screen, lowest) << spcsig(mnisl) / c3.pi2;
            }
        }

        // the vertices where the SIP solver did not converge (for debugging)
        if (o4.itest >= 30 || idebug == 1) {
            swreduce(m, io, &inocnv, 1, par.swint, par.swsum);
            if ((c2.dyndep || c3.icur != 0) && inocnv != 0) {
                io.write(o4.printf, "(2x,'SIP solver: no convergence in ',i4,' vertices')")
                    << inocnv;
            }
        }

        // The exchange of COMPDA with the neighbouring subdomains in a
        // parallel run, SwanUvExchgR again a comment.
        if (par.parll) {
            const int mcmvar = c3.mcmvar;
            for (int j = 1; j <= mcmvar; ++j) {
                for (int iv = 1; iv <= nverts; ++iv) {
                    temp(iv) = compda(iv, j);
                }
                for (int iv = 1; iv <= nverts; ++iv) {
                    compda(iv, j) = temp(iv);
                }
            }
        }

        // the QC bulk dissipation of the iteration, for the next
        if (c3.isurf > 0 && c3.igen == 4) {
            m.swanqcm.disbk0 = m.swanqcm.disbk1;
        }

        // The iteration process and the accuracy. SWAN's EXIT ITERLOOP comes
        // after the iteration's snapshot.
        bool done = false;
        if (c3.pnums(21) <= 1.F) {
            backend.fetch_action_density();
            if (c3.pnums(21) == 0.F) {
                swanconvaccur(m, io, accur, hscurr.data(), tmcurr.data(), compda.at(1, c3.jdhs),
                              compda.at(1, c3.jdtm), xytst_, spcsig_, ac2_);
            } else {
                swanconvstopc(m, io, accur, hscurr.data(), hsprev.data(), hsdifc.data(),
                              tmcurr.data(), tmprev.data(), tmdifc.data(), compda.at(1, c3.jdhs),
                              compda.at(1, c3.jdtm), xytst_, spcsig_, ac2_);
            }

            if (iter == 1) {
                accur = -9999.F;
                io.write(o4.printf, first_iteration);
                if (c3.nstatc == 0 && par.iammaster) {
                    io.write(o4.screen, first_iteration);
                }
            } else {
                io.write(o4.printf, accuracy) << accur << c3.pnums(4);
                if (c3.nstatc == 0 && par.iammaster) {
                    io.write(o4.screen, accuracy) << accur << c3.pnums(4);
                }
            }

            // the iteration process ends once the accuracy is reached
            done = accur >= c3.pnums(4);
        } else if (c3.pnums(21) == 2.F) {
            io.write(o4.printf, criterion_heading);
            if (c3.nstatc == 0 && par.iammaster) {
                io.write(o4.screen, criterion_heading);
            }
            if (iter == 1) {
                stopcr = -9999.F;
                io.write(o4.printf, first_iteration);
                if (c3.nstatc == 0 && par.iammaster) {
                    io.write(o4.screen, first_iteration);
                }
            } else {
                if (acnrms(1) < 1.E-20F || acnrmo < 1.E-20F) {
                    io.write(o4.printf, no_criterion);
                    if (c3.nstatc == 0 && par.iammaster) {
                        io.write(o4.screen, no_criterion);
                    }
                } else {
                    rhof = acnrms(1) / acnrmo;
                    stopcr = ((c3.pnums(1) * acnrms(2)) * (1.F - rhof)) / rhof;
                    io.write(o4.printf, criterion) << rhof << acnrms(1) << stopcr;
                    if (c3.nstatc == 0 && par.iammaster) {
                        io.write(o4.screen, criterion) << rhof << acnrms(1) << stopcr;
                    }
                }
            }
            acnrmo = acnrms(1);

            // the iteration process ends once the accuracy is reached
            done = acnrms(1) < stopcr;
        }

        if (snapshots != nullptr) {
            backend.fetch();
            snapshots->iteration(iter, accur, fields);
        }

        if (done) {
            break;
        }
    }

    // the computation's arrays back where the output reads them
    backend.fetch();

    // the source terms at the test points, per time step
    if (c4.nptst > 0 && c3.nstatm == 1) {
        if (c4.ifpar > 0) {
            io.write(c4.ifpar, per_time_step) << m.swcomm1.chtime;
        }
        if (c4.ifs1d > 0) {
            io.write(c4.ifs1d, per_time_step) << m.swcomm1.chtime;
        }
        if (c4.ifs2d > 0) {
            io.write(c4.ifs2d, per_time_step) << m.swcomm1.chtime;
        }
        plot_sources();
    }
}

}  // namespace barracuda::swan
