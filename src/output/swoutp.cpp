// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoutp.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <string_view>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "output/ac2tst.hpp"
#include "output/swancomputeforce.hpp"
#include "output/swblkp.hpp"
#include "output/swblkv.hpp"
#include "output/swblok.hpp"
#include "output/swoddc.hpp"
#include "output/swoexa.hpp"
#include "output/swoexc.hpp"
#include "output/swoexd.hpp"
#include "output/swoexf.hpp"
#include "output/swordc.hpp"
#include "output/swspec.hpp"
#include "output/swtabp.hpp"

namespace barracuda::swan {
namespace {

// The STAT= that gfortran's ALLOCATE gives when memory runs out.
constexpr int kAllocationFailure = 5014;

// DEALLOCATE of an array not allocated, without STAT=: gfortran stops the
// run with this message and status 2.
[[noreturn]] void deallocate_unallocated() {
    (void)std::fprintf(stderr,
                       "At line 515 of file swanout1.f\n"
                       "Fortran runtime error: Attempt to DEALLOCATE unallocated 'voq'\n");
    std::exit(2);
}

std::size_t extent(int n) {
    return static_cast<std::size_t>(std::max(n, 0));
}

}  // namespace

void swoutp(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* spcdir_, const float* compda_, const int* xytst_, const int* kgrpnt_,
            const float* xcgrid_, const float* ycgrid_, double* ourqt_) {
    static int ient = 0;
    strace(m, io, ient, "SWOUTP");
    constexpr int nmovar = model::Swcomm1::nmovar;
    auto& c1 = m.swcomm1;
    auto& c3 = m.swcomm3;
    const auto& c4 = m.ocpcomm4;
    auto& od = m.outp_data;
    const auto& par = m.m_parall;
    const auto& iem = m.swaniem;
    const fortran::ArrayView<double, 1> ourqt(ourqt_, {model::OutpData::max_outp_req});
    const fortran::ArrayView<const float, 2> compda(compda_, {c3.mcgrd, c3.mcmvar});

    std::array<int, nmovar> voqr{};
    std::array<bool, nmovar> oqproc{};
    std::vector<float> knum(extent(c3.msc));
    std::vector<float> cg(extent(c3.msc));
    std::vector<float> ne(extent(c3.msc));
    std::vector<float> ned(extent(c3.msc));
    // FREQS(NTF); the surfbeat output sets FREQS(1) even when NTF is 0.
    std::vector<float> freqs(extent(std::max(iem.ntf, 1)));

    // processing of output requests
    if (m.swcomm4.nptst > 0) {
        ac2tst(m, io, xytst_, ac2_, kgrpnt_);
    }
    if (od.nreoq == 0) {
        msgerr(m, io, 1, "no output requested");
        return;
    }
    if (c4.itest >= 10) {
        io.write(c4.printf, "(1X, I3, ' output requests')") << od.nreoq;
    }

    fortran::Array<float, 3> ebloc;
    if (c3.lsrfb) {
        int istat = 0;
        try {
            ebloc.allocate({c3.mdc, iem.ntf, c3.mcgrd}, 0.F);
        } catch (const std::bad_alloc&) {
            istat = kAllocationFailure;
        }
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem: array EBLOC");
            io.write(c4.printf, "*") << "return code is " << istat;
            return;
        }
    }

    // MIP and what SWODDC returns keep their values from one request to the
    // next; SWAN leaves them undefined until first set.
    int mip = 0;
    int mxk = 0;
    int myk = 0;
    int mxn = 0;
    int myn = 0;
    float xnlen = 0.F;
    float ynlen = 0.F;
    float xpcn = 0.F;
    float ypcn = 0.F;
    float alpcn = 0.F;

    // Repeat for all output requests:
    for (int irq = 1; irq <= od.nreoq; ++irq) {
        model::Orqdat& corq = od.forq[static_cast<std::size_t>(irq - 1)];

        // ***** processing of output instructions *****
        int bkc = 0;
        int nvoqp = 0;

        // call SWORDC to analyse output request encoded in array OUTREQ
        // NVOQP (number of output quantities)
        const fortran::Character<4> rtype = corq.rqtype;
        c1.sname = corq.psname;
        bool logact = false;
        swordc(m, io, corq.oqi.data(), corq.oqr.data(), corq.ivtyp.data(), rtype.view(),
               c1.sname.view(), nvoqp, oqproc.data(), bkc, voqr.data(), ourqt(irq), logact);
        if (!logact) {
            continue;
        }

        if (c4.screen != c4.printf && par.iammaster) {
            io.write(c4.screen, "('+SWAN is processing output request ', I4)") << irq;
        }
        if (c4.itest >= 10) {
            io.write(c4.printf, "(' SWAN is processing output request ', I4)") << irq;
        }

        std::size_t iops = 0;
        while (!(od.fops[iops].psname == c1.sname)) {
            if (iops + 1 == od.fops.size()) {
                msgerr(m, io, 3, "Output requested for non-existing points");
                io.write(c4.printf, "(' Point set: ', A)") << c1.sname;
                // GOTO 68, whose DEALLOCATE(VOQ,CROSS,IONOD) finds VOQ not
                // allocated for this request.
                deallocate_unallocated();
            }
            ++iops;
        }
        const model::Opsdat& cuops = od.fops[iops];

        if (c4.itest >= 80 || m.swcomm4.ioutes >= 10) {
            io.write(c4.prtest, "(' Test SWOUTP ', 2I6, 2X, A4, 2X, A16)")
                << irq << nvoqp << rtype << c1.sname;
        }

        // call SWODDC to analyse output data; results: STYPE (type of output
        // point set), MIP (number of output locations) etc.
        const char stype = cuops.pstype(1);
        mip = cuops.mip;
        swoddc(m, io, cuops.opi.data(), cuops.opr.data(), c1.sname.view(), stype, mip, mxk, myk,
               xnlen, ynlen, mxn, myn, xpcn, ypcn, alpcn, xcgrid_, ycgrid_, rtype.view());

        // VOQ contains the output quantities at all output points, in
        // columns of MIP: Xp, Yp, Xc and Yc first.
        std::vector<float> voq(extent(mip) * extent(nvoqp), 0.F);
        float* const xp = voq.data();
        float* const yp = xp + mip;
        float* const xc = xp + (2 * static_cast<std::ptrdiff_t>(mip));
        float* const yc = xp + (3 * static_cast<std::ptrdiff_t>(mip));

        // CROSS indicates crossing of obstacles in between output and grid
        // points
        const auto cross = std::make_unique<bool[]>(4 * extent(mip));

        // IONOD indicates in which subdomain output points are located
        std::vector<int> ionod(extent(mip), par.parll ? -999 : model::MParall::master);

        // call SWOEXC to calculate quantities dependent only on coordinates
        swoexc(m, io, stype, cuops.opi.data(), cuops.opr.data(), cuops.xp.data(), cuops.yp.data(),
               mip, xp, yp, xc, yc, kgrpnt_, xcgrid_, ycgrid_, cross.get());

        // Compute wave-induced force on unstructured grid
        fortran::Array<float, 2> force;
        if (oqproc[19] && m.swcomm2.optg == 5) {
            const int nverts = m.swangriddata.nverts;
            force.allocate({nverts, 2});
            swancomputeforce(m, io, force.data(), force.data() + nverts, ac2_, &compda(1, c3.jdp2),
                             &compda(1, c3.jhs), spcsig_, spcdir_);
        } else {
            force.allocate({0, 0});
        }

        // call SWOEXD to interpolate quantities which are computed during the
        // SWAN computation, such as Qb, Dissipation, Ursell etc.
        swoexd(m, io, rtype.view(), oqproc.data(), mip, xc, yc, voqr.data(), voq.data(), compda_,
               kgrpnt_, force.data(), cross.get(), ionod.data(), irq);
        if (stpnow(m, io)) {
            return;
        }
        force.deallocate();

        if (bkc > 0) {
            // ACLOC contains the spectrum for one output point
            std::vector<float> acloc(extent(c3.mdc) * extent(c3.msc));

            // call SWOEXA to compute quantities for which spectrum is needed
            // (except wave-induced force)
            swoexa(m, io, oqproc.data(), bkc, mip, xc, yc, voqr.data(), voq.data(), ac2_,
                   acloc.data(), spcsig_, knum.data(), cg.data(), spcdir_, ne.data(), ned.data(),
                   kgrpnt_, &compda(1, c3.jdp2), cross.get());

            // call SWOEXF to compute wave-driven force on regular grid
            if (oqproc[19] && m.swcomm2.optg != 5) {
                swoexf(m, io, mip, xc, yc, voqr.data(), voq.data(), ac2_, &compda(1, c3.jdp2),
                       spcsig_, knum.data(), cg.data(), spcdir_, ne.data(), ned.data(), kgrpnt_,
                       xcgrid_, ycgrid_, &compda(1, c3.jhs), ionod.data());
            }
        }

        if (c4.itest >= 100) {
            {
                auto line = io.write(c4.prtest, "(' arrays VOQR and VOQ:', 30I3)");
                for (const int column : voqr) {
                    line << column;
                }
            }
            for (int ip = 1; ip <= std::min(mip, 20); ++ip) {
                auto line = io.write(c4.prtest, "(12(1X,E10.4))");
                for (int jj = 1; jj <= nvoqp; ++jj) {
                    line << voq[static_cast<std::size_t>(ip + ((jj - 1) * mip) - 1)];
                }
            }
        }

        // ***** block output *****
        if (rtype.substr(1, 3) == "BLK") {
            if (rtype == "BLKV") {
                swblkv(m, io, corq.oqi.data(), corq.oqr.data(), corq.ivtyp.data(), mxk, myk,
                       voqr.data(), voq.data(), std::string_view(&stype, 1), c1.sname.view(),
                       ionod.data());
            } else if (par.parll) {
                swblkp(m, io, corq.oqi.data(), corq.ivtyp.data(), mxk, myk, voqr.data(), voq.data(),
                       ionod.data());
            } else {
                swblok(m, io, rtype.view(), corq.oqi.data(), corq.oqr.data(), corq.ivtyp.data(),
                       corq.fac.data(), c1.sname.view(), mxk, myk, irq, voqr.data(), voq.data());
            }
            if (stpnow(m, io)) {
                return;
            }
            continue;
        }

        // ***** table output *****
        if (rtype.substr(1, 3) == "TAB") {
#ifdef BARRACUDA_NETCDF
            // A parallel run's NetCDF table goes through the nodes' block
            // files.
            if (par.parll && rtype == "TABC") {
                swblkp(m, io, corq.oqi.data(), corq.ivtyp.data(), mip, 1, voqr.data(), voq.data(),
                       ionod.data());
            } else
#endif
            {
                swtabp(m, io, rtype.view(), corq.oqi.data(), corq.ivtyp.data(), c1.sname.view(),
                       mip, voqr.data(), voq.data(), ionod.data());
            }
            if (stpnow(m, io)) {
                return;
            }
            continue;
        }

        // ***** spectral output *****
        if (rtype.substr(1, 2) == "SP") {
            if (!c3.lsrfb || (rtype(3) != 'L' && rtype(3) != 'B')) {
                std::vector<float> aux1(rtype(4) == 'C' ? extent(c3.msc) * extent(c3.mdc)
                                                        : 3 * extent(c3.msc));
                swspec(m, io, rtype.view(), corq.oqi.data(), corq.oqr.data(), mip, voqr.data(),
                       voq.data(), ac2_, aux1.data(), spcsig_, spcdir_, &compda(1, c3.jdp2),
                       kgrpnt_, cross.get(), ionod.data());
            } else {
                // the bound infragravity spectra of the surfbeat model, at
                // its NTF frequencies
                const int itmp1 = c3.msc;
                c3.msc = iem.ntf;
                std::vector<float> aux1(rtype(4) == 'C' ? extent(c3.msc) * extent(c3.mdc)
                                                        : 3 * extent(c3.msc));
                const float df = c3.pi2 * iem.dfiem;
                freqs[0] = df;
                for (int is = 2; is <= c3.msc; ++is) {
                    freqs[static_cast<std::size_t>(is - 1)] =
                        freqs[static_cast<std::size_t>(is - 2)] + df;
                }
                for (int indx = 1; indx <= c3.mcgrd; ++indx) {
                    for (int id = 1; id <= c3.mdc; ++id) {
                        for (int is = 1; is <= c3.msc; ++is) {
                            ebloc(id, is, indx) = iem.ebig(id, is, indx) /
                                                  freqs[static_cast<std::size_t>(is - 1)] /
                                                  (df * c3.ddir);
                        }
                    }
                }
                swspec(m, io, rtype.view(), corq.oqi.data(), corq.oqr.data(), mip, voqr.data(),
                       voq.data(), ebloc.data(), aux1.data(), freqs.data(), spcdir_,
                       &compda(1, c3.jdp2), kgrpnt_, cross.get(), ionod.data());
                c3.msc = itmp1;
            }
            if (stpnow(m, io)) {
                return;
            }
            continue;
        }

        io.write(c4.printf, "(' Error in output request ', 2I6, 2X, A4, 2X, A16, I6)")
            << irq << nvoqp << rtype << c1.sname << mip;
    }
}

}  // namespace barracuda::swan
