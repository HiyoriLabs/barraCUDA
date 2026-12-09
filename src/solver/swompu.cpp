// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.f.

#include "solver/swompu.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "numerics/action.hpp"
#include "numerics/adddis.hpp"
#include "numerics/dspher.hpp"
#include "numerics/spredt.hpp"
#include "numerics/sprosd.hpp"
#include "numerics/sproxy.hpp"
#include "numerics/swapar.hpp"
#include "numerics/swgeom.hpp"
#include "numerics/swpsel.hpp"
#include "numerics/swtrcf.hpp"
#include "physics/qcsource.hpp"
#include "physics/sintgrl.hpp"
#include "physics/windp1.hpp"
#include "physics/windp3.hpp"
#include "solver/hjlim.hpp"
#include "solver/philim.hpp"
#include "solver/rescale.hpp"
#include "solver/solmat.hpp"
#include "solver/solmt1.hpp"
#include "solver/solpre.hpp"
#include "solver/source.hpp"
#include "solver/swsip.hpp"

namespace barracuda::swan {

// DDX, DDY and DT are unused, as in SWAN.
BARRACUDA_HD void swompu(
    model::Sweep& m, fortran::Io& io, int swpdir, int ksx, int ksy, int ix, int iy, float /*ddx*/,
    float /*ddy*/, float /*dt*/, float& snlc1, float& dal1, float& dal2, float& dal3, float& xis,
    float* swtsda_, int& inocnv, float* ac2_, float* compda_, const float* spcdir_,
    const float* spcsig_, const int* xytst_, int iter, float* cgo_, float* cax_, float* cay_,
    float* cas_, float* cad_, float* swmatr_, bool* lswmat_, float* kwave_, float* dmw_,
    float* alimw_, bool* groww_, float* ue_, float* sa1_, float* sa2_, float* da1c_, float* da1p_,
    float* da1m_, float* da2c_, float* da2p_, float* da2m_, float* sfnl_, float* dsnl_,
    float* memnl4_, float* qtl1_, float* qtl2_, int* idcmin_, int* idcmax_, int* wwint_,
    float* wwawg_, float* wwswg_, int* iscmin_, int* iscmax_, bool* anywnd_, const float* ac1_,
    int it, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* cross_,
    float* obredf_, float* reflso_, float* fbd_, float* membrg_, float* sigft_, float* cgft_,
    std::complex<float>* uxft_, std::complex<float>* uyft_, std::complex<double>* cft_,
    double* rft_, double* sft_, double* wft_, double* wsave_, std::complex<double>* cfd_,
    double* wfd_, double* wsavd_, float* memqcm_, float* memqcb_, int* islmin_, int* nflim_,
    int* nrscal_, float* memsina_, float* memsinb_, float* cax1_,
    float* cay1_ BARRACUDA_ON_DEVICE(, float* cgo1_)) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto& c2 = m.swcomm2;
    const auto& o4 = m.ocpcomm4;
    const auto& par = m.m_parall;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<float, 4> swtsda(swtsda_, {mdc, msc, c4.nptsta, c3.mtsvar});
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 2> compda(compda_, {mcgrd, c3.mcmvar});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::Index{2} * c4.nptst});
    const fortran::ArrayView<float, 3> swmatr(swmatr_, {mdc, msc, c3.mswmatr});
    const fortran::ArrayView<bool, 3> lswmat(lswmat_, {mdc, msc, c3.mlswmat});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const int, 2> cross(cross_, {2, mcgrd});
    const fortran::ArrayView<float, 3> obredf(obredf_, {mdc, msc, 2});
    const fortran::ArrayView<float, 2> reflso(reflso_, {mdc, msc});

    // SWAN leaves LINK unset where it is not needed; the port zeroes it.
    fortran::Fixed<int, micmax> link{};
    fortran::Fixed<float, micmax> rdx{};
    fortran::Fixed<float, micmax> rdy{};
    // SWAN's URMSTOP(MCGRD), of which SINTGRL sets, and SOURCE reads, only the
    // point's element.
    float urmstop = 0.F;

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "SWOMPU");
    }

    // The grid points of the computational stencil.
    c3.ixcgrd(1) = ix;
    c3.iycgrd(1) = iy;
    c3.kcgrd(1) = kgrpnt(ix, iy);
    if (c3.kcgrd(1) > 1) {
        c3.ixcgrd(2) = ix + ksx;
        c3.iycgrd(2) = iy;
        c3.ixcgrd(3) = ix;
        c3.iycgrd(3) = iy + ksy;
        c3.ixcgrd(4) = ix;
        c3.iycgrd(4) = iy - ksy;
        c3.ixcgrd(5) = ix - ksx;
        c3.iycgrd(5) = iy;
        c4.propsl = c4.propsc;
        if (c4.propsc == 1) {
            c3.icmax = 5;
        } else {
            // More points for the higher order schemes.
            c3.icmax = 7;
            c3.ixcgrd(6) = ix + 2 * ksx;
            c3.iycgrd(6) = iy;
            c3.ixcgrd(7) = ix;
            c3.iycgrd(7) = iy + 2 * ksy;
        }
        if (c4.propsc == 3) {
            // More points for the S&L scheme.
            c3.icmax = 13;
            c3.ixcgrd(8) = ix + 3 * ksx;
            c3.iycgrd(8) = iy;
            c3.ixcgrd(9) = ix;
            c3.iycgrd(9) = iy + 3 * ksy;
            c3.ixcgrd(10) = ix + ksx;
            c3.iycgrd(10) = iy + ksy;
            c3.ixcgrd(11) = ix + ksx;
            c3.iycgrd(11) = iy - ksy;
            c3.ixcgrd(12) = ix - ksx;
            c3.iycgrd(12) = iy - ksy;
            c3.ixcgrd(13) = ix - ksx;
            c3.iycgrd(13) = iy + ksy;
        }
        // A point of the stencil outside the computational domain makes the
        // scheme fall back to the first order one, a dry point to BSBT.
        const int icmax = c3.icmax;
        for (int ic = 2; ic <= icmax; ++ic) {
            bool inside = true;
            if (c3.ixcgrd(ic) < 1) {
                if (c4.kreptx > 0) {
                    // The domain repeats in x.
                    c3.ixcgrd(ic) = c3.ixcgrd(ic) + mxc;
                } else {
                    if (ic <= 3) {
                        c4.propsl = 0;
                    } else if (c4.propsc > 1) {
                        c4.propsl = 1;
                    }
                    inside = false;
                }
            }
            if (c3.ixcgrd(ic) > mxc) {
                if (c4.kreptx > 0) {
                    c3.ixcgrd(ic) = c3.ixcgrd(ic) - mxc;
                } else {
                    if (ic <= 3) {
                        c4.propsl = 0;
                    } else if (c4.propsc > 1) {
                        c4.propsl = 1;
                    }
                    inside = false;
                }
            }
            if (c3.iycgrd(ic) < 1 || c3.iycgrd(ic) > myc) {
                if (!c3.oned) {
                    if (ic <= 3) {
                        c4.propsl = 0;
                    } else if (c4.propsc > 1) {
                        c4.propsl = 1;
                    }
                }
                inside = false;
            }
            c3.kcgrd(ic) = inside ? kgrpnt(c3.ixcgrd(ic), c3.iycgrd(ic)) : 1;
            if (c4.propsc > 1) {
                if (compda(c3.kcgrd(ic), c3.jdp2) <= c3.depmin) {
                    c4.propsl = 1;
                }
                if (c3.nstatc > 0) {
                    // Nonstationary: the previous time level too.
                    if (compda(c3.kcgrd(ic), c3.jdp1) <= c3.depmin) {
                        c4.propsl = 1;
                    }
                }
            }
        }
        if (c4.propsl == 0) {
            c3.icmax = 1;
        } else if (c4.propsl == 1) {
            c3.icmax = 5;
        }
    } else {
        c4.propsl = 0;
        c3.icmax = 1;
    }

    // An obstacle crossing the stencil makes the scheme fall back to the
    // first order one.
    if (c3.numobs != 0 && c4.propsl != 1) {
        int nlink = 0;
        const auto kcross = [&](int side, int ic) { return cross(side, c3.kcgrd(ic)); };
        if (c4.propsl == 3) {
            nlink = 10;
            if (swpdir == 1) {
                link(1) = kcross(1, 1);
                link(2) = kcross(2, 1);
                link(3) = kcross(1, 2);
                link(4) = kcross(2, 2);
                link(5) = kcross(1, 3);
                link(6) = kcross(2, 3);
                link(7) = kcross(2, 4);
                link(8) = kcross(1, 5);
                link(9) = kcross(1, 6);
                link(10) = kcross(2, 7);
            } else if (swpdir == 2) {
                link(1) = kcross(1, 2);
                link(2) = kcross(2, 1);
                link(3) = kcross(1, 6);
                link(4) = kcross(2, 2);
                link(5) = kcross(1, 10);
                link(6) = kcross(2, 3);
                link(7) = kcross(2, 4);
                link(8) = kcross(1, 1);
                link(9) = kcross(1, 8);
                link(10) = kcross(2, 7);
            } else if (swpdir == 3) {
                link(1) = kcross(1, 2);
                link(2) = kcross(2, 3);
                link(3) = kcross(1, 6);
                link(4) = kcross(2, 10);
                link(5) = kcross(1, 10);
                link(6) = kcross(2, 7);
                link(7) = kcross(2, 1);
                link(8) = kcross(1, 1);
                link(9) = kcross(1, 8);
                link(10) = kcross(2, 9);
            } else if (swpdir == 4) {
                link(1) = kcross(1, 1);
                link(2) = kcross(2, 3);
                link(3) = kcross(1, 2);
                link(4) = kcross(2, 10);
                link(5) = kcross(1, 3);
                link(6) = kcross(2, 7);
                link(7) = kcross(2, 1);
                link(8) = kcross(1, 5);
                link(9) = kcross(1, 6);
                link(10) = kcross(2, 9);
            }
        } else if (c4.propsl == 2) {
            nlink = 4;
            if (swpdir == 1) {
                link(1) = kcross(1, 1);
                link(2) = kcross(2, 1);
                link(3) = kcross(1, 2);
                link(4) = kcross(2, 3);
            } else if (swpdir == 2) {
                link(1) = kcross(1, 2);
                link(2) = kcross(2, 1);
                link(3) = kcross(1, 6);
                link(4) = kcross(2, 3);
            } else if (swpdir == 3) {
                link(1) = kcross(1, 2);
                link(2) = kcross(2, 3);
                link(3) = kcross(1, 6);
                link(4) = kcross(2, 7);
            } else if (swpdir == 4) {
                link(1) = kcross(1, 1);
                link(2) = kcross(2, 3);
                link(3) = kcross(1, 2);
                link(4) = kcross(2, 7);
            }
        }
        if (c4.propsl > 1) {
            for (int ilink = 1; ilink <= nlink; ++ilink) {
                if (link(ilink) > 0) {
                    c4.propsl = 1;
                }
            }
        }
    }

    if (o4.itest >= 180) {
        io.write(o4.printf,
                 "(' Points in stencil in subr SWOMPU, sweep : ',I1,"
                 "  /,'POINT( IX, IY),  INDEX,    COORDX,       COORDY')")
            << swpdir;
        for (int ic = 1; ic <= c3.icmax; ++ic) {
            if (c3.kcgrd(ic) == 1) {
                continue;
            }
            io.write(o4.printf, "(4X,I4,1X,I4,3X,I5,5X,F10.2,4X,F10.2)")
                << c3.ixcgrd(ic) << c3.iycgrd(ic) << c3.kcgrd(ic)
                << xcgrid(c3.ixcgrd(ic), c3.iycgrd(ic)) << ycgrid(c3.ixcgrd(ic), c3.iycgrd(ic));
        }
    }

    // Whether the point is a test point.
    c4.iptst = 0;
    c4.testfl = false;
    if (c4.nptst > 0) {
        for (int ii = 1; ii <= c4.nptst; ++ii) {
            if (ix != xytst(2 * ii - 1)) {
                continue;
            }
            if (iy != xytst(2 * ii)) {
                continue;
            }
            c4.iptst = ii;
            c4.testfl = true;
            if (o4.itest >= 10) {
                io.write(o4.printf,
                         "(' Test point ', I2, ', (ix,iy)', 2I5,"
                         "           ', point index ',I5,"
                         "           ', iter ', I2, ', sweep ', I1)")
                    << c4.iptst << ix + par.mxf - 2 << iy + par.myf - 2 << c3.kcgrd(1) << iter
                    << swpdir;
            }
        }
    }

    if (c4.testfl && o4.itest >= 220) {
        const int index = kgrpnt(ix, iy);
        io.write(o4.printf, "(' Action densities for IX  IY IDNX: ', 2I4, I7)")
            << ix + par.mxf - 1 << iy + par.myf - 1 << index;
        for (int is = 1; is <= msc; ++is) {
            io.write(o4.printf, "(' frequency ', I4)") << is;
            auto densities = io.write(o4.printf, "(100E12.4)");
            for (int id = 1; id <= mdc; ++id) {
                densities << ac2(id, is, index);
            }
        }
    }

    if (c4.testfl && o4.itest >= 10) {
        io.write(o4.printf, "(//,' sweep direction and node IX, IY ',3I4)")
            << swpdir << ix + par.mxf - 1 << iy + par.myf - 1;
    }

    // At an inactive point, the action density is zero. A device leaves the
    // dummy grid point's (index 1) to the CUDA backend, which clears it before
    // the sweep (CudaBackend::sweep): a diagonal's exception points would
    // otherwise clear it at once.
    const int kc = c3.kcgrd(1);
    if (kc <= 1 || compda(kc, c3.jdp2) <= c3.depmin) {
#ifdef __CUDA_ARCH__
        if (kc > 1)
#endif
        {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { ac2(id, is, kc) = 0.F; });
            compda(kc, c3.jhs) = 0.F;
        }
        return;
    }

    if (c3.kcgrd(2) <= 1) {
        return;
    }
    if (!c3.oned && c3.kcgrd(3) <= 1) {
        return;
    }

    if (c4.propsl == 3 && c3.nstatc > 0) {
        // The propagation velocities of the old time level, for the S&L
        // scheme in a nonstationary computation.
#ifdef BARRACUDA_DEVICE_FAST
        // A device gathers the group velocities that SANDL makes them from,
        // at the stencil's points 2 to 5, from the old depths' at every grid
        // point (old_group_velocities).
        old_group_velocities(c3, device_cgo1g(), cgo1_);
#else
        swapar(m, io, &compda(1, c3.jdp1), &compda(1, c3.jmudl1), kwave_, cgo_, dmw_, spcsig_);
        sproxy(m, io, cax1_, cay1_, cgo_, &spcdir(1, 2), &spcdir(1, 3), &compda(1, c3.jvx1),
               &compda(1, c3.jvy1), swpdir);
#endif
    }

    // The wave numbers, group velocities and propagation velocities of the
    // new time level at the points of the stencil. A device gathers the
    // first two, and with mud the mud's dissipation rates, from their values
    // at every grid point (swapar_gathered, dmw_gathered).
#ifdef BARRACUDA_DEVICE_FAST
    swapar_gathered(c3, &compda(1, c3.jdp2), device_kwaveg(), device_cgog(), kwave_, cgo_, dmw_);
    if (c3.imud == 1) {
        dmw_gathered(c3, device_dmwg(), dmw_);
    }
#else
    swapar(m, io, &compda(1, c3.jdp2), &compda(1, c3.jmudl2), kwave_, cgo_, dmw_, spcsig_);
#endif
    sproxy(m, io, cax_, cay_, cgo_, &spcdir(1, 2), &spcdir(1, 3), &compda(1, c3.jvx2),
           &compda(1, c3.jvy2), swpdir);
#ifdef BARRACUDA_DEVICE_FAST
    // A device's SPROXY makes only the centre's velocities; these make the
    // others where SPREDT, SORDUP and STRSXY read them.
    const float* difparam = m.m_diffr.difparam.data();
    const StencilVelocities cax_at(c3, cax_, cgo_, &spcdir(1, 2), difparam, &compda(1, c3.jvx2));
    const StencilVelocities cay_at(c3, cay_, cgo_, &spcdir(1, 3), difparam, &compda(1, c3.jvy2));
#endif

    // The geometry of a curvilinear grid.
    swgeom(m, io, rdx.data(), rdy.data(), xcgrid_, ycgrid_, swpdir);

    // The bins of the sweep, and those propagated in it.
    int idtot = 0;
    int istot = 0;
    int iddlow = 0;
    int iddtop = 0;
    int isstop = 0;
    swpsel(m, io, swpdir, idcmin_, idcmax_, cax_, cay_, &lswmat(1, 1, c3.jabin), iscmin_, iscmax_,
           idtot, istot, iddlow, iddtop, isstop, &compda(1, c3.jdp2), &compda(1, c3.jvx2),
           &compda(1, c3.jvy2), spcdir_, rdx.data(), rdy.data(), kgrpnt_);

    // The propagation velocities in spectral space.
    sprosd(m, io, spcsig_, kwave_, cas_, cad_, cgo_, &compda(1, c3.jdp2), &compda(1, c3.jdp1),
           &spcdir(1, 2), &spcdir(1, 3), &compda(1, c3.jvx2), &compda(1, c3.jvy2), &spcdir(1, 4),
           &spcdir(1, 6), &spcdir(1, 5), rdx.data(), rdy.data(), cax_, cay_, xcgrid_, ycgrid_,
           iddlow, iddtop);

    if (c4.kspher > 0 && c3.irefr != 0) {
        // The change of the turning rate on spherical coordinates.
        BARRACUDA_HOST_VIA_MODULES(m, dspher(full, io, cad_, cax_, cay_, &lswmat(1, 1, c3.jabin),
                                             ycgrid_, &spcdir(1, 2), &spcdir(1, 3)));
    }

    if (idtot > 0) {
        // SWAN reads IDWMIN, IDWMAX, WIND10 and THETAW only with wind, which
        // sets them, and never sets SMESPC or, but in WNDPAR, ETOTW: the port
        // starts them at zero.
        int idwmin = 0;
        int idwmax = 0;
        float wind10 = 0.F;
        float thetaw = 0.F;
        const float smespc = 0.F;
        float etotw = 0.F;
        // The friction velocity and the Pierson-Moskowitz frequency, also
        // without wind input.
        float ufric = 1.E-15F;
        float fpm = 1.E-15F;
        if (c3.iwind >= 1) {
            // The wind speed and direction, the PM frequency, the friction
            // velocity and the directions with wind input.
            windp1(m, io, wind10, thetaw, idwmin, idwmax, fpm, ufric, &compda(1, c3.jwx2),
                   &compda(1, c3.jwy2), anywnd_, spcdir_, &compda(1, c3.jvx2), &compda(1, c3.jvy2),
                   spcsig_, ac2_, &swmatr(1, 1, c3.jgen0), kwave_);
            if (c3.iwind != 4) {
                compda(kc, c3.justar) = ufric;
            }
        }

        // The triads' interpolation and scaling factors at the point.
        const auto& s3 = m.m_snl3;
        const int msc4d = s3.msc4d;
        const auto copy = [&](float* to_, int columns, const auto& from) {
            const fortran::ArrayView<float, 2> to(to_, {msc4d, columns});
            fortran::do_concurrent(1, msc4d, 1, columns,
                                   [&](int j, int k) { to(j, k) = from(j, kc, k); });
        };
        const auto copy_qtl1 = [&]() {
            const fortran::ArrayView<float, 2> qtl1(qtl1_, {msc4d, 2});
            fortran::do_concurrent(1, msc4d, 1, 2,
                                   [&](int j, int k) { qtl1(j, k) = s3.qtri1(j, k); });
        };
        if (c3.itriad == 1 || c3.itriad == 11) {
            copy(qtl2_, 2, s3.qtri2);
        } else if (c3.itriad == 2 || c3.itriad == 3) {
            copy_qtl1();
            copy(qtl2_, 4, s3.qtri2);
        } else if (c3.itriad == 5) {
            copy_qtl1();
            copy(qtl2_, 2, s3.qtri2);
        }

        float qbloc = 0.F;
        float ac2tot = 0.F;
        float etot = 0.F;
        float abrbot = 0.F;
        float hs = 0.F;
        float hm = 0.F;
        float kmespc = 0.F;
        float smebrk = 0.F;
        // Without breaking (ISURF 0), BRKPAR does not set KTETA, yet SINTGRL
        // passes it to FRABRE, whose QB decides whether PHILIM limits the
        // decrease of action density, so SWAN reads an undefined value. The
        // reference is built with -finit-local-zero, which makes that value
        // zero, and the port starts KTETA at zero to match.
        float kteta = 0.F;

        // The transmission and reflection coefficients and the reflection
        // source of the obstacles that cross the stencil.
        const auto obstacles = [&]() {
            if (c3.numobs == 0) {
                return;
            }
            fortran::do_concurrent(1, msc, 1, mdc, [&](int isc, int idc) {
                obredf(idc, isc, 1) = 1.F;
                obredf(idc, isc, 2) = 1.F;
                reflso(idc, isc) = 0.F;
            });
            if (swpdir == 1) {
                link(1) = cross(1, c3.kcgrd(1));
                link(2) = cross(2, c3.kcgrd(1));
            } else if (swpdir == 2) {
                link(1) = cross(1, c3.kcgrd(2));
                link(2) = cross(2, c3.kcgrd(1));
            } else if (swpdir == 3) {
                link(1) = cross(1, c3.kcgrd(2));
                link(2) = cross(2, c3.kcgrd(3));
            } else if (swpdir == 4) {
                link(1) = cross(1, c3.kcgrd(1));
                link(2) = cross(2, c3.kcgrd(3));
            }
            if (link(1) != 0 || link(2) != 0) {
                if (o4.itest >= 120) {
                    io.write(o4.printf, "(' SWOMPU:  SWPDIR POINT LINK1  LINK2 = ',4(1X,I5))")
                        << swpdir << c3.kcgrd(1) << link(1) << link(2);
                }
                BARRACUDA_HOST_VIA_MODULES(
                    m, swtrcf(full, io, &compda(1, c3.jdp2), &compda(1, c3.jwlv2),
                              &compda(1, c3.jhs), link.data(), obredf_, ac2_, reflso_, kgrpnt_,
                              xcgrid_, ycgrid_, cax_, cay_, rdx.data(), rdy.data(),
                              &lswmat(1, 1, c3.jabin), spcsig_, spcdir_, cgo_, kwave_,
                              &compda(1, c3.jhss2), &compda(1, c3.jtss2), &compda(1, c3.jdss2)));
            }
        };

        // In the first iteration of a stationary computation, which starts
        // from zero, a first estimate of the action density, made after the
        // obstacles' coefficients for a zero wave height: SWAN's GOTO 333
        // and GOTO 330.
        if (c2.icond != 4 && iter == 1 && c3.nstatc == 0) {
            compda(kc, c3.jhs) = 0.F;
            obstacles();
            spredt(m, io, swpdir, ac2_, cax_, cay_, idcmin_, idcmax_, isstop,
                   &lswmat(1, 1, c3.jabin), xcgrid_, ycgrid_, rdx.data(), rdy.data(),
                   obredf_ BARRACUDA_ON_DEVICE(, cax_at, cay_at));
        }

        // The integral parameters of the source terms.
        sintgrl(m, io, spcdir_, kwave_, ac2_, &compda(1, c3.jdp2), qbloc, &compda(1, c3.jursel),
                &compda(1, c3.jbiph), rdx.data(), rdy.data(), ac2tot, etot, abrbot,
                &compda(1, c3.jubot), hs, &compda(1, c3.jqb), hm, kmespc, smebrk, kteta,
                &compda(1, c3.jpbot), &compda(1, c3.jbotlv), &compda(1, c3.jgamma), swpdir, urmstop,
                iddlow, iddtop);
        compda(kc, c3.jhs) = hs;

        obstacles();

        // The source terms, filled into the matrix.
        if (c3.igen != 4) {
            const auto pl = [&](int j) { return &swtsda(1, 1, 1, j); };
            source(m, io, iter, ix, iy, swpdir, kwave_, spcsig_, &spcdir(1, 2), &spcdir(1, 3), ac2_,
                   &compda(1, c3.jdp2), &swmatr(1, 1, c3.jmatd), &swmatr(1, 1, c3.jmatr), abrbot,
                   kmespc, smespc, &compda(1, c3.jubot), ufric, &compda(1, c3.jvx2),
                   &compda(1, c3.jvy2), idcmin_, idcmax_, iddlow, iddtop, idwmin, idwmax, isstop,
                   pl(c3.jpwnds), pl(c3.jpwndd), pl(c3.jpwcap), pl(c3.jpbtfr), pl(c3.jpswel),
                   pl(c3.jpwbrk), pl(c3.jp4s), pl(c3.jp4d), pl(c3.jpvegt), pl(c3.jpturb),
                   pl(c3.jpmud), pl(c3.jpice), pl(c3.jpbrag), pl(c3.jptri), hs, etot, qbloc, thetaw,
                   hm, fpm, wind10, etotw, groww_, alimw_, smebrk, kteta, snlc1, dal1, dal2, dal3,
                   ue_, sa1_, sa2_, da1c_, da1p_, da1m_, da2c_, da2p_, da2m_, sfnl_, dsnl_, memnl4_,
                   wwint_, wwawg_, wwswg_, cgo_, &compda(1, c3.justar), &compda(1, c3.jzel),
                   spcdir_, anywnd_, dmw_, fbd_, membrg_, cas_, qtl1_, qtl2_, memsina_, memsinb_,
                   &swmatr(1, 1, c3.jdis0), &swmatr(1, 1, c3.jdis1), &swmatr(1, 1, c3.jgen0),
                   &swmatr(1, 1, c3.jgen1), &swmatr(1, 1, c3.jred0), &swmatr(1, 1, c3.jred1), xis,
                   &compda(1, c3.jfrc2), it, &compda(1, c3.jnpla2), &compda(1, c3.jturb2),
                   &compda(1, c3.jmudl2), &compda(1, c3.jaice2), &compda(1, c3.jhice2),
                   &compda(1, c3.jursel), &lswmat(1, 1, c3.jabin), reflso_, &compda(1, c3.jtauw),
                   &compda(1, c3.jbiph), urmstop);
        }
        if (c3.iqcm > 0 || c3.igen == 4) {
            BARRACUDA_HEAVY_VIA_MODULES(
                m,
                qcsource(full, io, &swmatr(1, 1, c3.jmatr), &swmatr(1, 1, c3.jmatd), iter, ac2_,
                         &compda(1, c3.jdp2), &compda(1, c3.jvx2), &compda(1, c3.jvy2), swpdir, ix,
                         iy, rdx.data(), rdy.data(), kwave_, cgo_, sigft_, cgft_, uxft_, uyft_,
                         memqcm_, memqcb_, &swtsda(1, 1, 1, c3.jpqcs), &swtsda(1, 1, 1, c3.jpwbrk),
                         &swmatr(1, 1, c3.jdis0), &swmatr(1, 1, c3.jdis1), &swmatr(1, 1, c3.jgen0),
                         &swmatr(1, 1, c3.jgen1), &swmatr(1, 1, c3.jred0), &swmatr(1, 1, c3.jred1),
                         spcsig_, spcdir_, idcmin_, idcmax_, isstop, &spcdir(1, 2), &spcdir(1, 3),
                         etot, hm, qbloc, smebrk, kteta, kmespc, cft_, rft_, sft_, wft_, wsave_,
                         cfd_, wfd_, wsavd_));
        }

        // The transport of action, filled into the matrix.
        action(m, io, idcmin_, idcmax_, spcsig_, ac2_, cax_, cay_, cas_, cad_,
               &swmatr(1, 1, c3.jmatl), &swmatr(1, 1, c3.jmatd), &swmatr(1, 1, c3.jmatu),
               &swmatr(1, 1, c3.jmatr), &swmatr(1, 1, c3.jmat5), &swmatr(1, 1, c3.jmat6), iscmin_,
               iscmax_, iddlow, iddtop, isstop, &lswmat(1, 1, c3.jablk), &lswmat(1, 1, c3.jabin),
               &swmatr(1, 1, c3.jlek1), ac1_, c2.dyndep, rdx.data(), rdy.data(), swpdir, ix, iy,
               ksx, ksy, xcgrid_, ycgrid_, iter, kgrpnt_, obredf_, cax1_, cay1_, spcdir_, cgo_,
               &swmatr(1, 1, c3.jtra0),
               &swmatr(1, 1, c3.jtra1) BARRACUDA_ON_DEVICE(
                   , cax_at, cay_at, cgo1_, &compda(1, c3.jvx1), &compda(1, c3.jvy1)));

        // With the matrix complete, the action densities are updated unless
        // ACUPDA is off.
        if (!c3.acupda) {
            if (c4.testfl && o4.itest >= 30) {
                io.write(o4.printf, "*") << " No update";
            }
            return;
        }

        solpre(m, io, ac2_, &swmatr(1, 1, c3.jaold), &swmatr(1, 1, c3.jmatr),
               &swmatr(1, 1, c3.jmatl), &swmatr(1, 1, c3.jmatd), &swmatr(1, 1, c3.jmatu),
               &swmatr(1, 1, c3.jmat5), &swmatr(1, 1, c3.jmat6), idcmin_, idcmax_,
               &lswmat(1, 1, c3.jabin), idtot, istot, iddlow, iddtop, isstop, spcsig_);

        if (c3.irefr == 0 && c3.itfre == 0) {
            // Without refraction and frequency shift the system is
            // diagonal.
            fortran::do_concurrent(1, msc, [&](int is) {
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    const float sp = swmatr(id, is, c3.jmatd);
                    const float temp = std::abs(sp) <= 1.E-20F ? fortran::sign(1.E-20F, sp) : sp;
                    ac2(id, is, kc) = swmatr(id, is, c3.jmatr) / temp;
                }
            });
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { swmatr(id, is, c3.jmatr) = 0.F; });
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { swmatr(id, is, c3.jmatd) = 0.F; });
        } else if ((c2.dyndep || c3.icur == 1) && c3.pnums(8) != 0.F) {
            // Implicit or explicit in frequency, implicit in direction.
            if (static_cast<int>(c3.pnums(8)) == 1) {
                // Implicit in frequency: the penta-diagonal system by SIP.
                swsip(m, io, ac2_, &swmatr(1, 1, c3.jmatd), &swmatr(1, 1, c3.jmatr),
                      &swmatr(1, 1, c3.jmatl), &swmatr(1, 1, c3.jmatu), &swmatr(1, 1, c3.jmat5),
                      &swmatr(1, 1, c3.jmat6), &swmatr(1, 1, c3.jaold), c3.pnums(12),
                      fortran::nint(c3.pnums(14)), fortran::nint(c3.pnums(13)), inocnv, iddlow,
                      iddtop, isstop, idcmin_, idcmax_);
            } else if (static_cast<int>(c3.pnums(8)) == 2 || static_cast<int>(c3.pnums(8)) == 3) {
                // Explicit in frequency, removing the energy near blocking
                // points by the CFL criterion.
                BARRACUDA_HOST_VIA_MODULES(
                    m, solmt1(full, io, idcmin_, idcmax_, ac2_, &swmatr(1, 1, c3.jmatr),
                              &swmatr(1, 1, c3.jmatd), &swmatr(1, 1, c3.jmatu),
                              &swmatr(1, 1, c3.jmatl), isstop, &lswmat(1, 1, c3.jablk), iddlow,
                              iddtop));
            }
        } else {
            // Without a current, implicit in direction only: the
            // tri-diagonal system by the Thomas algorithm.
            solmat(m, io, idcmin_, idcmax_, ac2_, &swmatr(1, 1, c3.jmatr), &swmatr(1, 1, c3.jmatd),
                   &swmatr(1, 1, c3.jmatu), &swmatr(1, 1, c3.jmatl));
        }

        const auto print_solution = [&]() {
            for (int is = 1; is <= msc; ++is) {
                const int id_min = idcmin(is);
                const int id_max = idcmax(is);
                auto line = io.write(o4.printf, "(3I4,600(1X,E12.4))");
                line << is << id_min << id_max;
                for (int iddum = id_min; iddum <= id_max; ++iddum) {
                    line << ac2(fortran::mod(iddum - 1 + mdc, mdc) + 1, is, kc);
                }
            }
        };
        if (c4.testfl && o4.itest >= 90) {
            io.write(o4.prtest, "*") << " solution vector";
            io.write(o4.prtest, "*") << " IS ID1 ID2     action densities";
            print_solution();
        }

        // Negative action densities are rescaled, in the sector computed.
        if (c3.brescl) {
            rescale(m, io, ac2_, isstop, idcmin_, idcmax_, nrscal_);
        }

        // The propagation, generation, dissipation, redistribution, leak and
        // radiation stress at the point.
        if (c3.ladds) {
            BARRACUDA_HOST_OR_DIAGNOSTIC(
                m, adddis(full, io, &compda(1, c3.jdiss), &compda(1, c3.jleak), ac2_,
                          &lswmat(1, 1, c3.jabin), &swmatr(1, 1, c3.jdis0), &swmatr(1, 1, c3.jdis1),
                          &swmatr(1, 1, c3.jgen0), &swmatr(1, 1, c3.jgen1), &swmatr(1, 1, c3.jred0),
                          &swmatr(1, 1, c3.jred1), &swmatr(1, 1, c3.jtra0), &swmatr(1, 1, c3.jtra1),
                          &swmatr(1, 1, c3.jmatl), &swmatr(1, 1, c3.jmatu), &swmatr(1, 1, c3.jmat5),
                          &swmatr(1, 1, c3.jmat6), &compda(1, c3.jdsxb), &compda(1, c3.jdsxs),
                          &compda(1, c3.jdsxw), &compda(1, c3.jdsxv), &compda(1, c3.jdsxt),
                          &compda(1, c3.jdsxm), &compda(1, c3.jdsxi), &compda(1, c3.jdsxl),
                          &compda(1, c3.jgsxw), &compda(1, c3.jgenr), &compda(1, c3.jrsxq),
                          &compda(1, c3.jrsxt), &compda(1, c3.jrsxb), &compda(1, c3.jrsxc),
                          &compda(1, c3.jreds), &compda(1, c3.jtsxg), &compda(1, c3.jtsxt),
                          &compda(1, c3.jtsxs), &compda(1, c3.jtran), &swmatr(1, 1, c3.jlek1),
                          &compda(1, c3.jrads), spcsig_));
        }

        // The limiter of the change of the spectrum.
        if (c3.pnums(20) < 100.F) {
            if (c3.iwind != 4 || c3.nstatc != 1) {
                philim(m, ac2_, &swmatr(1, 1, c3.jaold), cgo_, kwave_, spcsig_,
                       &lswmat(1, 1, c3.jabin), islmin_, nflim_, qbloc);
            } else {
                // Hersbach and Janssen (1999).
                BARRACUDA_HOST_VIA_MODULES(m, hjlim(full, ac2_, &swmatr(1, 1, c3.jaold), cgo_,
                                                    kwave_, spcsig_, &lswmat(1, 1, c3.jabin),
                                                    islmin_, nflim_, qbloc, &compda(1, c3.justar)));
            }
        }

        // First and second generation: the action density limited to the
        // saturation spectrum of SWIND.
        if (c3.iwind == 1 || c3.iwind == 2) {
            windp3(m, io, isstop, alimw_, ac2_, groww_, idcmin_, idcmax_);
        }

        if (c4.testfl && o4.itest >= 70) {
            io.write(o4.printf, "*") << " action densities after adaptations";
            io.write(o4.prtest, "*") << " IS ID1 ID2     action densities";
            print_solution();
        }
    }
}

}  // namespace barracuda::swan
