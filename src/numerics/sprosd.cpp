// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/sprosd.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sprosd(model::Sweep& m, fortran::Io& io, const float* spcsig_,
                         const float* kwave_, float* cas_, float* cad_, const float* cgo_,
                         const float* dep2_, const float* dep1_, const float* ecos_,
                         const float* esin_, const float* ux2_, const float* uy2_,
                         const float* coscos_, const float* sinsin_, const float* sincos_,
                         const float* rdx_, const float* rdy_, const float* cax_, const float* cay_,
                         const float* xcgrid_, const float* ycgrid_, int iddlow, int iddtop) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SPROSD");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<float, 3> cas(cas_, {mdc, msc, micmax});
    const fortran::ArrayView<float, 3> cad(cad_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> dep1(dep1_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 1> coscos(coscos_, {mdc});
    const fortran::ArrayView<const float, 1> sinsin(sinsin_, {mdc});
    const fortran::ArrayView<const float, 1> sincos(sincos_, {mdc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    float cast2 = 0.F;
    float cast3 = 0.F;
    float cast4 = 0.F;

    float dhdx = 0.F;
    float dhdy = 0.F;

    const int kcg1 = c3.kcgrd(1);
    const int kcg2 = c3.kcgrd(2);
    const int kcg3 = c3.kcgrd(3);
    const int kcg4 = c3.kcgrd(4);
    const int kcg5 = c3.kcgrd(5);

    // Refraction and frequency shift are not defined next to land points.
    if (kcg1 == 1 || dep1(kcg1) <= c3.depmin || kcg2 == 1 || dep1(kcg2) <= c3.depmin || kcg3 == 1 ||
        dep1(kcg3) <= c3.depmin || kcg4 == 1 || dep1(kcg4) <= c3.depmin || kcg5 == 1 ||
        dep1(kcg5) <= c3.depmin) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
            cad(id, is, 1) = 0.F;
            cas(id, is, 1) = 0.F;
        });
        return;
    }

    const int ix1 = c3.ixcgrd(1);
    const int iy1 = c3.iycgrd(1);

    const float dloc1 = dep2(kcg1);
    const float dloc2 = dep2(kcg2);
    const float dloc3 = dep2(kcg3);
    const float dloc4 = dep2(kcg4);
    const float dloc5 = dep2(kcg5);

    float uxloc1 = 0.F;
    float uxloc2 = 0.F;
    float uxloc3 = 0.F;
    float uxloc4 = 0.F;
    float uxloc5 = 0.F;
    float uyloc1 = 0.F;
    float uyloc2 = 0.F;
    float uyloc3 = 0.F;
    float uyloc4 = 0.F;
    float uyloc5 = 0.F;
    if (c3.icur == 1) {
        uxloc1 = ux2(kcg1);
        uxloc2 = ux2(kcg2);
        uxloc3 = ux2(kcg3);
        uxloc4 = ux2(kcg4);
        uxloc5 = ux2(kcg5);

        uyloc1 = uy2(kcg1);
        uyloc2 = uy2(kcg2);
        uyloc3 = uy2(kcg3);
        uyloc4 = uy2(kcg4);
        uyloc5 = uy2(kcg5);
    }

    if (testfl && itest >= 100) {
        io.write(m.ocpcomm4.printf, "(' test SPROSD, location:',2I5,2e12.4,', depth:',F9.2)")
            << ix1 + m.m_parall.mxf - 2 << iy1 + m.m_parall.myf - 2 << xcgrid(ix1, iy1) + c2.xoffs
            << ycgrid(ix1, iy1) + c2.yoffs << dloc1;
    }

    float duxdx = 0.F;
    float duydy = 0.F;
    float duydx = 0.F;
    float duxdy = 0.F;

    // Centred differences: x and y derivatives from points 5 - 2 and 4 - 3.
    dhdx = ((0.5F * rdx(1)) * (dloc5 - dloc2)) + ((0.5F * rdx(2)) * (dloc4 - dloc3));
    dhdy = ((0.5F * rdy(1)) * (dloc5 - dloc2)) + ((0.5F * rdy(2)) * (dloc4 - dloc3));

    if (c3.icur == 1 && c3.iqcm == 0) {
        duxdx = ((0.5F * rdx(1)) * (uxloc5 - uxloc2)) + ((0.5F * rdx(2)) * (uxloc4 - uxloc3));
        duxdy = ((0.5F * rdy(1)) * (uxloc5 - uxloc2)) + ((0.5F * rdy(2)) * (uxloc4 - uxloc3));
        duydx = ((0.5F * rdx(1)) * (uyloc5 - uyloc2)) + ((0.5F * rdx(2)) * (uyloc4 - uyloc3));
        duydy = ((0.5F * rdy(1)) * (uyloc5 - uyloc2)) + ((0.5F * rdy(2)) * (uyloc4 - uyloc3));

        cast3 = uxloc1 * dhdx;
        cast4 = uyloc1 * dhdy;
    } else {
        duxdx = 0.F;
        duxdy = 0.F;
        duydx = 0.F;
        duydy = 0.F;
        cast3 = 0.F;
        cast4 = 0.F;
    }

    if (testfl && itest >= 100) {
        if (c3.icur == 1) {
            io.write(m.ocpcomm4.printf, "(10X, 'UX:',3(1X,F8.3),/, 10X, 'UY:',3(1X,F8.3))")
                << uxloc1 << uxloc2 << uxloc3 << uyloc1 << uyloc2 << uyloc3;
        }
        io.write(m.ocpcomm4.printf, "(10X, 'RDX etc.:',4(1X,E12.4))")
            << rdx(1) << rdx(2) << rdy(1) << rdy(2);
        io.write(m.ocpcomm4.printf, "(10x, 'DHDX,DHDY:',2(1X,E12.4))") << dhdx << dhdy;
    }

    if (c3.nstatc == 0 || !c2.dyndep) {
        cast2 = 0.F;
    } else {
        // The depth's rate of change; RDTIM is double precision.
        cast2 = static_cast<float>(static_cast<double>(dloc1 - dep1(kcg1)) * c2.rdtim);
    }

    fortran::do_concurrent(1, msc, [&](int is) {
        const float kloc2 = kwave(is, 2);
        const float kloc3 = kwave(is, 3);
        const float kloc4 = kwave(is, 4);
        const float kloc5 = kwave(is, 5);

        const float cgloc1 = cgo(is, 1);

        const float cloc1 = spcsig(is) / kwave(is, 1);
        const float cloc2 = spcsig(is) / kloc2;
        const float cloc3 = spcsig(is) / kloc3;
        const float cloc4 = spcsig(is) / kloc4;
        const float cloc5 = spcsig(is) / kloc5;

        const float dcdx =
            ((0.5F * rdx(1)) * (cloc5 - cloc2)) + ((0.5F * rdx(2)) * (cloc4 - cloc3));
        const float dcdy =
            ((0.5F * rdy(1)) * (cloc5 - cloc2)) + ((0.5F * rdy(2)) * (cloc4 - cloc3));

        float kd1 = kwave(is, 1) * dloc1;
        if (kd1 > 30.0F) {
            kd1 = 30.F;
        }
        const float vlsinh = math::sinh(2.F * kd1);
        const float coef = spcsig(is) / vlsinh;
        const float cast1 = kwave(is, 1) * coef;
        const float cast5 = cgo(is, 1) * kwave(is, 1);

        for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            // Set only for PNUMS(32) 0 or 1; SWAN leaves it undefined otherwise.
            float cad_tmp = 0.F;
            if (static_cast<int>(c3.pnums(32)) == 0) {
                // From the depth gradient.
                cad_tmp = coef * ((esin(id) * dhdx) - (ecos(id) * dhdy));
            } else if (static_cast<int>(c3.pnums(32)) == 1) {
                // From the phase velocity gradient.
                cad_tmp = (cgloc1 / cloc1) * ((esin(id) * dcdx) - (ecos(id) * dcdy));
            }

            if (c3.icur == 0) {
                cas(id, is, 1) = cast1 * cast2;
                cad(id, is, 1) = cad_tmp;

                if (c3.idiffr == 1) {
                    const auto& d = m.m_diffr;
                    cad(id, is, 1) = ((d.difparam(kcg1) * cad(id, is, 1)) -
                                      ((d.difpardx(kcg1) * cgo(is, 1)) * esin(id))) +
                                     ((d.difpardy(kcg1) * cgo(is, 1)) * ecos(id));
                }
            } else {
                const float shear =
                    ((coscos(id) * duxdx) + (sincos(id) * (duxdy + duydx))) + (sinsin(id) * duydy);
                if (c3.idiffr == 0) {
                    cas(id, is, 1) = (cast1 * ((cast2 + cast3) + cast4)) - (cast5 * shear);

                    cad(id, is, 1) =
                        ((cad_tmp + (sincos(id) * (duxdx - duydy))) + (sinsin(id) * duydx)) -
                        (coscos(id) * duxdy);
                } else if (c3.idiffr == 1) {
                    const auto& d = m.m_diffr;
                    cas(id, is, 1) =
                        (cast1 * ((cast2 + cast3) + cast4)) - ((d.difparam(kcg1) * cast5) * shear);

                    cad(id, is, 1) = (((((d.difparam(kcg1) * cad_tmp) -
                                         ((d.difpardx(kcg1) * cgo(is, 1)) * esin(id))) +
                                        ((d.difpardy(kcg1) * cgo(is, 1)) * ecos(id))) +
                                       (sincos(id) * (duxdx - duydy))) +
                                      (sinsin(id) * duydx)) -
                                     (coscos(id) * duxdy);
                }
            }
        }
    });

    if (c3.itfre == 0) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { cas(id, is, 1) = 0.0F; });
    }

    if (c3.irefr == 0) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { cad(id, is, 1) = 0.0F; });
    }

    // Limit Ctheta in a frequency range.
    if (static_cast<int>(c3.pnums(29)) == 1) {
        const float frlim = c3.pi2 * c3.pnums(26);
        const float pp = c3.pnums(27);
        fortran::do_concurrent(1, msc, [&](int is) {
            // swancom5.f:1671: minss, 1. the source.
            const float fac = fortran::minss(math::pow(spcsig(is) / frlim, pp), 1.F);
            for (int id = 1; id <= mdc; ++id) {
                cad(id, is, 1) = fac * cad(id, is, 1);
            }
        });
    }

    // Limit Csigma by the Courant number.
    if (static_cast<int>(c3.pnums(33)) == 1) {
        const float alpha = c3.pnums(34);
        fortran::do_concurrent(1, msc, [&](int is) {
            float fac2 = 0.F;
            if (c3.lsrfb && m.swaniem.ntf > 0 && !m.swaniem.sflog) {
                fac2 = ((alpha * 2.F) * c3.pi) * m.swaniem.dfiem;
            } else {
                fac2 = (alpha * c3.frintf) * spcsig(is);
            }
            for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float fac = fac2 * (std::abs((rdx(1) + rdx(2)) * cax(id, is, 1)) +
                                          std::abs((rdy(1) + rdy(2)) * cay(id, is, 1)));
                if (std::abs(cas(id, is, 1)) > fac) {
                    cas(id, is, 1) = (cas(id, is, 1) * fac) / std::abs(cas(id, is, 1));
                }
            }
        });
    }

    // Limit Ctheta by the Courant number.
    if (static_cast<int>(c3.pnums(35)) == 1) {
        const float alpha = c3.pnums(36);
        const float fac2 = alpha * c3.ddir;
        fortran::do_concurrent(1, msc, [&](int is) {
            for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float fac = fac2 * (std::abs((rdx(1) + rdx(2)) * cax(id, is, 1)) +
                                          std::abs((rdy(1) + rdy(2)) * cay(id, is, 1)));
                if (std::abs(cad(id, is, 1)) > fac) {
                    cad(id, is, 1) = (cad(id, is, 1) * fac) / std::abs(cad(id, is, 1));
                }
            }
        });
    }

    if (testfl && itest >= 140) {
        if (c2.dyndep || c3.icur > 0) {
            io.write(m.ocpcomm4.printf, "*") << " IS ID1 ID2        values of CAS";
            for (int is = 1; is <= msc; ++is) {
                const int id1 = iddlow - 1;
                const int id2 = iddtop + 1;
                auto write = io.write(m.ocpcomm4.printf, "(3I4, 2X, 600E12.4)");
                write << is << id1 << id2;
                for (int iddum = id1; iddum <= id2; ++iddum) {
                    write << cas(fortran::mod(iddum - 1 + mdc, mdc) + 1, is, 1);
                }
            }
        }
        io.write(m.ocpcomm4.printf, "*") << " IS ID1 ID2        values of CAD";
        for (int is = 1; is <= msc; ++is) {
            const int id1 = iddlow - 1;
            const int id2 = iddtop + 1;
            auto write = io.write(m.ocpcomm4.printf, "(3I4, 2X, 600E12.4)");
            write << is << id1 << id2;
            for (int iddum = id1; iddum <= id2; ++iddum) {
                write << cad(fortran::mod(iddum - 1 + mdc, mdc) + 1, is, 1);
            }
        }
    }
}

}  // namespace barracuda::swan
