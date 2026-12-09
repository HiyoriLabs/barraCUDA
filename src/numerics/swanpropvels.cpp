// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanPropvelS.ftn90.

#include "numerics/swanpropvels.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swanpropvels(model::Sweep& m, fortran::Io& io, float* cad_, float* cas_,
                               const float* ux2_, const float* uy2_, const float* dep1_,
                               const float* dep2_, const float* cax_, const float* cay_,
                               const float* kwave_, const float* cgo_, const float* spcsig_,
                               int iddlow, int iddtop, const float* ecos_, const float* esin_,
                               const float* coscos_, const float* sincos_, const float* sinsin_,
                               const float* rdx_, const float* rdy_, float dhdx, float dhdy,
                               const float* dkdx_, const float* dkdy_, float duxdx, float duxdy,
                               float duydx, float duydy) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanPropvelS");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& d = m.m_diffr;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    const int nverts = g.nverts();
    const fortran::ArrayView<float, 2> cad(cad_, {mdc, msc});
    const fortran::ArrayView<float, 2> cas(cas_, {mdc, msc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, icmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, icmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, icmax});
    const fortran::ArrayView<const float, 1> coscos(coscos_, {mdc});
    const fortran::ArrayView<const float, 1> dep1(dep1_, {nverts});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<const float, 1> dkdx(dkdx_, {msc});
    const fortran::ArrayView<const float, 1> dkdy(dkdy_, {msc});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, icmax});
    const fortran::ArrayView<const float, 1> sincos(sincos_, {mdc});
    const fortran::ArrayView<const float, 1> sinsin(sinsin_, {mdc});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {nverts});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {nverts});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {2});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {2});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { cad(id, is) = 0.F; });
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { cas(id, is) = 0.F; });

    // no frequency shift and no refraction
    if ((c3.itfre == 0 || (!c2.dyndep && c3.icur == 0)) && c3.irefr == 0) {
        return;
    }

    fortran::Fixed<float, 3> cd;
    fortran::Fixed<float, 10> cs;

    const int iv1 = g.vs(1);
    const int iv2 = g.vs(2);
    const int iv3 = g.vs(3);

    fortran::Fixed<float, 3> dloc;
    dloc(1) = dep2(iv1);
    dloc(2) = dep2(iv2);
    dloc(3) = dep2(iv3);

    // a dry vertex in the stencil
    if (dloc(1) <= c3.depmin || dloc(2) <= c3.depmin || dloc(3) <= c3.depmin) {
        return;
    }

    // the frequency shift
    if (c3.itfre != 0 && (c2.dyndep || c3.icur != 0)) {
        // the depth's change in time; RDTIM is double precision
        if (c2.dyndep) {
            cs(2) = static_cast<float>(static_cast<double>(dep2(iv1) - dep1(iv1)) * c2.rdtim);
        }

        // the current over the depth's gradient
        if (c3.icur != 0) {
            cs(3) = ux2(iv1) * dhdx;
            cs(4) = uy2(iv1) * dhdy;
        }

        // Each frequency on one lane, which keeps the directions a range of
        // more than MDC passes twice. CS(1) and CS(5) to CS(10) are the
        // lane's own, which nothing reads after the loop.
        fortran::do_concurrent(1, msc, [&](int is) {
            // SwanPropvelS.f90:194: minss, 30. the source.
            const float kd = fortran::minss(kwave(is, 1) * dep2(iv1), 30.F);

            cs(1) = (kwave(is, 1) * spcsig(is)) / math::sinh(2.F * kd);
            cs(5) = -(cgo(is, 1) * kwave(is, 1));
            if (c3.idiffr != 0) {
                cs(5) = cs(5) * d.difparam(iv1);
            }

            cs(6) = cs(1) * cs(2);
            cs(7) = cs(1) * (cs(3) + cs(4));
            cs(8) = cs(5) * duxdx;
            cs(9) = cs(5) * (duxdy + duydx);
            cs(10) = cs(5) * duydy;

            for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                cas(id, is) = cs(6);
                if (c3.icur != 0) {
                    cas(id, is) =
                        (((cas(id, is) + cs(7)) + (coscos(id) * cs(8))) + (sincos(id) * cs(9))) +
                        (sinsin(id) * cs(10));
                }
            }
        });

        // the Courant number of cas
        if (static_cast<int>(c3.pnums(33)) == 1) {
            const float alpha = c3.pnums(34);

            fortran::do_concurrent(1, msc, [&](int is) {
                const float fac2 = (alpha * c3.frintf) * spcsig(is);

                for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                    const float fac = fac2 * (std::abs((rdx(1) + rdx(2)) * cax(id, is, 1)) +
                                              std::abs((rdy(1) + rdy(2)) * cay(id, is, 1)));

                    if (std::abs(cas(id, is)) > fac) {
                        cas(id, is) = (cas(id, is) * fac) / std::abs(cas(id, is));
                    }
                }
            });
        }
    }

    // refraction
    if (c3.irefr != 0) {
        // Each frequency on one lane, as above; CD is the lane's own.
        fortran::do_concurrent(1, msc, [&](int is) {
            if (static_cast<int>(c3.pnums(32)) == 0) {
                // from the depth's gradient
                // SwanPropvelS.f90:250: minss, 30. the source.
                const float kd = fortran::minss(kwave(is, 1) * dep2(iv1), 30.F);

                cd(1) = spcsig(is) / math::sinh(2.F * kd);

                cd(2) = cd(1) * dhdx;
                cd(3) = cd(1) * dhdy;
            } else {
                // from the wave numbers' gradient
                cd(1) = -(cgo(is, 1) / kwave(is, 1));

                cd(2) = cd(1) * dkdx(is);
                cd(3) = cd(1) * dkdy(is);
            }

            for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                cad(id, is) = (esin(id) * cd(2)) - (ecos(id) * cd(3));
                if (c3.idiffr != 0) {
                    cad(id, is) = ((cad(id, is) * d.difparam(iv1)) -
                                   ((d.difpardx(iv1) * cgo(is, 1)) * esin(id))) +
                                  ((d.difpardy(iv1) * cgo(is, 1)) * ecos(id));
                }
                if (c3.icur != 0) {
                    cad(id, is) =
                        ((cad(id, is) + (sincos(id) * (duxdx - duydy))) + (sinsin(id) * duydx)) -
                        (coscos(id) * duxdy);
                }
            }
        });

        // the earth's curvature in spherical coordinates
        if (c4.kspher > 0) {
            cd(1) = math::tan(c3.degrad * (g.y(iv1) + c2.yoffs)) / c4.rearth;

            fortran::do_concurrent(1, mdc, [&](int id) {
                cd(2) = cd(1) * ecos(id);
                for (int is = 1; is <= msc; ++is) {
                    cad(id, is) =
                        cad(id, is) -
                        (cd(2) * ((cax(id, is, 1) * ecos(id)) + (cay(id, is, 1) * esin(id))));
                }
            });
        }

        // the limiter at low frequencies
        if (static_cast<int>(c3.pnums(29)) == 1) {
            const float frlim = c3.pi2 * c3.pnums(26);
            const float pp = c3.pnums(27);

            fortran::do_concurrent(1, msc, [&](int is) {
                // SwanPropvelS.f90:301: minss, 1. the source.
                const float fac = fortran::minss(math::pow(spcsig(is) / frlim, pp), 1.F);

                for (int id = 1; id <= mdc; ++id) {
                    cad(id, is) = fac * cad(id, is);
                }
            });
        }

        // the Courant number of cad
        if (static_cast<int>(c3.pnums(35)) == 1) {
            const float alpha = c3.pnums(36);

            const float fac2 = alpha * c3.ddir;

            fortran::do_concurrent(1, msc, [&](int is) {
                for (int iddum = iddlow - 1; iddum <= iddtop + 1; ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                    const float fac = fac2 * (std::abs((rdx(1) + rdx(2)) * cax(id, is, 1)) +
                                              std::abs((rdy(1) + rdy(2)) * cay(id, is, 1)));

                    if (std::abs(cad(id, is)) > fac) {
                        cad(id, is) = (cad(id, is) * fac) / std::abs(cad(id, is));
                    }
                }
            });
        }
    }
}

}  // namespace barracuda::swan
