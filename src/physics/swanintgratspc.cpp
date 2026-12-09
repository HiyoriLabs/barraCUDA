// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanIntgratSpc.f90.

#include "physics/swanintgratspc.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWANINTGRATSPC for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep. nvcc
// makes no device code of the host's instance, whose calls of host code it
// needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD float swanintgratspc_body(M& m, fortran::Io& io, float p, float fmin, float fmax,
                                       const float* spcsig_, const float* theta_,
                                       const float* wpar_, const float* ecs_, float uloc,
                                       float vloc, const float* acloc_, int itype) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanIntgratSpc");
    }
    const model::Swcomm3& c = m.swcomm3;
    const int msc = c.msc;
    const int mdc = c.mdc;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> theta(theta_, {mdc});
    const fortran::ArrayView<const float, 1> wpar(wpar_, {msc});
    const fortran::ArrayView<const float, 1> ecs(ecs_, {mdc});
    const fortran::ArrayView<const float, 2> acloc(acloc_, {mdc, msc});
    const float alcq = m.swcomm1.alcq;

    const float q = p + 1.F;
    float pmom = 0.F;
    if (itype == 1) {
        for (int is = 2; is <= msc; ++is) {
            const float ds = spcsig(is) - spcsig(is - 1);
            float cia = 0.F;
            float cib = 0.F;
            if (spcsig(is - 1) >= fmin && spcsig(is) <= fmax) {
                cia = (0.5F * math::pow(spcsig(is - 1), q)) * ds;
                cib = (0.5F * math::pow(spcsig(is), q)) * ds;
            } else if (spcsig(is) > fmax) {
                const float dsf = fmax - spcsig(is - 1);
                cib = ((0.5F * math::pow(fmax, q)) * (dsf * dsf)) / ds;
                cia = ((0.5F * (math::pow(spcsig(is - 1), q) + math::pow(fmax, q))) * dsf) - cib;
            } else if (spcsig(is) > fmin) {
                const float dsf = spcsig(is) - fmin;
                cia = ((0.5F * math::pow(fmin, q)) * (dsf * dsf)) / ds;
                cib = ((0.5F * (math::pow(spcsig(is), q) + math::pow(fmin, q))) * dsf) - cia;
            } else {
                cia = 0.F;
                cib = 0.F;
            }
            for (int id = 1; id <= mdc; ++id) {
                const float ead = cia * acloc(id, is - 1) + cib * acloc(id, is);
                pmom = pmom + (ead * ecs(id)) * c.ddir;
            }
            if (spcsig(is) > fmax) {
                break;
            }
        }
        if (fmax > spcsig(msc)) {
            if (msc > 3) {
                if (c.pwtail(1) <= q) {
                    msgerr(m, io, 2, " power of moment is too large compared to tail power");
                    return -999.F;
                }
                const float ftail = 1.F / (c.pwtail(1) - q);
                float ctail = 0.F;
                if (fmax > 100.F) {
                    ctail = 0.F;
                } else {
                    ctail = math::pow(fmax, q) * math::pow(spcsig(msc) / fmax, c.pwtail(1));
                }
                for (int id = 1; id <= mdc; ++id) {
                    const float ehfr = (acloc(id, msc) * spcsig(msc)) * ecs(id);
                    pmom = pmom + ((ehfr * (math::pow(spcsig(msc), q) - ctail)) * c.ddir) * ftail;
                }
            }
        }
    } else if (itype == 2) {
        for (int id = 1; id <= mdc; ++id) {
            const float us =
                uloc * math::cos(theta(id) + alcq) + vloc * math::sin(theta(id) + alcq);
            for (int is = 2; is <= msc; ++is) {
                const float ds = spcsig(is) - spcsig(is - 1);
                float omeg1 = spcsig(is - 1) + wpar(is - 1) * us;
                float omeg2 = spcsig(is) + wpar(is) * us;
                float cia = 0.F;
                float cib = 0.F;
                if (spcsig(is - 1) >= fmin && spcsig(is) <= fmax) {
                    cia = ((0.5F * math::pow(omeg1, p)) * spcsig(is - 1)) * ds;
                    cib = ((0.5F * math::pow(omeg2, p)) * spcsig(is)) * ds;
                } else if (spcsig(is) > fmax) {
                    const float dsf = fmax - spcsig(is - 1);
                    omeg2 = fmax + ((wpar(is) * dsf + wpar(is - 1) * (ds - dsf)) * us) / ds;
                    cib = (((0.5F * math::pow(omeg2, p)) * fmax) * (dsf * dsf)) / ds;
                    cia = ((0.5F *
                            (math::pow(omeg1, p) * spcsig(is - 1) + math::pow(omeg2, p) * fmax)) *
                           dsf) -
                          cib;
                } else if (spcsig(is) > fmin) {
                    const float dsf = spcsig(is) - fmin;
                    omeg1 = fmin + ((wpar(is - 1) * dsf + wpar(is) * (ds - dsf)) * us) / ds;
                    cia = (((0.5F * math::pow(omeg1, p)) * fmin) * (dsf * dsf)) / ds;
                    cib =
                        ((0.5F * (math::pow(omeg2, p) * spcsig(is) + math::pow(omeg1, p) * fmin)) *
                         dsf) -
                        cia;
                } else {
                    cia = 0.F;
                    cib = 0.F;
                }
                const float ead = cia * acloc(id, is - 1) + cib * acloc(id, is);
                pmom = pmom + (ead * ecs(id)) * c.ddir;
                if (spcsig(is) > fmax) {
                    break;
                }
            }
        }
        if (fmax > spcsig(msc)) {
            if (msc > 3) {
                const float ftail = 1.F / (c.pwtail(1) - 1.F);
                float ctail = 0.F;
                if (fmax > 100.F) {
                    ctail = 0.F;
                } else {
                    ctail = math::pow(fmax, q) * math::pow(spcsig(msc) / fmax, c.pwtail(1));
                }
                for (int id = 1; id <= mdc; ++id) {
                    const float us =
                        uloc * math::cos(theta(id) + alcq) + vloc * math::sin(theta(id) + alcq);
                    const float omeg2 = spcsig(msc) + wpar(msc) * us;
                    const float ehfr = (acloc(id, msc) * spcsig(msc)) * ecs(id);
                    pmom = pmom +
                           ((ehfr * (math::pow(omeg2, p) * spcsig(msc) - ctail)) * c.ddir) * ftail;
                }
            }
        }
    } else if (itype == 3 || itype == 4) {
        for (int is = 2; is <= msc; ++is) {
            const float ds = spcsig(is) - spcsig(is - 1);
            float cia = 0.F;
            float cib = 0.F;
            if (spcsig(is - 1) >= fmin && spcsig(is) <= fmax) {
                cia = ((0.5F * math::pow(wpar(is - 1), p)) * spcsig(is - 1)) * ds;
                cib = ((0.5F * math::pow(wpar(is), p)) * spcsig(is)) * ds;
            } else if (spcsig(is) > fmax) {
                const float dsf = fmax - spcsig(is - 1);
                const float wloc = (wpar(is) * dsf + wpar(is - 1) * (ds - dsf)) / ds;
                cib = (((0.5F * math::pow(wloc, p)) * fmax) * (dsf * dsf)) / ds;
                cia = ((0.5F *
                        (math::pow(wpar(is - 1), p) * spcsig(is - 1) + math::pow(wloc, p) * fmax)) *
                       dsf) -
                      cib;
            } else if (spcsig(is) > fmin) {
                const float dsf = spcsig(is) - fmin;
                const float wloc = (wpar(is - 1) * dsf + wpar(is) * (ds - dsf)) / ds;
                cia = (((0.5F * math::pow(wloc, p)) * fmin) * (dsf * dsf)) / ds;
                cib = ((0.5F * (math::pow(wpar(is), p) * spcsig(is) + math::pow(wloc, p) * fmin)) *
                       dsf) -
                      cia;
            } else {
                cia = 0.F;
                cib = 0.F;
            }
            for (int id = 1; id <= mdc; ++id) {
                const float ead = cia * acloc(id, is - 1) + cib * acloc(id, is);
                pmom = pmom + (ead * ecs(id)) * c.ddir;
            }
            if (spcsig(is) > fmax) {
                break;
            }
        }
        if (fmax > spcsig(msc)) {
            if (msc > 3) {
                const float ftail = 1.F / (c.pwtail(1) - 1.F);
                float ctail = 0.F;
                if (fmax > 100.F) {
                    ctail = 0.F;
                } else if (itype == 3) {
                    ctail = (math::pow(1.F / c.grav, p) * math::pow(fmax, 2.F * p + 1.F)) *
                            math::pow(spcsig(msc) / fmax, c.pwtail(1));
                } else {
                    ctail = (math::pow(0.5F * c.grav, p) * math::pow(fmax, 1.F - p)) *
                            math::pow(spcsig(msc) / fmax, c.pwtail(1));
                }
                for (int id = 1; id <= mdc; ++id) {
                    const float ehfr = (acloc(id, msc) * spcsig(msc)) * ecs(id);
                    pmom =
                        pmom +
                        ((ehfr * (math::pow(wpar(msc), p) * spcsig(msc) - ctail)) * c.ddir) * ftail;
                }
            }
        }
    }
    return pmom;
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, so that on a device its powers, which SSURF's two calls would
// inline, weigh on neither the sweep's registers nor its local memory.
__attribute__((noinline)) BARRACUDA_HD float swanintgratspc(
    model::Sweep& m, fortran::Io& io, float p, float fmin, float fmax, const float* spcsig_,
    const float* theta_, const float* wpar_, const float* ecs_, float uloc, float vloc,
    const float* acloc_, int itype) {
    return swanintgratspc_body(m, io, p, fmin, fmax, spcsig_, theta_, wpar_, ecs_, uloc, vloc,
                               acloc_, itype);
}
#endif

float swanintgratspc(model::Modules& m, fortran::Io& io, float p, float fmin, float fmax,
                     const float* spcsig_, const float* theta_, const float* wpar_,
                     const float* ecs_, float uloc, float vloc, const float* acloc_, int itype) {
    return swanintgratspc_body(m, io, p, fmin, fmax, spcsig_, theta_, wpar_, ecs_, uloc, vloc,
                               acloc_, itype);
}

}  // namespace barracuda::swan
