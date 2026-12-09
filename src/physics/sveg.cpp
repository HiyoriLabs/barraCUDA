// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.f.

#include "physics/sveg.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/sweep_arrays.hpp"

namespace barracuda::swan {

namespace {

// SVEG for the module type M: model::Modules on the host, whose instance is
// the host's SVEG, and model::Sweep on a device. model::genarr gives either
// the arrays of M_GENARR that SVEG reads. nvcc makes no device code of the
// host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sveg_body(M& m, fortran::Io& io, const float* dep2_, float* imatda_, float etot,
                            float smebrk, const float* kwave_, float kmespc, float* plvegt_,
                            const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                            const float* npla2_) {
    constexpr int nip = 20;
    constexpr float alfu = 1.F;

    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& genarr = model::genarr(m);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, model::Swcomm3::mdisp});
    const fortran::ArrayView<float, 3> plvegt(plvegt_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<const float, 1> npla2(npla2_, {c3.mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const auto& layh = genarr.layh;
    const auto& vegdrl = genarr.vegdrl;
    const auto& vegdil = genarr.vegdil;
    const auto& vegnsl = genarr.vegnsl;
    const auto& spcsig = genarr.spcsig;
    const auto& ac2 = genarr.ac2;
    const int kcgrd = c3.kcgrd(1);

    // SWAN leaves DCIP above ISSTOP unset, and SVEGET too for IVEG other than
    // 1 and 2; both are zero here. Only the ITEST output can show it.
    fortran::Automatic<float, 2> dcip({fortran::Bounds(0, nip), fortran::Bounds(msc)});
    fortran::Automatic<float, 1> fdd({msc});
    fortran::Automatic<float, 1> sveget({msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SVEG");
    }

    float slayh = 0.F;
    for (int il = 1; il <= c3.ilmax; ++il) {
        slayh = slayh + layh(il);
    }

    if (c3.iveg == 1) {
        // Suzuki et al. (2011).
        const float kd = kmespc * dep2(kcgrd);
        if (kd > 10.F) {
            return;
        }
        float c = (3.F * kmespc) * fortran::powi<3>(math::cosh(kd));
        float sveg1 =
            (((math::sqrt(2.F / c3.pi) * (c3.grav * c3.grav)) * fortran::powi<3>(kmespc / smebrk)) *
             math::sqrt(etot)) /
            c;
        if (m.swcomm2.varnpl) {
            sveg1 = sveg1 * npla2(kcgrd);
        }

        float kvegh = 0.F;
        c = 0.F;
        float d = 0.F;
        float sveg2 = 0.F;

        // The difference of sinh**3 + 3 sinh between the bottom and the top
        // of a layer of height h at kvegh, the top.
        const auto layer = [&](float h) {
            kvegh = kvegh + (kmespc * h);
            const float sinhk = math::sinh(kvegh);
            float a = c;
            float b = d;
            c = fortran::powi<3>(sinhk);
            d = 3.F * sinhk;
            a = c - a;
            b = d - b;
            return a + b;
        };

        if (dep2(kcgrd) > slayh) {
            for (int il = 1; il <= c3.ilmax; ++il) {
                const float ab = layer(layh(il));
                sveg2 = sveg2 + (((vegdrl(il) * vegdil(il)) * vegnsl(il)) * ab);
            }
        } else if (dep2(kcgrd) < layh(1)) {
            const float sinhk = math::sinh(kd);
            const float a = fortran::powi<3>(sinhk);
            const float b = 3.F * sinhk;
            sveg2 = ((vegdrl(1) * vegdil(1)) * vegnsl(1)) * (a + b);
        } else {
            float slayh1 = 0.F;
            float slayh2 = 0.F;
            for (int il = 1; il <= c3.ilmax; ++il) {
                slayh1 = slayh1 + layh(il);
                if (dep2(kcgrd) <= slayh1) {
                    for (int ik = 1; ik <= il - 1; ++ik) {
                        slayh2 = slayh2 + layh(ik);
                    }
                    const float layprt = dep2(kcgrd) - slayh2;
                    for (int ik = 1; ik <= il - 1; ++ik) {
                        const float ab = layer(layh(ik));
                        sveg2 = sveg2 + (((vegdrl(ik) * vegdil(ik)) * vegnsl(ik)) * ab);
                    }
                    const float ab = layer(layprt);
                    sveg2 = sveg2 + (((vegdrl(il) * vegdil(il)) * vegnsl(il)) * ab);
                    break;
                }
            }
        }

        sveget.fill(sveg1 * sveg2);

    } else if (c3.iveg == 2) {
        // Jacobsen et al. (2019).
        float sveg1 =
            ((((math::sqrt(2.F / c3.pi) * (1.F / c3.grav)) * fortran::powi<3>(alfu)) * vegdrl(1)) *
             vegdil(1)) *
            vegnsl(1);
        if (m.swcomm2.varnpl) {
            sveg1 = sveg1 * npla2(kcgrd);
        }

        sveget.fill(0.F);
        if (sveg1 != 0.F) {
            // swancom2.f:948: minss, DEP2 the source.
            const float dz = fortran::minss(slayh, dep2(kcgrd)) / static_cast<float>(nip);

            // Simpson's rule from the bottom up.
            for (int ik = 0; ik <= nip; ++ik) {
                const float zh = dz * static_cast<float>(ik);
                const float zdh = zh - dep2(kcgrd);

                // FDD at this height for frequency is.
                const auto fdd_at = [&](int is) {
                    const float kd = kwave(is, 1) * dep2(kcgrd);
                    const float kc = kwave(is, 1) * zh;
                    const float kz = kwave(is, 1) * zdh;

                    if (kd < 20.F) {
                        const float u = (spcsig(is) * math::cosh(kc)) / math::sinh(kd);
                        return u * u;
                    }
                    const float ekz = math::exp(kz);
                    const float u = spcsig(is) * ekz;
                    return u * u;
                };

                float mu = 0.F;
#ifdef __CUDA_ARCH__
                // MU sums every frequency's FDD, so a device's lanes fill FDD
                // first, each its own frequencies, and then each sums all of
                // MU, in SWAN's order.
                fortran::do_concurrent(1, isstop, [&](int is) { fdd(is) = fdd_at(is); });
                for (int is = 1; is <= isstop; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        mu = mu + ((fdd(is) * (spcsig(is) * spcsig(is))) * ac2(id, is, kcgrd));
                    }
                }
#else
                for (int is = 1; is <= isstop; ++is) {
                    fdd(is) = fdd_at(is);
                    for (int id = 1; id <= mdc; ++id) {
                        mu = mu + ((fdd(is) * (spcsig(is) * spcsig(is))) * ac2(id, is, kcgrd));
                    }
                }
#endif

                mu = (mu * c3.ddir) * c3.frintf;

                float c = 0.F;
                if (ik == 0 || ik == nip) {
                    c = 1.F / 3.F;
                } else if (fortran::mod(ik, 2) == 0) {
                    c = 2.F / 3.F;
                } else {
                    c = 4.F / 3.F;
                }

                fortran::do_concurrent(
                    1, isstop, [&](int is) { dcip(ik, is) = (c * fdd(is)) * math::sqrt(mu); });
            }

            fortran::do_concurrent(1, msc, [&](int is) {
                float sum = 0.F;
                for (int ik = 0; ik <= nip; ++ik) {
                    sum = sum + dcip(ik, is);
                }
                sveget(is) = (sveg1 * sum) * dz;
            });
        }
    }

    if (c4.testfl && m.ocpcomm4.itest >= 60) {
        io.write(m.ocpcomm4.prtest, "(' SVEG :IVEG INDX DEP VEGFAC:', 2I5, 2E12.4)")
            << c3.iveg << kcgrd << dep2(kcgrd) << sveget(1);
    }

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            imatda(id, is) = imatda(id, is) + sveget(is);
            if (c4.testfl) {
                plvegt(id, is, c4.iptst) = -1.F * sveget(is);
            }
            if constexpr (model::kRecordAdddis) {
                dissc1(id, is, 5) = dissc1(id, is, 5) + sveget(is);
            }
        }
    });
}

}  // namespace

void sveg(model::Modules& m, fortran::Io& io, const float* dep2_, float* imatda_, float etot,
          float smebrk, const float* kwave_, float kmespc, float* plvegt_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, const float* npla2_) {
    sveg_body(m, io, dep2_, imatda_, etot, smebrk, kwave_, kmespc, plvegt_, idcmin_, idcmax_,
              isstop, dissc1_, npla2_);
}

#if defined(__CUDACC__)
__device__ void sveg(model::Sweep& m, fortran::Io& io, const float* dep2_, float* imatda_,
                     float etot, float smebrk, const float* kwave_, float kmespc, float* plvegt_,
                     const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                     const float* npla2_) {
    sveg_body(m, io, dep2_, imatda_, etot, smebrk, kwave_, kmespc, plvegt_, idcmin_, idcmax_,
              isstop, dissc1_, npla2_);
}
#endif

}  // namespace barracuda::swan
