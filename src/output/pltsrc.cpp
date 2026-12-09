// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "output/pltsrc.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"
#include "output/wrspec.hpp"

namespace barracuda::swan {

void pltsrc(model::Modules& m, fortran::Io& io, float* plwnds_, float* plwndd_, float* plwcap_,
            float* plbtfr_, float* plwbrk_, float* plnl4s_, float* plnl4d_, float* pltri_,
            float* plvegt_, float* plturb_, float* plmud_, float* plice_, float* plbrag_,
            float* plqcs_, float* plswel_, const float* ac2_, const float* spcsig_,
            const float* dep2_, const int* xytst_, const int* kgrpnt_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "PLTSRC");
    }
    const auto& c1 = m.swcomm1;
    const auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int nptst = c4.nptst;
    // The planes of SWTSDA, which may be the same plane: PLSWEL is PLWNDS
    // unless swell dissipation has a plane of its own (JPSWEL 12). Each is
    // read and written in SWAN's order of statements, as the reference does.
    const auto plane = [&](float* p) { return fortran::ArrayView<float, 3>(p, {mdc, msc, nptst}); };
    const auto plwnds = plane(plwnds_);
    const auto plwndd = plane(plwndd_);
    const auto plwcap = plane(plwcap_);
    const auto plbtfr = plane(plbtfr_);
    const auto plmud = plane(plmud_);
    const auto plice = plane(plice_);
    const auto plvegt = plane(plvegt_);
    const auto plturb = plane(plturb_);
    const auto plbrag = plane(plbrag_);
    const auto plqcs = plane(plqcs_);
    const auto plwbrk = plane(plwbrk_);
    const auto plswel = plane(plswel_);
    const auto plnl4s = plane(plnl4s_);
    const auto plnl4d = plane(plnl4d_);
    const auto pltri = plane(pltri_);
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const int, 1> xytst(xytst_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const bool swell = c3.jpswel == 12;

    for (c4.iptst = 1; c4.iptst <= nptst; ++c4.iptst) {
        const int iptst = c4.iptst;
        int indx = 0;
        if (m.swcomm2.optg != 5) {
            c4.lxdmp = xytst((2 * iptst) - 1);
            c4.lydmp = xytst(2 * iptst);
            indx = kgrpnt(c4.lxdmp, c4.lydmp);
        } else {
            indx = xytst(iptst);
        }

        // The integrals of the source terms over the spectrum.
        if (c4.ifpar > 0) {
            float energy = 0.F;
            float enrsig = 0.F;
            float swnd = 0.F;
            float wcap = 0.F;
            float btfr = 0.F;
            float vegt = 0.F;
            float trbv = 0.F;
            float dmud = 0.F;
            float dice = 0.F;
            float wbrk = 0.F;
            float swel = 0.F;
            float nl4 = 0.F;
            float tria = 0.F;
            float brag = 0.F;
            float qc = 0.F;
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    const float sig2 = spcsig(is) * spcsig(is);
                    const float sig2ac = sig2 * ac2(id, is, indx);
                    energy = energy + sig2ac;
                    enrsig = enrsig + (spcsig(is) * sig2ac);
                    swnd =
                        (swnd + (plwnds(id, is, iptst) * sig2)) + (plwndd(id, is, iptst) * sig2ac);
                    wcap = wcap + (plwcap(id, is, iptst) * sig2ac);
                    btfr = btfr + (plbtfr(id, is, iptst) * sig2ac);
                    vegt = vegt + (plvegt(id, is, iptst) * sig2ac);
                    trbv = trbv + (plturb(id, is, iptst) * sig2ac);
                    dmud = dmud + (plmud(id, is, iptst) * sig2ac);
                    dice = dice + (plice(id, is, iptst) * sig2ac);
                    wbrk = wbrk + (plwbrk(id, is, iptst) * sig2ac);
                    swel = swel + (plswel(id, is, iptst) * sig2ac);
                    tria = tria + (std::abs(pltri(id, is, iptst)) * sig2);
                    if (c3.iquad == 1) {
                        nl4 = nl4 + std::abs((plnl4d(id, is, iptst) * sig2ac) +
                                             (plnl4s(id, is, iptst) * sig2));
                    } else {
                        nl4 = nl4 + (std::abs(plnl4s(id, is, iptst)) * sig2);
                    }
                    brag = brag + (std::abs(plbrag(id, is, iptst)) * sig2);
                    qc = qc + (std::abs(plqcs(id, is, iptst)) * sig2);
                }
            }
            if (energy > 0.F) {
                const auto scale = [&](float& x) { x = (x * c3.frintf) * c3.ddir; };
                for (float* x : {&energy, &enrsig, &swnd, &wcap, &btfr, &vegt, &trbv, &dmud, &dice,
                                 &wbrk, &swel, &tria, &nl4, &brag, &qc}) {
                    scale(*x);
                }
                const float hs = 4.F * math::sqrt(energy);
                const float period = (c3.pi2 * energy) / enrsig;
                if (!swell) {
                    io.write(c4.ifpar, "(14(1X,E12.4))")
                        << hs << period << swnd << wcap << btfr << vegt << trbv << dmud << dice
                        << wbrk << tria << nl4 << brag << qc;
                } else {
                    io.write(c4.ifpar, "(15(1X,E12.4))")
                        << hs << period << swnd << wcap << swel << btfr << vegt << trbv << dmud
                        << dice << wbrk << tria << nl4 << brag << qc;
                }
            } else {
                auto line = io.write(c4.ifpar, swell ? "(15(1X,E12.4))" : "(14(1X,E12.4))");
                line << c1.ovexcv(10) << c1.ovexcv(28);
                for (int k = 1; k <= (swell ? 13 : 12); ++k) {
                    line << c1.ovexcv(7);
                }
            }
        }

        // The source terms per frequency.
        if (c4.ifs1d > 0) {
            if (dep2(indx) <= 0.F) {
                io.write(c4.ifs1d, "(A, I6)") << "NODATA";
            } else {
                io.write(c4.ifs1d, "(A, I6)") << "Test point " << iptst;
                for (int is = 1; is <= msc; ++is) {
                    float swnd = 0.F;
                    float wcap = 0.F;
                    float btfr = 0.F;
                    float vegt = 0.F;
                    float trbv = 0.F;
                    float dmud = 0.F;
                    float dice = 0.F;
                    float wbrk = 0.F;
                    float swel = 0.F;
                    float nl4s = 0.F;
                    float nl4d = 0.F;
                    float tria = 0.F;
                    float brag = 0.F;
                    float qc = 0.F;
                    float energy = 0.F;
                    for (int id = 1; id <= mdc; ++id) {
                        const float sigact = spcsig(is) * ac2(id, is, indx);
                        swnd = (swnd + (plwnds(id, is, iptst) * spcsig(is))) +
                               (plwndd(id, is, iptst) * sigact);
                        wcap = wcap + (plwcap(id, is, iptst) * sigact);
                        btfr = btfr + (plbtfr(id, is, iptst) * sigact);
                        vegt = vegt + (plvegt(id, is, iptst) * sigact);
                        trbv = trbv + (plturb(id, is, iptst) * sigact);
                        dmud = dmud + (plmud(id, is, iptst) * sigact);
                        dice = dice + (plice(id, is, iptst) * sigact);
                        wbrk = wbrk + (plwbrk(id, is, iptst) * sigact);
                        swel = swel + (plswel(id, is, iptst) * sigact);
                        tria = tria + (pltri(id, is, iptst) * spcsig(is));
                        nl4s = nl4s + (plnl4s(id, is, iptst) * spcsig(is));
                        if (c3.iquad == 1) {
                            nl4d = nl4d + (plnl4d(id, is, iptst) * sigact);
                        }
                        brag = brag + (plbrag(id, is, iptst) * spcsig(is));
                        qc = qc + (plqcs(id, is, iptst) * spcsig(is));
                        energy = energy + sigact;
                    }
                    const float nl4 = nl4s + nl4d;
                    const float fac = c3.pi2 * c3.ddir;
                    if (!swell) {
                        io.write(c4.ifs1d, "(13(1X,E12.4))")
                            << energy * fac << swnd * fac << wcap * fac << btfr * fac << vegt * fac
                            << trbv * fac << dmud * fac << dice * fac << wbrk * fac << tria * fac
                            << nl4 * fac << brag * fac << qc * fac;
                    } else {
                        io.write(c4.ifs1d, "(14(1X,E12.4))")
                            << energy * fac << swnd * fac << wcap * fac << swel * fac << btfr * fac
                            << vegt * fac << trbv * fac << dmud * fac << dice * fac << wbrk * fac
                            << tria * fac << nl4 * fac << brag * fac << qc * fac;
                    }
                }
            }
        }

        // The source terms as spectra.
        if (c4.ifs2d > 0) {
            if (dep2(indx) <= 0.F) {
                for (int loop = 1; loop <= 10; ++loop) {
                    io.write(c4.ifs2d, "(A, I6)") << "NODATA";
                }
            } else {
                for (int is = 1; is <= msc; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        const float sigact = spcsig(is) * ac2(id, is, indx);
                        plwnds(id, is, iptst) =
                            (plwnds(id, is, iptst) * spcsig(is)) + (plwndd(id, is, iptst) * sigact);
                        plwcap(id, is, iptst) = plwcap(id, is, iptst) * sigact;
                        plbtfr(id, is, iptst) = plbtfr(id, is, iptst) * sigact;
                        plvegt(id, is, iptst) = plvegt(id, is, iptst) * sigact;
                        plturb(id, is, iptst) = plturb(id, is, iptst) * sigact;
                        plmud(id, is, iptst) = plmud(id, is, iptst) * sigact;
                        plice(id, is, iptst) = plice(id, is, iptst) * sigact;
                        plwbrk(id, is, iptst) = plwbrk(id, is, iptst) * sigact;
                        plswel(id, is, iptst) = plswel(id, is, iptst) * sigact;
                        pltri(id, is, iptst) = pltri(id, is, iptst) * spcsig(is);
                        plnl4s(id, is, iptst) =
                            (plnl4s(id, is, iptst) * spcsig(is)) + (plnl4d(id, is, iptst) * sigact);
                        plbrag(id, is, iptst) = plbrag(id, is, iptst) * spcsig(is);
                        plqcs(id, is, iptst) = plqcs(id, is, iptst) * spcsig(is);
                        plwndd(id, is, iptst) = sigact;
                    }
                }
                wrspec(m, io, c4.ifs2d, &plwndd(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plwnds(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plwcap(1, 1, iptst));
                if (swell) {
                    wrspec(m, io, c4.ifs2d, &plswel(1, 1, iptst));
                }
                wrspec(m, io, c4.ifs2d, &plbtfr(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plvegt(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plturb(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plmud(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plice(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plwbrk(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &pltri(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plnl4s(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plbrag(1, 1, iptst));
                wrspec(m, io, c4.ifs2d, &plqcs(1, 1, iptst));
            }
        }

        // The planes start again from zero.
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                plwnds(id, is, iptst) = 0.F;
                plwndd(id, is, iptst) = 0.F;
                plwcap(id, is, iptst) = 0.F;
                plbtfr(id, is, iptst) = 0.F;
                plvegt(id, is, iptst) = 0.F;
                plturb(id, is, iptst) = 0.F;
                plmud(id, is, iptst) = 0.F;
                plice(id, is, iptst) = 0.F;
                plwbrk(id, is, iptst) = 0.F;
                plswel(id, is, iptst) = 0.F;
                pltri(id, is, iptst) = 0.F;
                plnl4s(id, is, iptst) = 0.F;
                plnl4d(id, is, iptst) = 0.F;
                plbrag(id, is, iptst) = 0.F;
                plqcs(id, is, iptst) = 0.F;
            }
        }
    }
}

}  // namespace barracuda::swan
