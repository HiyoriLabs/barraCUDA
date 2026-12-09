// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/difpar.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "service/swexchg.hpp"

namespace barracuda::swan {

void difpar(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const int* kgrpnt_, const float* dep2_, const int* cross_, const float* xcgrid_,
            const float* ycgrid_, const int* xytst_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "DIFPAR");
    }

    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& par = m.m_parall;
    auto& difparam = m.m_diffr.difparam;
    auto& difpardx = m.m_diffr.difpardx;
    auto& difpardy = m.m_diffr.difpardy;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const float depmin = c3.depmin;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 2> cross(cross_, {2, mcgrd});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {std::max(2 * c4.nptst, 0)});

    // CROSS is the caller's INTEGER array, declared REAL here, so SWAN
    // compares the bits of each obstacle number as a REAL with zero.
    const auto noobst = [&](int j, int ind) {
        return c3.numobs == 0 || std::bit_cast<float>(cross(j, ind)) == 0.F;
    };

    fortran::Array<float, 1> kloc({msc});
    fortran::Array<float, 1> cgloc({msc});
    fortran::Array<float, 1> n({msc});
    fortran::Array<float, 1> nd({msc});
    fortran::Array<float, 1> en({mcgrd});
    fortran::Array<float, 1> lape({mcgrd});
    fortran::Array<float, 1> denom({mcgrd});
    fortran::Array<float, 1> k({mcgrd});
    fortran::Array<float, 1> cg({mcgrd});

    // The part of the grid this subdomain computes, without the halo
    // shared with its neighbours.
    int ix1 = 1;
    if (!par.lmxf) {
        ix1 = 1 + model::MParall::ihalox;
    }
    int ix2 = mxc;
    if (!par.lmxl) {
        ix2 = mxc - model::MParall::ihalox;
    }
    int iy1 = 1;
    if (!par.lmyf) {
        iy1 = 1 + model::MParall::ihaloy;
    }
    int iy2 = myc;
    if (!par.lmyl) {
        iy2 = myc - model::MParall::ihaloy;
    }
    const int mxcl = ix2 - ix1 + 1;
    const int mycl = iy2 - iy1 + 1;
    fortran::Array<float, 2> entmp({fortran::Bounds(0, mxcl + 1), fortran::Bounds(0, mycl + 1)});

    // The mean wave number, group velocity and energy of each point.
    k(1) = 10.F;
    cg(1) = 0.F;
    en(1) = 0.F;
    for (int ind = 2; ind <= mcgrd; ++ind) {
        if (dep2(ind) >= depmin) {
            kscip1(m, io, msc, spcsig_, dep2(ind), kloc.data(), cgloc.data(), n.data(), nd.data());
            float etot = 0.F;
            float ektotl = 0.F;
            float ecgtot = 0.F;
            float ead = 0.F;
            for (int is = 1; is <= msc; ++is) {
                float sum = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    sum = sum + ac2(id, is, ind);
                }
                ead = sum * c3.ddir * (spcsig(is) * spcsig(is));
                etot = etot + ead;
                ektotl = ektotl + (kloc(is) * ead);
                ecgtot = ecgtot + (cgloc(is) * ead);
            }
            etot = c3.frintf * etot;
            ektotl = c3.frintf * ektotl;
            ecgtot = c3.frintf * ecgtot;
            // The tail beyond the highest frequency.
            if (msc > 3) {
                float pptail = c3.pwtail(1) - 1.F;
                const float cetail = 1.F / (pptail * (1.F + (pptail * (c3.frinth - 1.F))));
                pptail = c3.pwtail(1) - 1.F - 2.F;
                const float cktail = 1.F / (pptail * (1.F + (pptail * (c3.frinth - 1.F))));
                etot = etot + (cetail * ead);
                ektotl = ektotl + (cktail * ead);
                ecgtot = ecgtot + (cktail * ead);
            }
            if (etot <= 0.F) {
                k(ind) = 10.F;
                cg(ind) = 0.F;
                en(ind) = 0.F;
            } else {
                k(ind) = ektotl / etot;
                cg(ind) = ecgtot / etot;
                // swancom5.f:5674: maxss, 1.E-8 the source.
                en(ind) = fortran::maxss(etot, 1.E-8F);
            }
        } else {
            k(ind) = 10.F;
            cg(ind) = 0.F;
            en(ind) = 0.F;
        }
    }

    // Smooth the energy.
    const int nsmooth = static_cast<int>(c3.pdiffr(2));
    for (int ism = 1; ism <= nsmooth; ++ism) {
        const int ixb = std::max(ix1 - 1, 1);
        const int ixe = std::min(ix2 + 1, mxc);
        const int iyb = std::max(iy1 - 1, 1);
        const int iye = std::min(iy2 + 1, myc);
        entmp.fill(0.F);
        for (int ix = ixb; ix <= ixe; ++ix) {
            for (int iy = iyb; iy <= iye; ++iy) {
                entmp(ix - ix1 + 1, iy - iy1 + 1) = en(kgrpnt(ix, iy));
            }
        }
        for (int ix = 1; ix <= mxcl; ++ix) {
            for (int iy = 1; iy <= mycl; ++iy) {
                const int ixx = ix + ix1 - 1;
                const int iyy = iy + iy1 - 1;
                const int ixxl = std::max(ixx - 1, 1);
                const int ixxr = std::min(ixx + 1, mxc);
                const int iyyb = std::max(iyy - 1, 1);
                const int iyyt = std::min(iyy + 1, myc);
                const int ind = kgrpnt(ixx, iyy);
                const int indl = kgrpnt(ixxl, iyy);
                const int indr = kgrpnt(ixxr, iyy);
                const int indb = kgrpnt(ixx, iyyb);
                const int indt = kgrpnt(ixx, iyyt);
                const float tmp = c3.pdiffr(1);
                if (noobst(1, ind) && dep2(ind) > depmin && dep2(indl) > depmin &&
                    (!par.lmxf || ix != 1) && (!par.lmyf || iy != 1)) {
                    en(ind) = entmp(ix, iy) - (tmp * (entmp(ix, iy) - entmp(ix - 1, iy)));
                }
                if (noobst(1, indr) && dep2(ind) > depmin && dep2(indr) > depmin &&
                    (!par.lmxl || ix != mxcl) && (!par.lmyf || iy != 1)) {
                    en(ind) = en(ind) - (tmp * (entmp(ix, iy) - entmp(ix + 1, iy)));
                }
                if (noobst(2, ind) && dep2(ind) > depmin && dep2(indb) > depmin &&
                    (!par.lmyf || iy != 1) && (!par.lmxf || ix != 1)) {
                    en(ind) = en(ind) - (tmp * (entmp(ix, iy) - entmp(ix, iy - 1)));
                }
                if (noobst(2, indt) && dep2(ind) > depmin && dep2(indt) > depmin &&
                    (!par.lmyl || iy != mycl) && (!par.lmxf || ix != 1)) {
                    en(ind) = en(ind) - (tmp * (entmp(ix, iy) - entmp(ix, iy + 1)));
                }
            }
        }
        swexchg(m, io, en.data(), kgrpnt_);
        if (stpnow(m, io)) {
            return;
        }
    }

    // The amplitude, and the Laplacian of the amplitude summed over the
    // links of each point.
    for (int ind = 1; ind <= mcgrd; ++ind) {
        // swancom5.f:5775: maxss, 0. the source.
        en(ind) = math::sqrt(fortran::maxss(en(ind), 0.F));
    }
    for (int ind = 1; ind <= mcgrd; ++ind) {
        denom(ind) = 0.F;
        lape(ind) = 0.F;
        difpardx(ind) = 0.F;
        difpardy(ind) = 0.F;
    }
    // Unless OPTG is 1 or 3, SWAN never sets the mesh sizes, so their values
    // are undefined there. DIFPAR is not called on unstructured grids.
    float dxloc = 0.F;
    float dyloc = 0.F;
    for (int ix = std::max(ix1, 2); ix <= std::min(ix2 + 1, mxc); ++ix) {
        for (int iy = iy1; iy <= iy2; ++iy) {
            const int ind = kgrpnt(ix, iy);
            const int indl = kgrpnt(ix - 1, iy);
            if (noobst(1, ind) && dep2(ind) > depmin && dep2(indl) > depmin) {
                if (c2.optg == 1) {
                    dxloc = c3.dx;
                    dyloc = c3.dy;
                } else if (c2.optg == 3) {
                    dxloc = xcgrid(ix, iy) - xcgrid(ix - 1, iy);
                    if (par.lmyf && iy == 1) {
                        dyloc = ycgrid(ix, iy + 1) - ycgrid(ix, iy);
                    } else if (par.lmyl && iy == myc) {
                        dyloc = ycgrid(ix, iy) - ycgrid(ix, iy - 1);
                    } else {
                        dyloc = 0.5F * (ycgrid(ix, iy + 1) - ycgrid(ix, iy - 1));
                    }
                }
                if (c4.kspher > 0) {
                    const float cslat = math::cos(c3.degrad * (c2.yoffs + ycgrid(ix, iy)));
                    dxloc = dxloc * c4.lendeg * cslat;
                    dyloc = dyloc * c4.lendeg;
                }
                dxloc = std::abs(dxloc);
                dyloc = std::abs(dyloc);
                if (eqreal(m, io, dxloc, 0.F)) {
                    dxloc = 0.01F;
                }
                if (eqreal(m, io, dyloc, 0.F)) {
                    dyloc = 0.01F;
                }
                const float tmp = 0.5F * ((cg(indl) / k(indl)) + (cg(ind) / k(ind))) * dyloc *
                                  (en(ind) - en(indl)) / dxloc;
                const float ead = dxloc * dyloc * en(ind) * cg(ind) * k(ind);
                lape(indl) = lape(indl) + tmp;
                lape(ind) = lape(ind) - tmp;
                denom(ind) = denom(ind) + ead;
            }
        }
    }
    for (int ix = ix1; ix <= ix2; ++ix) {
        for (int iy = std::max(iy1, 2); iy <= std::min(iy2 + 1, myc); ++iy) {
            const int ind = kgrpnt(ix, iy);
            const int indb = kgrpnt(ix, iy - 1);
            if (noobst(2, ind) && dep2(ind) > depmin && dep2(indb) > depmin) {
                if (c2.optg == 1) {
                    dxloc = c3.dx;
                    dyloc = c3.dy;
                } else if (c2.optg == 3) {
                    dyloc = ycgrid(ix, iy) - ycgrid(ix, iy - 1);
                    if (par.lmxf && ix == 1) {
                        dxloc = xcgrid(ix + 1, iy) - xcgrid(ix, iy);
                    } else if (par.lmxl && ix == mxc) {
                        dxloc = xcgrid(ix, iy) - xcgrid(ix - 1, iy);
                    } else {
                        dxloc = 0.5F * (xcgrid(ix + 1, iy) - xcgrid(ix - 1, iy));
                    }
                }
                if (c4.kspher > 0) {
                    const float cslat = math::cos(c3.degrad * (c2.yoffs + ycgrid(ix, iy)));
                    dxloc = dxloc * c4.lendeg * cslat;
                    dyloc = dyloc * c4.lendeg;
                }
                dxloc = std::abs(dxloc);
                dyloc = std::abs(dyloc);
                if (eqreal(m, io, dxloc, 0.F)) {
                    dxloc = 0.01F;
                }
                if (eqreal(m, io, dyloc, 0.F)) {
                    dyloc = 0.01F;
                }
                const float tmp = 0.5F * ((cg(indb) / k(indb)) + (cg(ind) / k(ind))) * dxloc *
                                  (en(ind) - en(indb)) / dyloc;
                const float ead = dxloc * dyloc * en(ind) * cg(ind) * k(ind);
                lape(indb) = lape(indb) + tmp;
                lape(ind) = lape(ind) - tmp;
                denom(ind) = denom(ind) + ead;
            }
        }
    }

    // The diffraction parameter.
    for (int ind = 1; ind <= mcgrd; ++ind) {
        float tmp = 0.F;
        if (denom(ind) > 0.F) {
            tmp = 2.F * lape(ind) / denom(ind);
        } else {
            tmp = 0.F;
        }
        if (tmp < -1.F) {
            difparam(ind) = 0.F;
        } else {
            difparam(ind) = math::sqrt(1.F + tmp);
        }
    }
    swexchg(m, io, difparam.data(), kgrpnt_);
    if (stpnow(m, io)) {
        return;
    }

    // Its derivatives, in grid directions.
    for (int ix = std::max(ix1, 2); ix <= std::min(ix2, mxc - 1); ++ix) {
        for (int iy = iy1; iy <= iy2; ++iy) {
            const int ind = kgrpnt(ix, iy);
            const int indl = kgrpnt(ix - 1, iy);
            const int indr = kgrpnt(ix + 1, iy);
            if (noobst(1, ind) && dep2(ind) > depmin && dep2(indl) > depmin &&
                dep2(indr) > depmin) {
                if (c2.optg == 1) {
                    dxloc = c3.dx;
                } else if (c2.optg == 3) {
                    dxloc = 0.5F * (xcgrid(ix + 1, iy) - xcgrid(ix - 1, iy));
                }
                if (c4.kspher > 0) {
                    const float cslat = math::cos(c3.degrad * (c2.yoffs + ycgrid(ix, iy)));
                    dxloc = dxloc * c4.lendeg * cslat;
                }
                dxloc = std::abs(dxloc);
                if (eqreal(m, io, dxloc, 0.F)) {
                    dxloc = 0.01F;
                }
                const float tmp = (difparam(indr) - difparam(indl)) / (2.F * dxloc);
                difpardx(ind) = difpardx(ind) + tmp;
            }
        }
    }
    for (int ix = ix1; ix <= ix2; ++ix) {
        for (int iy = std::max(iy1, 2); iy <= std::min(iy2, myc - 1); ++iy) {
            const int ind = kgrpnt(ix, iy);
            const int indb = kgrpnt(ix, iy - 1);
            const int indt = kgrpnt(ix, iy + 1);
            if (noobst(2, ind) && dep2(ind) > depmin && dep2(indb) > depmin &&
                dep2(indt) > depmin) {
                if (c2.optg == 1) {
                    dyloc = c3.dy;
                } else if (c2.optg == 3) {
                    dyloc = 0.5F * (ycgrid(ix, iy + 1) - ycgrid(ix, iy - 1));
                }
                if (c4.kspher > 0) {
                    dyloc = dyloc * c4.lendeg;
                }
                dyloc = std::abs(dyloc);
                if (eqreal(m, io, dyloc, 0.F)) {
                    dyloc = 0.01F;
                }
                const float tmp = (difparam(indt) - difparam(indb)) / (2.F * dyloc);
                difpardy(ind) = difpardy(ind) + tmp;
            }
        }
    }

    // On a regular grid, rotate them to problem coordinates.
    if (c2.optg == 1) {
        for (int ind = 1; ind <= mcgrd; ++ind) {
            const float tmp_x = difpardx(ind);
            const float tmp_y = difpardy(ind);
            difpardx(ind) = (c3.cospc * tmp_x) - (c3.sinpc * tmp_y);
            difpardy(ind) = (c3.sinpc * tmp_x) + (c3.cospc * tmp_y);
        }
    }

    if (c4.nptst > 0) {
        io.write(m.ocpcomm4.prtest,
                 "(' test DIFPAR, IDIFFR=',I1,/,'     ampl        laplacian ',"
                 "'     difpar      @/@x         @/@y')")
            << c3.idiffr;
        for (int is = 1; is <= c4.nptst; ++is) {
            const int ix = xytst((2 * is) - 1);
            const int iy = xytst(2 * is);
            const int ind = kgrpnt(ix, iy);
            io.write(m.ocpcomm4.prtest, "(10(1X,E12.4))")
                << en(ind) << lape(ind) << difparam(ind) << difpardx(ind) << difpardy(ind);
        }
    }
}

}  // namespace barracuda::swan
