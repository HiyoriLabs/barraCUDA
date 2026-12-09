// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanSpectPart.ftn.

#include "output/swpart.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// MINVAL and MAXVAL of n reals as gfortran 13 expands them inline: the scan
// starts at the first element not beyond the infinity they start from, so
// NaNs before it are skipped and later ones never win; n NaNs give NaN.
float minval(const float* a, int n) {
    float limit = std::numeric_limits<float>::infinity();
    bool fast = false;
    for (int i = 0; i < n; ++i) {
        if (fast) {
            if (a[i] < limit) {
                limit = a[i];
            }
        } else if (a[i] <= limit) {
            limit = a[i];
            fast = true;
        }
    }
    if (!fast) {
        limit =
            n == 0 ? std::numeric_limits<float>::max() : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

float maxval(const float* a, int n) {
    float limit = -std::numeric_limits<float>::infinity();
    bool fast = false;
    for (int i = 0; i < n; ++i) {
        if (fast) {
            if (a[i] > limit) {
                limit = a[i];
            }
        } else if (a[i] >= limit) {
            limit = a[i];
            fast = true;
        }
    }
    if (!fast) {
        limit =
            n == 0 ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

// MAXLOC(TP(ROW,1:N)) as gfortran 13 expands it inline: the first element not
// below -Inf starts the scan and a later one takes its place only when
// greater, so the first of equal maxima wins and NaNs never do; n NaNs give
// 1.
int maxloc(const fortran::Array<float, 2>& tp, int row, int n) {
    float limit = -std::numeric_limits<float>::infinity();
    int pos = 0;
    bool fast = false;
    for (int i = 1; i <= n; ++i) {
        const float a = tp(row, i);
        if (fast) {
            if (a > limit) {
                limit = a;
                pos = i;
            }
        } else if (a >= limit) {
            limit = a;
            pos = i;
            fast = true;
        }
    }
    if (!fast && n > 0) {
        pos = 1;
    }
    return pos;
}

}  // namespace

void swpart(model::Modules& m, fortran::Io& io, const float* spec_, float uabs, float udir,
            float depth, const float* wn_, const float* spcsig_, const float* spcdir_, int& np,
            float* xp_, int dimxp) {
    static int ient = 0;
    strace(m, io, ient, "SWPART");
    const int msc = m.swcomm3.msc;
    const int mdc = m.swcomm3.mdc;
    const int nspec = msc * mdc;
    const fortran::ArrayView<const float, 2> spec(spec_, {msc, mdc});
    const fortran::ArrayView<float, 2> xp(xp_, {7, fortran::Bounds(0, dimxp)});
    // SWAN's automatic arrays, which start as zero (-finit-local-zero).
    fortran::Array<int, 1> imi({nspec});
    fortran::Array<int, 1> imo({nspec});
    fortran::Array<int, 1> ind({nspec});
    fortran::Array<int, 1> index({dimxp});
    fortran::Array<int, 1> pmap({dimxp});
    fortran::Array<float, 1> zp({nspec});
    fortran::Array<float, 1> z({nspec});
    fortran::Array<float, 2> tp({7, dimxp});
    int np_max = 0;

    // XP(:,1:NP) = SOURCE(:,1:NP), and SOURCE(:,1:NP) = 0.
    const auto move_columns = [&](auto& to, auto& from) {
        for (int ip = 1; ip <= np; ++ip) {
            for (int k = 1; k <= 7; ++k) {
                to(k, ip) = from(k, ip);
            }
        }
        for (int ip = 1; ip <= np; ++ip) {
            for (int k = 1; k <= 7; ++k) {
                from(k, ip) = 0.F;
            }
        }
    };
    // The partitions in decreasing order of their wind sea fraction, and the
    // number of them that are wind sea.
    const auto by_wind_sea = [&] {
        move_columns(tp, xp);
        for (int ip = 1; ip <= np; ++ip) {
            index(ip) = 0;
        }
        int nws = 0;
        for (int ip = 1; ip <= np; ++ip) {
            const int it = maxloc(tp, 6, np);
            index(ip) = it;
            for (int k = 1; k <= 7; ++k) {
                xp(k, ip) = tp(k, index(ip));
            }
            if (tp(6, it) >= kWscut) {
                nws = nws + 1;
            }
            tp(6, it) = -1.F;
        }
        return nws;
    };

    np = 0;
    for (int ip = 0; ip <= dimxp; ++ip) {
        for (int k = 1; k <= 7; ++k) {
            xp(k, ip) = 0.F;
        }
    }

    // The spectrum as a single array, and its levels.
    for (int ith = 1; ith <= mdc; ++ith) {
        for (int is = 1; is <= msc; ++is) {
            zp(is + ((ith - 1) * msc)) = spec(is, ith);
        }
    }
    const float zmin = minval(zp.data(), nspec);
    const float zmax = maxval(zp.data(), nspec);
    if (zmax - zmin < 1.E-9F) {
        return;
    }
    for (int i = 1; i <= nspec; ++i) {
        z(i) = zmax - zp(i);
    }
    const float fact = static_cast<float>(kIhmax - 1) / (zmax - zmin);
    for (int i = 1; i <= nspec; ++i) {
        imi(i) = std::max(1, std::min(kIhmax, fortran::nint(1.F + (z(i) * fact))));
    }

    // The watershed, and the parameters of the partitions.
    ptsort(m, imi.data(), ind.data(), kIhmax);
    ptnghb(m, io);
    pt_fld(m, io, imi.data(), ind.data(), imo.data(), zp.data(), np_max);
    ptmean(m, io, np_max, imo.data(), zp.data(), depth, uabs, udir, wn_, spcsig_, spcdir_, np, xp_,
           dimxp, pmap.data());
    if (np <= 1) {
        return;
    }

    int nws = by_wind_sea();

    // The wind sea partitions combined, which W3ODATMD's FLCOMB leaves out.
    if constexpr (kFlcomb) {
        if (nws > 1) {
            const int ipw = pmap(index(1));
            for (int ip = 2; ip <= nws; ++ip) {
                const int ipt = pmap(index(ip));
                for (int isp = 1; isp <= nspec; ++isp) {
                    if (imo(isp) == ipt) {
                        imo(isp) = ipw;
                    }
                }
            }
            ptmean(m, io, np_max, imo.data(), zp.data(), depth, uabs, udir, wn_, spcsig_, spcdir_,
                   np, xp_, dimxp, pmap.data());
            if (np <= 1) {
                return;
            }
            nws = by_wind_sea();
        }
    }

    // The wind sea first, then the swells in decreasing order of wave height.
    nws = std::min(1, nws);
    move_columns(tp, xp);
    if (nws > 0) {
        for (int k = 1; k <= 7; ++k) {
            xp(k, 1) = tp(k, 1);
        }
        tp(1, 1) = -1.F;
        nws = 1;
    }
    for (int ip = nws + 1; ip <= np; ++ip) {
        const int it = maxloc(tp, 1, np);
        for (int k = 1; k <= 7; ++k) {
            xp(k, ip) = tp(k, it);
        }
        tp(1, it) = -1.F;
    }
}

void ptsort(model::Modules& m, const int* imi_, int* ind_, int ihmax) {
    const int nspec = m.swcomm3.msc * m.swcomm3.mdc;
    const fortran::ArrayView<const int, 1> imi(imi_, {nspec});
    const fortran::ArrayView<int, 1> ind(ind_, {nspec});
    fortran::Array<int, 1> numv({ihmax});
    fortran::Array<int, 1> iaddr({ihmax});
    fortran::Array<int, 1> iorder({nspec});

    // The number of bins at each level, and the first place of each level.
    numv.fill(0);
    for (int i = 1; i <= nspec; ++i) {
        numv(imi(i)) = numv(imi(i)) + 1;
    }
    iaddr(1) = 1;
    for (int i = 1; i <= ihmax - 1; ++i) {
        iaddr(i + 1) = iaddr(i) + numv(i);
    }

    // The place of each bin, and the bin at each place.
    for (int i = 1; i <= nspec; ++i) {
        const int iv = imi(i);
        const int in = iaddr(iv);
        iorder(i) = in;
        iaddr(iv) = in + 1;
    }
    for (int i = 1; i <= nspec; ++i) {
        ind(iorder(i)) = i;
    }
}

void ptnghb(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    strace(m, io, ient, "PTNGHB");
    auto& p = m.swpartmd;
    const int msc = m.swcomm3.msc;
    const int mdc = m.swcomm3.mdc;
    if (p.mk == msc && p.mth == mdc) {
        return;
    }
    if (p.mk > 0) {
        p.neigh.deallocate();
    }
    p.neigh.allocate({9, fortran::Index{msc} * mdc});
    p.mk = msc;
    p.mth = mdc;
    auto& neigh = p.neigh;
    neigh.fill(0);

    // The bins next to each bin in frequency, in direction, which is
    // circular, and diagonally.
    for (int n = 1; n <= msc * mdc; ++n) {
        const int j = ((n - 1) / msc) + 1;
        const int i = n - ((j - 1) * msc);
        int k = 0;
        const auto add = [&](int bin) {
            k = k + 1;
            neigh(k, n) = bin;
        };
        if (i != 1) {
            add(n - 1);
        }
        if (i != msc) {
            add(n + 1);
        }
        if (j != 1) {
            add(n - msc);
        }
        if (j == 1) {
            add((msc * mdc) - (msc - i));
        }
        if (j != mdc) {
            add(n + msc);
        }
        if (j == mdc) {
            add(n - ((mdc - 1) * msc));
        }
        if (i != 1 && j != 1) {
            add((n - msc) - 1);
        }
        if (i != 1 && j == 1) {
            add((n - 1) + (msc * (mdc - 1)));
        }
        if (i != msc && j != 1) {
            add((n - msc) + 1);
        }
        if (i != msc && j == 1) {
            add((n + 1) + (msc * (mdc - 1)));
        }
        if (i != 1 && j != mdc) {
            add((n + msc) - 1);
        }
        if (i != 1 && j == mdc) {
            add((n - 1) - (msc * (mdc - 1)));
        }
        if (i != msc && j != mdc) {
            add((n + msc) + 1);
        }
        if (i != msc && j == mdc) {
            add((n + 1) - (msc * (mdc - 1)));
        }
        neigh(9, n) = k;
    }
}

void pt_fld(model::Modules& m, fortran::Io& io, const int* imi_, const int* ind_, int* imo_,
            const float* zp_, int& npart) {
    static int ient = 0;
    strace(m, io, ient, "PT_FLD");
    const int nspec = m.swcomm3.msc * m.swcomm3.mdc;
    const fortran::ArrayView<const int, 1> imi(imi_, {nspec});
    const fortran::ArrayView<const int, 1> ind(ind_, {nspec});
    const fortran::ArrayView<int, 1> imo(imo_, {nspec});
    const fortran::ArrayView<const float, 1> zp(zp_, {nspec});
    const auto& neigh = m.swpartmd.neigh;
    // The labels of bins that are still masked, not yet labelled, and on a
    // watershed, and the queue's marker of the next distance.
    constexpr int mask = -2;
    constexpr int init = -1;
    constexpr int iwshed = 0;
    constexpr int ifict_pixel = -100;
    fortran::Array<int, 1> imd({nspec});
    // The queue, IQ, which starts as zero (-finit-local-zero).
    fortran::Array<int, 1> iq({nspec});
    int iq_start = 1;
    int iq_end = 1;

    // FIFO_ADD, FIFO_EMPTY and FIFO_FIRST, SWAN's queue of bins.
    const auto fifo_add = [&](int iv) {
        iq(iq_end) = iv;
        iq_end = iq_end + 1;
        if (iq_end > nspec) {
            iq_end = 1;
        }
    };
    const auto fifo_empty = [&] { return iq_start != iq_end ? 0 : 1; };
    const auto fifo_first = [&] {
        const int iv = iq(iq_start);
        iq_start = iq_start + 1;
        if (iq_start > nspec) {
            iq_start = 1;
        }
        return iv;
    };

    for (int i = 1; i <= nspec; ++i) {
        imo(i) = init;
    }
    int ic_label = 0;
    imd.fill(0);
    const float zpmax = maxval(zp_, nspec);

    // Each level in turn, from the highest energy down.
    int mm = 1;
    for (int ih = 1; ih <= kIhmax; ++ih) {
        const int msave = mm;

        // The bins of this level, of which those next to a labelled bin or a
        // watershed start the queue.
        for (;;) {
            const int ip = ind(mm);
            if (imi(ip) != ih) {
                break;
            }
            imo(ip) = mask;
            const int count = neigh(9, ip);
            for (int i = 1; i <= count; ++i) {
                const int ipp = neigh(i, ip);
                if (imo(ipp) > 0 || imo(ipp) == iwshed) {
                    imd(ip) = 1;
                    fifo_add(ip);
                    break;
                }
            }
            if (mm + 1 > nspec) {
                break;
            }
            mm = mm + 1;
        }

        // The labels spread through the queue, one distance at a time.
        int ic_dist = 1;
        fifo_add(ifict_pixel);
        for (;;) {
            int ip = fifo_first();
            if (ip == ifict_pixel) {
                if (fifo_empty() == 1) {
                    break;
                }
                fifo_add(ifict_pixel);
                ic_dist = ic_dist + 1;
                ip = fifo_first();
            }
            const int count = neigh(9, ip);
            for (int i = 1; i <= count; ++i) {
                const int ipp = neigh(i, ip);
                if (imd(ipp) < ic_dist && (imo(ipp) > 0 || imo(ipp) == iwshed)) {
                    if (imo(ipp) > 0) {
                        if (imo(ip) == mask || imo(ip) == iwshed) {
                            imo(ip) = imo(ipp);
                        } else if (imo(ip) != imo(ipp)) {
                            imo(ip) = iwshed;
                        }
                    } else if (imo(ip) == mask) {
                        imo(ip) = iwshed;
                    }
                } else if (imo(ipp) == mask && imd(ipp) == 0) {
                    imd(ipp) = ic_dist + 1;
                    fifo_add(ipp);
                }
            }
        }

        // New minima of this level, each a new partition with the masked
        // bins it reaches.
        mm = msave;
        for (;;) {
            const int ip = ind(mm);
            if (imi(ip) != ih) {
                break;
            }
            imd(ip) = 0;
            if (imo(ip) == mask) {
                ic_label = ic_label + 1;
                fifo_add(ip);
                imo(ip) = ic_label;
                for (;;) {
                    if (fifo_empty() == 1) {
                        break;
                    }
                    const int ipp = fifo_first();
                    const int count = neigh(9, ipp);
                    for (int i = 1; i <= count; ++i) {
                        const int ippp = neigh(i, ipp);
                        if (imo(ippp) == mask) {
                            fifo_add(ippp);
                            imo(ippp) = ic_label;
                        }
                    }
                }
            }
            if (mm + 1 > nspec) {
                break;
            }
            mm = mm + 1;
        }
    }

    // The watershed's bins join the neighbour closest in energy, five times
    // at most.
    for (int j = 1; j <= 5; ++j) {
        for (int i = 1; i <= nspec; ++i) {
            imd(i) = imo(i);
        }
        for (int jl = 1; jl <= nspec; ++jl) {
            int ipt = -1;
            if (imo(jl) == 0) {
                float ep1 = zpmax;
                const int count = neigh(9, jl);
                for (int jn = 1; jn <= count; ++jn) {
                    const float diff = std::abs(zp(jl) - zp(neigh(jn, jl)));
                    if (diff <= ep1 && imo(neigh(jn, jl)) != 0) {
                        ep1 = diff;
                        ipt = jn;
                    }
                }
                if (ipt > 0) {
                    imd(jl) = imo(neigh(ipt, jl));
                }
            }
        }
        for (int i = 1; i <= nspec; ++i) {
            imo(i) = imd(i);
        }
        int lowest = std::numeric_limits<int>::max();
        for (int i = 1; i <= nspec; ++i) {
            lowest = std::min(lowest, imo(i));
        }
        if (lowest > 0) {
            break;
        }
    }
    npart = ic_label;
}

void ptmean(model::Modules& m, fortran::Io& io, int npi, const int* imo_, const float* zp_,
            float /*depth*/, float uabs, float udir, const float* wn_, const float* spcsig_,
            const float* spcdir_, int& npo, float* xp_, int dimxp, int* pmap_) {
    static int ient = 0;
    strace(m, io, ient, "PTMEAN");
    const auto& c1 = m.swcomm1;
    const auto& c3 = m.swcomm3;
    const int msc = c3.msc;
    const int mdc = c3.mdc;
    const int nspec = msc * mdc;
    const fortran::ArrayView<const int, 1> imo(imo_, {nspec});
    const fortran::ArrayView<const float, 1> zp(zp_, {nspec});
    const fortran::ArrayView<const float, 1> wn(wn_, {msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<float, 2> xp(xp_, {7, fortran::Bounds(0, dimxp)});
    const fortran::ArrayView<int, 1> pmap(pmap_, {dimxp});
    const fortran::Bounds parts(0, npi);

    npo = 0;
    for (int ip = 0; ip <= dimxp; ++ip) {
        for (int k = 1; k <= 7; ++k) {
            xp(k, ip) = 0.F;
        }
    }
    if (npi == 0) {
        return;
    }

    // The sums over directions at each frequency, and over the spectrum, of
    // the whole spectrum (0) and of each partition; all start as zero.
    fortran::Array<int, 1> ifpmax({parts});
    fortran::Array<float, 2> sumf({fortran::Bounds(0, msc + 1), parts});
    fortran::Array<float, 2> sumfw({msc, parts});
    fortran::Array<float, 2> sumfx({msc, parts});
    fortran::Array<float, 2> sumfy({msc, parts});
    fortran::Array<float, 2> sumfk({msc, parts});
    fortran::Array<float, 1> sume({parts});
    fortran::Array<float, 1> sumew({parts});
    fortran::Array<float, 1> sumex({parts});
    fortran::Array<float, 1> sumey({parts});
    fortran::Array<float, 1> sumek({parts});
    fortran::Array<float, 1> efpmax({parts});
    fortran::Array<float, 1> fcdir({mdc});
    fortran::Array<float, 1> c({msc});

    // The phase speeds, and in each direction the frequency above which the
    // wind's component outruns the waves.
    for (int is = 1; is <= msc; ++is) {
        c(is) = spcsig(is) / wn(is);
    }
    for (int ith = 1; ith <= mdc; ++ith) {
        // SwanSpectPart.f:1348: maxss, 0. the source.
        const float upar =
            (kWsmult * uabs) * fortran::maxss(math::cos(spcdir(ith, 1) - (c3.degrad * udir)), 0.F);
        if (upar < c(msc)) {
            fcdir(ith) = spcsig(msc) * (1.F + c3.frintf);
        } else {
            int is = msc - 1;
            for (; is >= 2; --is) {
                if (upar < c(is)) {
                    break;
                }
            }
            float rd = (c(is) - upar) / (c(is) - c(is + 1));
            if (rd < 0.F) {
                is = 0;
                // SwanSpectPart.f:1358: maxss, 0. the source.
                rd = fortran::maxss(rd + 1.F, 0.F);
            }
            // With IS 0, SWAN reads SPCSIG(0), outside the array: the upper
            // half of the size glibc's malloc keeps before an ALLOCATE'd
            // array, zero for any array under 4 GiB. The port takes zero.
            const float lower = is >= 1 ? spcsig(is) : 0.F;
            fcdir(ith) = (rd * spcsig(is + 1)) + ((1.F - rd) * lower);
        }
    }

    for (int is = 2; is <= msc; ++is) {
        for (int ith = 1; ith <= mdc; ++ith) {
            const int isp = is + ((ith - 1) * msc);
            const int ip = imo(isp);
            const float ds = spcsig(is) * c3.frintf;
            // SwanSpectPart.f:1375: minss, 1. the source, then maxss, 0. the
            // source.
            const float fact = fortran::maxss(
                fortran::minss(1.F - ((fcdir(ith) - (0.5F * (spcsig(is - 1) + spcsig(is)))) / ds),
                               1.F),
                0.F);
            sumf(is, 0) = sumf(is, 0) + zp(isp);
            sumfw(is, 0) = sumfw(is, 0) + (zp(isp) * fact);
            sumfx(is, 0) = sumfx(is, 0) + (zp(isp) * spcdir(ith, 2));
            sumfy(is, 0) = sumfy(is, 0) + (zp(isp) * spcdir(ith, 3));
            sumfk(is, 0) = sumfk(is, 0) + (zp(isp) * math::pow(wn(is), c1.outpar(3)));
            if (ip == 0) {
                continue;
            }
            sumf(is, ip) = sumf(is, ip) + zp(isp);
            sumfw(is, ip) = sumfw(is, ip) + (zp(isp) * fact);
            sumfx(is, ip) = sumfx(is, ip) + (zp(isp) * spcdir(ith, 2));
            sumfy(is, ip) = sumfy(is, ip) + (zp(isp) * spcdir(ith, 3));
            sumfk(is, ip) = sumfk(is, ip) + (zp(isp) * math::pow(wn(is), c1.outpar(3)));
        }
    }

    // The integrals over frequency by the trapezoidal rule, and each one's
    // frequency of most energy.
    for (int ip = 0; ip <= npi; ++ip) {
        for (int is = 2; is <= msc; ++is) {
            const float ds = spcsig(is) * c3.frintf;
            const auto trapezium = [&](const fortran::Array<float, 2>& f) {
                return (0.5F * ((spcsig(is) * f(is, ip)) + (spcsig(is - 1) * f(is - 1, ip)))) * ds;
            };
            sume(ip) = sume(ip) + trapezium(sumf);
            sumew(ip) = sumew(ip) + trapezium(sumfw);
            sumex(ip) = sumex(ip) + trapezium(sumfx);
            sumey(ip) = sumey(ip) + trapezium(sumfy);
            sumek(ip) = sumek(ip) + trapezium(sumfk);
            if (sumf(is, ip) > efpmax(ip)) {
                ifpmax(ip) = is;
                efpmax(ip) = sumf(is, ip);
            }
        }
    }

    // The parameters of each partition with enough energy.
    npo = -1;
    for (int ip = 0; ip <= npi; ++ip) {
        const float hs = 4.F * math::sqrt(sume(ip) * c3.ddir);
        if (hs < kHspmin) {
            continue;
        }
        const float xl = (1.F / (1.F + c3.frintf)) - 1.F;
        const float xh = c3.frintf;
        const float xl2 = xl * xl;
        const float xh2 = xh * xh;
        const float el = sumf(ifpmax(ip) - 1, ip) - sumf(ifpmax(ip), ip);
        const float eh = sumf(ifpmax(ip) + 1, ip) - sumf(ifpmax(ip), ip);
        const float denom = (xl * eh) - (xh * el);
        // SwanSpectPart.f:1434: maxss, 1.E-15 the source.
        const float sigp = spcsig(ifpmax(ip)) *
                           (1.F + ((0.5F * ((xl2 * eh) - (xh2 * el))) /
                                   fortran::sign(fortran::maxss(std::abs(denom), 1.E-15F), denom)));
        if (npo >= dimxp) {
            io.write(m.ocpcomm4.printf,
                     "(/' *** ERROR IN PTMEAN :'/'     XP ARRAY TOO SMALL AT PARTITION',I6/)")
                << npo + 1;
            return;
        }
        npo = npo + 1;
        if (ip > 0) {
            pmap(npo) = ip;
        }
        xp(1, npo) = hs;
        xp(2, npo) = c3.pi2 / sigp;
        if (sumek(ip) > 0.F) {
            xp(3, npo) = c3.pi2 * math::pow(sume(ip) / sumek(ip), 1.F / c1.outpar(3));
        } else {
            xp(3, npo) = 0.F;
        }
        xp(4, npo) = fortran::mod(630.F - (math::atan2(sumey(ip), sumex(ip)) / c3.degrad), 360.F);
        // SwanSpectPart.f:1449: maxss, 0. the source, inner then outer.
        xp(5, npo) = (1.F / c3.degrad) *
                     math::sqrt(fortran::maxss(
                         2.F * (1.F - math::sqrt(fortran::maxss(
                                          ((sumex(ip) * sumex(ip)) + (sumey(ip) * sumey(ip))) /
                                              (sume(ip) * sume(ip)),
                                          0.F))),
                         0.F));
        xp(6, npo) = sumew(ip) / sume(ip);
        if (xp(3, npo) > 0.F) {
            xp(7, npo) = hs / xp(3, npo);
        } else {
            xp(7, npo) = 0.F;
        }
    }
}

}  // namespace barracuda::swan
