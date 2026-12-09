// Ported from fftpack51.ftn90.

#include "service/cmfk.hpp"
#include "service/fftpack_support.hpp"

namespace barracuda::swan {

BARRACUDA_HD void cmf5kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 5});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 5, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 4, 2});
    constexpr double ti11 = 0.9510565162951536;
    constexpr double ti12 = 0.5877852522924731;
    constexpr double tr11 = 0.3090169943749474;
    constexpr double tr12 = -0.8090169943749474;

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido || na == 1)) {
        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double ti5 = cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 5);
                const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 5);
                const double ti4 = cc(2, m1, k, 1, 3) - cc(2, m1, k, 1, 4);
                const double ti3 = cc(2, m1, k, 1, 3) + cc(2, m1, k, 1, 4);
                const double tr5 = cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 5);
                const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 5);
                const double tr4 = cc(1, m1, k, 1, 3) - cc(1, m1, k, 1, 4);
                const double tr3 = cc(1, m1, k, 1, 3) + cc(1, m1, k, 1, 4);
                const double chold1 = cc(1, m1, k, 1, 1) + tr2 + tr3;
                const double chold2 = cc(2, m1, k, 1, 1) + ti2 + ti3;
                const double cr2 = cc(1, m1, k, 1, 1) + tr11 * tr2 + tr12 * tr3;
                const double ci2 = cc(2, m1, k, 1, 1) + tr11 * ti2 + tr12 * ti3;
                const double cr3 = cc(1, m1, k, 1, 1) + tr12 * tr2 + tr11 * tr3;
                const double ci3 = cc(2, m1, k, 1, 1) + tr12 * ti2 + tr11 * ti3;
                cc(1, m1, k, 1, 1) = chold1;
                cc(2, m1, k, 1, 1) = chold2;
                const double cr5 = ti11 * tr5 + ti12 * tr4;
                const double ci5 = ti11 * ti5 + ti12 * ti4;
                const double cr4 = ti12 * tr5 - ti11 * tr4;
                const double ci4 = ti12 * ti5 - ti11 * ti4;
                cc(1, m1, k, 1, 2) = cr2 - ci5;
                cc(1, m1, k, 1, 5) = cr2 + ci5;
                cc(2, m1, k, 1, 2) = ci2 + cr5;
                cc(2, m1, k, 1, 3) = ci3 + cr4;
                cc(1, m1, k, 1, 3) = cr3 - ci4;
                cc(1, m1, k, 1, 4) = cr3 + ci4;
                cc(2, m1, k, 1, 4) = ci3 - cr4;
                cc(2, m1, k, 1, 5) = ci2 - cr5;
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            const double ti5 = cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 5);
            const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 5);
            const double ti4 = cc(2, m1, k, 1, 3) - cc(2, m1, k, 1, 4);
            const double ti3 = cc(2, m1, k, 1, 3) + cc(2, m1, k, 1, 4);
            const double tr5 = cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 5);
            const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 5);
            const double tr4 = cc(1, m1, k, 1, 3) - cc(1, m1, k, 1, 4);
            const double tr3 = cc(1, m1, k, 1, 3) + cc(1, m1, k, 1, 4);
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + tr2 + tr3;
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + ti2 + ti3;
            const double cr2 = cc(1, m1, k, 1, 1) + tr11 * tr2 + tr12 * tr3;
            const double ci2 = cc(2, m1, k, 1, 1) + tr11 * ti2 + tr12 * ti3;
            const double cr3 = cc(1, m1, k, 1, 1) + tr12 * tr2 + tr11 * tr3;
            const double ci3 = cc(2, m1, k, 1, 1) + tr12 * ti2 + tr11 * ti3;
            const double cr5 = ti11 * tr5 + ti12 * tr4;
            const double ci5 = ti11 * ti5 + ti12 * ti4;
            const double cr4 = ti12 * tr5 - ti11 * tr4;
            const double ci4 = ti12 * ti5 - ti11 * ti4;
            ch(1, m2, k, 2, 1) = cr2 - ci5;
            ch(1, m2, k, 5, 1) = cr2 + ci5;
            ch(2, m2, k, 2, 1) = ci2 + cr5;
            ch(2, m2, k, 3, 1) = ci3 + cr4;
            ch(1, m2, k, 3, 1) = cr3 - ci4;
            ch(1, m2, k, 4, 1) = cr3 + ci4;
            ch(2, m2, k, 4, 1) = ci3 - cr4;
            ch(2, m2, k, 5, 1) = ci2 - cr5;
        }
    }

    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                const double ti5 = cc(2, m1, k, i, 2) - cc(2, m1, k, i, 5);
                const double ti2 = cc(2, m1, k, i, 2) + cc(2, m1, k, i, 5);
                const double ti4 = cc(2, m1, k, i, 3) - cc(2, m1, k, i, 4);
                const double ti3 = cc(2, m1, k, i, 3) + cc(2, m1, k, i, 4);
                const double tr5 = cc(1, m1, k, i, 2) - cc(1, m1, k, i, 5);
                const double tr2 = cc(1, m1, k, i, 2) + cc(1, m1, k, i, 5);
                const double tr4 = cc(1, m1, k, i, 3) - cc(1, m1, k, i, 4);
                const double tr3 = cc(1, m1, k, i, 3) + cc(1, m1, k, i, 4);
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + tr2 + tr3;
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + ti2 + ti3;
                const double cr2 = cc(1, m1, k, i, 1) + tr11 * tr2 + tr12 * tr3;
                const double ci2 = cc(2, m1, k, i, 1) + tr11 * ti2 + tr12 * ti3;
                const double cr3 = cc(1, m1, k, i, 1) + tr12 * tr2 + tr11 * tr3;
                const double ci3 = cc(2, m1, k, i, 1) + tr12 * ti2 + tr11 * ti3;
                const double cr5 = ti11 * tr5 + ti12 * tr4;
                const double ci5 = ti11 * ti5 + ti12 * ti4;
                const double cr4 = ti12 * tr5 - ti11 * tr4;
                const double ci4 = ti12 * ti5 - ti11 * ti4;
                const double dr3 = cr3 - ci4;
                const double dr4 = cr3 + ci4;
                const double di3 = ci3 + cr4;
                const double di4 = ci3 - cr4;
                const double dr5 = cr2 + ci5;
                const double dr2 = cr2 - ci5;
                const double di5 = ci2 - cr5;
                const double di2 = ci2 + cr5;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * dr2 - wa(i, 1, 2) * di2;
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * di2 + wa(i, 1, 2) * dr2;
                ch(1, m2, k, 3, i) = wa(i, 2, 1) * dr3 - wa(i, 2, 2) * di3;
                ch(2, m2, k, 3, i) = wa(i, 2, 1) * di3 + wa(i, 2, 2) * dr3;
                ch(1, m2, k, 4, i) = wa(i, 3, 1) * dr4 - wa(i, 3, 2) * di4;
                ch(2, m2, k, 4, i) = wa(i, 3, 1) * di4 + wa(i, 3, 2) * dr4;
                ch(1, m2, k, 5, i) = wa(i, 4, 1) * dr5 - wa(i, 4, 2) * di5;
                ch(2, m2, k, 5, i) = wa(i, 4, 1) * di5 + wa(i, 4, 2) * dr5;
            }
        }
    }
}

BARRACUDA_HD void cmf5kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 5});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 5, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 4, 2});
    constexpr double ti11 = -0.9510565162951536;
    constexpr double ti12 = -0.5877852522924731;
    constexpr double tr11 = 0.3090169943749474;
    constexpr double tr12 = -0.8090169943749474;

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido)) {
        const double sn = 1.0 / static_cast<double>(5 * l1);
        if (na == 1) {
            // 106
            for (int k = 1; k <= l1; ++k) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    const double ti5 = cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 5);
                    const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 5);
                    const double ti4 = cc(2, m1, k, 1, 3) - cc(2, m1, k, 1, 4);
                    const double ti3 = cc(2, m1, k, 1, 3) + cc(2, m1, k, 1, 4);
                    const double tr5 = cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 5);
                    const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 5);
                    const double tr4 = cc(1, m1, k, 1, 3) - cc(1, m1, k, 1, 4);
                    const double tr3 = cc(1, m1, k, 1, 3) + cc(1, m1, k, 1, 4);
                    ch(1, m2, k, 1, 1) = sn * (cc(1, m1, k, 1, 1) + tr2 + tr3);
                    ch(2, m2, k, 1, 1) = sn * (cc(2, m1, k, 1, 1) + ti2 + ti3);
                    const double cr2 = cc(1, m1, k, 1, 1) + tr11 * tr2 + tr12 * tr3;
                    const double ci2 = cc(2, m1, k, 1, 1) + tr11 * ti2 + tr12 * ti3;
                    const double cr3 = cc(1, m1, k, 1, 1) + tr12 * tr2 + tr11 * tr3;
                    const double ci3 = cc(2, m1, k, 1, 1) + tr12 * ti2 + tr11 * ti3;
                    const double cr5 = ti11 * tr5 + ti12 * tr4;
                    const double ci5 = ti11 * ti5 + ti12 * ti4;
                    const double cr4 = ti12 * tr5 - ti11 * tr4;
                    const double ci4 = ti12 * ti5 - ti11 * ti4;
                    ch(1, m2, k, 2, 1) = sn * (cr2 - ci5);
                    ch(1, m2, k, 5, 1) = sn * (cr2 + ci5);
                    ch(2, m2, k, 2, 1) = sn * (ci2 + cr5);
                    ch(2, m2, k, 3, 1) = sn * (ci3 + cr4);
                    ch(1, m2, k, 3, 1) = sn * (cr3 - ci4);
                    ch(1, m2, k, 4, 1) = sn * (cr3 + ci4);
                    ch(2, m2, k, 4, 1) = sn * (ci3 - cr4);
                    ch(2, m2, k, 5, 1) = sn * (ci2 - cr5);
                }
            }

            return;
        }

        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double ti5 = cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 5);
                const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 5);
                const double ti4 = cc(2, m1, k, 1, 3) - cc(2, m1, k, 1, 4);
                const double ti3 = cc(2, m1, k, 1, 3) + cc(2, m1, k, 1, 4);
                const double tr5 = cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 5);
                const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 5);
                const double tr4 = cc(1, m1, k, 1, 3) - cc(1, m1, k, 1, 4);
                const double tr3 = cc(1, m1, k, 1, 3) + cc(1, m1, k, 1, 4);
                const double chold1 = sn * (cc(1, m1, k, 1, 1) + tr2 + tr3);
                const double chold2 = sn * (cc(2, m1, k, 1, 1) + ti2 + ti3);
                const double cr2 = cc(1, m1, k, 1, 1) + tr11 * tr2 + tr12 * tr3;
                const double ci2 = cc(2, m1, k, 1, 1) + tr11 * ti2 + tr12 * ti3;
                const double cr3 = cc(1, m1, k, 1, 1) + tr12 * tr2 + tr11 * tr3;
                const double ci3 = cc(2, m1, k, 1, 1) + tr12 * ti2 + tr11 * ti3;
                cc(1, m1, k, 1, 1) = chold1;
                cc(2, m1, k, 1, 1) = chold2;
                const double cr5 = ti11 * tr5 + ti12 * tr4;
                const double ci5 = ti11 * ti5 + ti12 * ti4;
                const double cr4 = ti12 * tr5 - ti11 * tr4;
                const double ci4 = ti12 * ti5 - ti11 * ti4;
                cc(1, m1, k, 1, 2) = sn * (cr2 - ci5);
                cc(1, m1, k, 1, 5) = sn * (cr2 + ci5);
                cc(2, m1, k, 1, 2) = sn * (ci2 + cr5);
                cc(2, m1, k, 1, 3) = sn * (ci3 + cr4);
                cc(1, m1, k, 1, 3) = sn * (cr3 - ci4);
                cc(1, m1, k, 1, 4) = sn * (cr3 + ci4);
                cc(2, m1, k, 1, 4) = sn * (ci3 - cr4);
                cc(2, m1, k, 1, 5) = sn * (ci2 - cr5);
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            const double ti5 = cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 5);
            const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 5);
            const double ti4 = cc(2, m1, k, 1, 3) - cc(2, m1, k, 1, 4);
            const double ti3 = cc(2, m1, k, 1, 3) + cc(2, m1, k, 1, 4);
            const double tr5 = cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 5);
            const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 5);
            const double tr4 = cc(1, m1, k, 1, 3) - cc(1, m1, k, 1, 4);
            const double tr3 = cc(1, m1, k, 1, 3) + cc(1, m1, k, 1, 4);
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + tr2 + tr3;
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + ti2 + ti3;
            const double cr2 = cc(1, m1, k, 1, 1) + tr11 * tr2 + tr12 * tr3;
            const double ci2 = cc(2, m1, k, 1, 1) + tr11 * ti2 + tr12 * ti3;
            const double cr3 = cc(1, m1, k, 1, 1) + tr12 * tr2 + tr11 * tr3;
            const double ci3 = cc(2, m1, k, 1, 1) + tr12 * ti2 + tr11 * ti3;
            const double cr5 = ti11 * tr5 + ti12 * tr4;
            const double ci5 = ti11 * ti5 + ti12 * ti4;
            const double cr4 = ti12 * tr5 - ti11 * tr4;
            const double ci4 = ti12 * ti5 - ti11 * ti4;
            ch(1, m2, k, 2, 1) = cr2 - ci5;
            ch(1, m2, k, 5, 1) = cr2 + ci5;
            ch(2, m2, k, 2, 1) = ci2 + cr5;
            ch(2, m2, k, 3, 1) = ci3 + cr4;
            ch(1, m2, k, 3, 1) = cr3 - ci4;
            ch(1, m2, k, 4, 1) = cr3 + ci4;
            ch(2, m2, k, 4, 1) = ci3 - cr4;
            ch(2, m2, k, 5, 1) = ci2 - cr5;
        }
    }
    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                const double ti5 = cc(2, m1, k, i, 2) - cc(2, m1, k, i, 5);
                const double ti2 = cc(2, m1, k, i, 2) + cc(2, m1, k, i, 5);
                const double ti4 = cc(2, m1, k, i, 3) - cc(2, m1, k, i, 4);
                const double ti3 = cc(2, m1, k, i, 3) + cc(2, m1, k, i, 4);
                const double tr5 = cc(1, m1, k, i, 2) - cc(1, m1, k, i, 5);
                const double tr2 = cc(1, m1, k, i, 2) + cc(1, m1, k, i, 5);
                const double tr4 = cc(1, m1, k, i, 3) - cc(1, m1, k, i, 4);
                const double tr3 = cc(1, m1, k, i, 3) + cc(1, m1, k, i, 4);
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + tr2 + tr3;
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + ti2 + ti3;
                const double cr2 = cc(1, m1, k, i, 1) + tr11 * tr2 + tr12 * tr3;
                const double ci2 = cc(2, m1, k, i, 1) + tr11 * ti2 + tr12 * ti3;
                const double cr3 = cc(1, m1, k, i, 1) + tr12 * tr2 + tr11 * tr3;
                const double ci3 = cc(2, m1, k, i, 1) + tr12 * ti2 + tr11 * ti3;
                const double cr5 = ti11 * tr5 + ti12 * tr4;
                const double ci5 = ti11 * ti5 + ti12 * ti4;
                const double cr4 = ti12 * tr5 - ti11 * tr4;
                const double ci4 = ti12 * ti5 - ti11 * ti4;
                const double dr3 = cr3 - ci4;
                const double dr4 = cr3 + ci4;
                const double di3 = ci3 + cr4;
                const double di4 = ci3 - cr4;
                const double dr5 = cr2 + ci5;
                const double dr2 = cr2 - ci5;
                const double di5 = ci2 - cr5;
                const double di2 = ci2 + cr5;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * dr2 + wa(i, 1, 2) * di2;
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * di2 - wa(i, 1, 2) * dr2;
                ch(1, m2, k, 3, i) = wa(i, 2, 1) * dr3 + wa(i, 2, 2) * di3;
                ch(2, m2, k, 3, i) = wa(i, 2, 1) * di3 - wa(i, 2, 2) * dr3;
                ch(1, m2, k, 4, i) = wa(i, 3, 1) * dr4 + wa(i, 3, 2) * di4;
                ch(2, m2, k, 4, i) = wa(i, 3, 1) * di4 - wa(i, 3, 2) * dr4;
                ch(1, m2, k, 5, i) = wa(i, 4, 1) * dr5 + wa(i, 4, 2) * di5;
                ch(2, m2, k, 5, i) = wa(i, 4, 1) * di5 - wa(i, 4, 2) * dr5;
            }
        }
    }
}

}  // namespace barracuda::swan
