// Ported from fftpack51.ftn90.

#include "service/cmfk.hpp"
#include "service/fftpack_support.hpp"

namespace barracuda::swan {

BARRACUDA_HD void cmf3kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 3});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 3, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 2, 2});
    constexpr double taui = 0.866025403784439;
    constexpr double taur = -0.5;

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido || na == 1)) {
        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 3);
                const double cr2 = cc(1, m1, k, 1, 1) + taur * tr2;
                cc(1, m1, k, 1, 1) = cc(1, m1, k, 1, 1) + tr2;
                const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 3);
                const double ci2 = cc(2, m1, k, 1, 1) + taur * ti2;
                cc(2, m1, k, 1, 1) = cc(2, m1, k, 1, 1) + ti2;
                const double cr3 = taui * (cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 3));
                const double ci3 = taui * (cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 3));
                cc(1, m1, k, 1, 2) = cr2 - ci3;
                cc(1, m1, k, 1, 3) = cr2 + ci3;
                cc(2, m1, k, 1, 2) = ci2 + cr3;
                cc(2, m1, k, 1, 3) = ci2 - cr3;
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 3);
            const double cr2 = cc(1, m1, k, 1, 1) + taur * tr2;
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + tr2;
            const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 3);
            const double ci2 = cc(2, m1, k, 1, 1) + taur * ti2;
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + ti2;
            const double cr3 = taui * (cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 3));
            const double ci3 = taui * (cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 3));
            ch(1, m2, k, 2, 1) = cr2 - ci3;
            ch(1, m2, k, 3, 1) = cr2 + ci3;
            ch(2, m2, k, 2, 1) = ci2 + cr3;
            ch(2, m2, k, 3, 1) = ci2 - cr3;
        }
    }

    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                const double tr2 = cc(1, m1, k, i, 2) + cc(1, m1, k, i, 3);
                const double cr2 = cc(1, m1, k, i, 1) + taur * tr2;
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + tr2;
                const double ti2 = cc(2, m1, k, i, 2) + cc(2, m1, k, i, 3);
                const double ci2 = cc(2, m1, k, i, 1) + taur * ti2;
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + ti2;
                const double cr3 = taui * (cc(1, m1, k, i, 2) - cc(1, m1, k, i, 3));
                const double ci3 = taui * (cc(2, m1, k, i, 2) - cc(2, m1, k, i, 3));
                const double dr2 = cr2 - ci3;
                const double dr3 = cr2 + ci3;
                const double di2 = ci2 + cr3;
                const double di3 = ci2 - cr3;
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * di2 + wa(i, 1, 2) * dr2;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * dr2 - wa(i, 1, 2) * di2;
                ch(2, m2, k, 3, i) = wa(i, 2, 1) * di3 + wa(i, 2, 2) * dr3;
                ch(1, m2, k, 3, i) = wa(i, 2, 1) * dr3 - wa(i, 2, 2) * di3;
            }
        }
    }
}

BARRACUDA_HD void cmf3kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 3});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 3, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 2, 2});
    constexpr double taui = -0.866025403784439;
    constexpr double taur = -0.5;

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido)) {
        const double sn = 1.0 / static_cast<double>(3 * l1);
        if (na == 1) {
            // 106
            for (int k = 1; k <= l1; ++k) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 3);
                    const double cr2 = cc(1, m1, k, 1, 1) + taur * tr2;
                    ch(1, m2, k, 1, 1) = sn * (cc(1, m1, k, 1, 1) + tr2);
                    const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 3);
                    const double ci2 = cc(2, m1, k, 1, 1) + taur * ti2;
                    ch(2, m2, k, 1, 1) = sn * (cc(2, m1, k, 1, 1) + ti2);
                    const double cr3 = taui * (cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 3));
                    const double ci3 = taui * (cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 3));
                    ch(1, m2, k, 2, 1) = sn * (cr2 - ci3);
                    ch(1, m2, k, 3, 1) = sn * (cr2 + ci3);
                    ch(2, m2, k, 2, 1) = sn * (ci2 + cr3);
                    ch(2, m2, k, 3, 1) = sn * (ci2 - cr3);
                }
            }

            return;
        }

        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 3);
                const double cr2 = cc(1, m1, k, 1, 1) + taur * tr2;
                cc(1, m1, k, 1, 1) = sn * (cc(1, m1, k, 1, 1) + tr2);
                const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 3);
                const double ci2 = cc(2, m1, k, 1, 1) + taur * ti2;
                cc(2, m1, k, 1, 1) = sn * (cc(2, m1, k, 1, 1) + ti2);
                const double cr3 = taui * (cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 3));
                const double ci3 = taui * (cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 3));
                cc(1, m1, k, 1, 2) = sn * (cr2 - ci3);
                cc(1, m1, k, 1, 3) = sn * (cr2 + ci3);
                cc(2, m1, k, 1, 2) = sn * (ci2 + cr3);
                cc(2, m1, k, 1, 3) = sn * (ci2 - cr3);
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            const double tr2 = cc(1, m1, k, 1, 2) + cc(1, m1, k, 1, 3);
            const double cr2 = cc(1, m1, k, 1, 1) + taur * tr2;
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + tr2;
            const double ti2 = cc(2, m1, k, 1, 2) + cc(2, m1, k, 1, 3);
            const double ci2 = cc(2, m1, k, 1, 1) + taur * ti2;
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + ti2;
            const double cr3 = taui * (cc(1, m1, k, 1, 2) - cc(1, m1, k, 1, 3));
            const double ci3 = taui * (cc(2, m1, k, 1, 2) - cc(2, m1, k, 1, 3));
            ch(1, m2, k, 2, 1) = cr2 - ci3;
            ch(1, m2, k, 3, 1) = cr2 + ci3;
            ch(2, m2, k, 2, 1) = ci2 + cr3;
            ch(2, m2, k, 3, 1) = ci2 - cr3;
        }
    }
    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                const double tr2 = cc(1, m1, k, i, 2) + cc(1, m1, k, i, 3);
                const double cr2 = cc(1, m1, k, i, 1) + taur * tr2;
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + tr2;
                const double ti2 = cc(2, m1, k, i, 2) + cc(2, m1, k, i, 3);
                const double ci2 = cc(2, m1, k, i, 1) + taur * ti2;
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + ti2;
                const double cr3 = taui * (cc(1, m1, k, i, 2) - cc(1, m1, k, i, 3));
                const double ci3 = taui * (cc(2, m1, k, i, 2) - cc(2, m1, k, i, 3));
                const double dr2 = cr2 - ci3;
                const double dr3 = cr2 + ci3;
                const double di2 = ci2 + cr3;
                const double di3 = ci2 - cr3;
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * di2 - wa(i, 1, 2) * dr2;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * dr2 + wa(i, 1, 2) * di2;
                ch(2, m2, k, 3, i) = wa(i, 2, 1) * di3 - wa(i, 2, 2) * dr3;
                ch(1, m2, k, 3, i) = wa(i, 2, 1) * dr3 + wa(i, 2, 2) * di3;
            }
        }
    }
}

}  // namespace barracuda::swan
