// Ported from fftpack51.ftn90.

#include "service/cmfk.hpp"
#include "service/fftpack_support.hpp"

namespace barracuda::swan {

BARRACUDA_HD void cmf2kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 2});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 2, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 1, 2});

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido || na == 1)) {
        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double chold1 = cc(1, m1, k, 1, 1) + cc(1, m1, k, 1, 2);
                cc(1, m1, k, 1, 2) = cc(1, m1, k, 1, 1) - cc(1, m1, k, 1, 2);
                cc(1, m1, k, 1, 1) = chold1;
                const double chold2 = cc(2, m1, k, 1, 1) + cc(2, m1, k, 1, 2);
                cc(2, m1, k, 1, 2) = cc(2, m1, k, 1, 1) - cc(2, m1, k, 1, 2);
                cc(2, m1, k, 1, 1) = chold2;
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + cc(1, m1, k, 1, 2);
            ch(1, m2, k, 2, 1) = cc(1, m1, k, 1, 1) - cc(1, m1, k, 1, 2);
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + cc(2, m1, k, 1, 2);
            ch(2, m2, k, 2, 1) = cc(2, m1, k, 1, 1) - cc(2, m1, k, 1, 2);
        }
    }

    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + cc(1, m1, k, i, 2);
                const double tr2 = cc(1, m1, k, i, 1) - cc(1, m1, k, i, 2);
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + cc(2, m1, k, i, 2);
                const double ti2 = cc(2, m1, k, i, 1) - cc(2, m1, k, i, 2);
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * ti2 + wa(i, 1, 2) * tr2;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * tr2 - wa(i, 1, 2) * ti2;
            }
        }
    }
}

BARRACUDA_HD void cmf2kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ido, 2});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, 2, ido});
    const FftArray<const double, 3> wa(wa_, {ido, 1, 2});

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;

    if (!(1 < ido)) {
        const double sn = 1.0 / static_cast<double>(2 * l1);
        if (na == 1) {
            // 106
            for (int k = 1; k <= l1; ++k) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    ch(1, m2, k, 1, 1) = sn * (cc(1, m1, k, 1, 1) + cc(1, m1, k, 1, 2));
                    ch(1, m2, k, 2, 1) = sn * (cc(1, m1, k, 1, 1) - cc(1, m1, k, 1, 2));
                    ch(2, m2, k, 1, 1) = sn * (cc(2, m1, k, 1, 1) + cc(2, m1, k, 1, 2));
                    ch(2, m2, k, 2, 1) = sn * (cc(2, m1, k, 1, 1) - cc(2, m1, k, 1, 2));
                }
            }

            return;
        }

        for (int k = 1; k <= l1; ++k) {
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                const double chold1 = sn * (cc(1, m1, k, 1, 1) + cc(1, m1, k, 1, 2));
                cc(1, m1, k, 1, 2) = sn * (cc(1, m1, k, 1, 1) - cc(1, m1, k, 1, 2));
                cc(1, m1, k, 1, 1) = chold1;
                const double chold2 = sn * (cc(2, m1, k, 1, 1) + cc(2, m1, k, 1, 2));
                cc(2, m1, k, 1, 2) = sn * (cc(2, m1, k, 1, 1) - cc(2, m1, k, 1, 2));
                cc(2, m1, k, 1, 1) = chold2;
            }
        }

        return;
    }

    // 102
    for (int k = 1; k <= l1; ++k) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch(1, m2, k, 1, 1) = cc(1, m1, k, 1, 1) + cc(1, m1, k, 1, 2);
            ch(1, m2, k, 2, 1) = cc(1, m1, k, 1, 1) - cc(1, m1, k, 1, 2);
            ch(2, m2, k, 1, 1) = cc(2, m1, k, 1, 1) + cc(2, m1, k, 1, 2);
            ch(2, m2, k, 2, 1) = cc(2, m1, k, 1, 1) - cc(2, m1, k, 1, 2);
        }
    }

    for (int i = 2; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch(1, m2, k, 1, i) = cc(1, m1, k, i, 1) + cc(1, m1, k, i, 2);
                const double tr2 = cc(1, m1, k, i, 1) - cc(1, m1, k, i, 2);
                ch(2, m2, k, 1, i) = cc(2, m1, k, i, 1) + cc(2, m1, k, i, 2);
                const double ti2 = cc(2, m1, k, i, 1) - cc(2, m1, k, i, 2);
                ch(2, m2, k, 2, i) = wa(i, 1, 1) * ti2 - wa(i, 1, 2) * tr2;
                ch(1, m2, k, 2, i) = wa(i, 1, 1) * tr2 + wa(i, 1, 2) * ti2;
            }
        }
    }
}

}  // namespace barracuda::swan
