// Ported from fftpack51.ftn90.

#include "fortran/intrinsics.hpp"
#include "service/cmfk.hpp"
#include "service/fftpack_support.hpp"

namespace barracuda::swan {

// CMFM1B and CMFM1F pass one array as both cc and cc1, and one as both ch and
// ch1. Each loop reads one of the two arrays and writes the other.

BARRACUDA_HD void cmfgkb(int lot, int ido, int ip, int l1, int lid, int na, double* cc_,
                         double* cc1_, int im1, int in1, double* ch_, double* ch1_, int im2,
                         int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ip, ido});
    const FftArray<double, 4> cc1(cc1_, {2, in1, lid, ip});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, ido, ip});
    const FftArray<double, 4> ch1(ch1_, {2, in2, lid, ip});
    const FftArray<const double, 3> wa(wa_, {ido, ip - 1, 2});

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;
    const int ipp2 = ip + 2;
    const int ipph = (ip + 1) / 2;

    for (int ki = 1; ki <= lid; ++ki) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch1(1, m2, ki, 1) = cc1(1, m1, ki, 1);
            ch1(2, m2, ki, 1) = cc1(2, m1, ki, 1);
        }
    }

    for (int j = 2; j <= ipph; ++j) {
        const int jc = ipp2 - j;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch1(1, m2, ki, j) = cc1(1, m1, ki, j) + cc1(1, m1, ki, jc);
                ch1(1, m2, ki, jc) = cc1(1, m1, ki, j) - cc1(1, m1, ki, jc);
                ch1(2, m2, ki, j) = cc1(2, m1, ki, j) + cc1(2, m1, ki, jc);
                ch1(2, m2, ki, jc) = cc1(2, m1, ki, j) - cc1(2, m1, ki, jc);
            }
        }
    }

    for (int j = 2; j <= ipph; ++j) {
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc1(1, m1, ki, 1) = cc1(1, m1, ki, 1) + ch1(1, m2, ki, j);
                cc1(2, m1, ki, 1) = cc1(2, m1, ki, 1) + ch1(2, m2, ki, j);
            }
        }
    }

    for (int l = 2; l <= ipph; ++l) {
        const int lc = ipp2 - l;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc1(1, m1, ki, l) = ch1(1, m2, ki, 1) + wa(1, l - 1, 1) * ch1(1, m2, ki, 2);
                cc1(1, m1, ki, lc) = wa(1, l - 1, 2) * ch1(1, m2, ki, ip);
                cc1(2, m1, ki, l) = ch1(2, m2, ki, 1) + wa(1, l - 1, 1) * ch1(2, m2, ki, 2);
                cc1(2, m1, ki, lc) = wa(1, l - 1, 2) * ch1(2, m2, ki, ip);
            }
        }
        for (int j = 3; j <= ipph; ++j) {
            const int jc = ipp2 - j;
            const int idlj = fortran::mod((l - 1) * (j - 1), ip);
            const double war = wa(1, idlj, 1);
            const double wai = wa(1, idlj, 2);
            for (int ki = 1; ki <= lid; ++ki) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    cc1(1, m1, ki, l) = cc1(1, m1, ki, l) + war * ch1(1, m2, ki, j);
                    cc1(1, m1, ki, lc) = cc1(1, m1, ki, lc) + wai * ch1(1, m2, ki, jc);
                    cc1(2, m1, ki, l) = cc1(2, m1, ki, l) + war * ch1(2, m2, ki, j);
                    cc1(2, m1, ki, lc) = cc1(2, m1, ki, lc) + wai * ch1(2, m2, ki, jc);
                }
            }
        }
    }

    if (!(1 < ido || na == 1)) {
        for (int j = 2; j <= ipph; ++j) {
            const int jc = ipp2 - j;
            for (int ki = 1; ki <= lid; ++ki) {
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    const double chold1 = cc1(1, m1, ki, j) - cc1(2, m1, ki, jc);
                    const double chold2 = cc1(1, m1, ki, j) + cc1(2, m1, ki, jc);
                    cc1(1, m1, ki, j) = chold1;
                    cc1(2, m1, ki, jc) = cc1(2, m1, ki, j) - cc1(1, m1, ki, jc);
                    cc1(2, m1, ki, j) = cc1(2, m1, ki, j) + cc1(1, m1, ki, jc);
                    cc1(1, m1, ki, jc) = chold2;
                }
            }
        }

        return;
    }

    // 136
    for (int ki = 1; ki <= lid; ++ki) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch1(1, m2, ki, 1) = cc1(1, m1, ki, 1);
            ch1(2, m2, ki, 1) = cc1(2, m1, ki, 1);
        }
    }

    for (int j = 2; j <= ipph; ++j) {
        const int jc = ipp2 - j;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch1(1, m2, ki, j) = cc1(1, m1, ki, j) - cc1(2, m1, ki, jc);
                ch1(1, m2, ki, jc) = cc1(1, m1, ki, j) + cc1(2, m1, ki, jc);
                ch1(2, m2, ki, jc) = cc1(2, m1, ki, j) - cc1(1, m1, ki, jc);
                ch1(2, m2, ki, j) = cc1(2, m1, ki, j) + cc1(1, m1, ki, jc);
            }
        }
    }

    if (ido == 1) {
        return;
    }

    for (int i = 1; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc(1, m1, k, 1, i) = ch(1, m2, k, i, 1);
                cc(2, m1, k, 1, i) = ch(2, m2, k, i, 1);
            }
        }
    }

    for (int j = 2; j <= ip; ++j) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc(1, m1, k, j, 1) = ch(1, m2, k, 1, j);
                cc(2, m1, k, j, 1) = ch(2, m2, k, 1, j);
            }
        }
    }

    for (int j = 2; j <= ip; ++j) {
        for (int i = 2; i <= ido; ++i) {
            for (int k = 1; k <= l1; ++k) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    cc(1, m1, k, j, i) =
                        wa(i, j - 1, 1) * ch(1, m2, k, i, j) - wa(i, j - 1, 2) * ch(2, m2, k, i, j);
                    cc(2, m1, k, j, i) =
                        wa(i, j - 1, 1) * ch(2, m2, k, i, j) + wa(i, j - 1, 2) * ch(1, m2, k, i, j);
                }
            }
        }
    }
}

BARRACUDA_HD void cmfgkf(int lot, int ido, int ip, int l1, int lid, int na, double* cc_,
                         double* cc1_, int im1, int in1, double* ch_, double* ch1_, int im2,
                         int in2, const double* wa_) {
    const FftArray<double, 5> cc(cc_, {2, in1, l1, ip, ido});
    const FftArray<double, 4> cc1(cc1_, {2, in1, lid, ip});
    const FftArray<double, 5> ch(ch_, {2, in2, l1, ido, ip});
    const FftArray<double, 4> ch1(ch1_, {2, in2, lid, ip});
    const FftArray<const double, 3> wa(wa_, {ido, ip - 1, 2});

    const int m1d = (lot - 1) * im1 + 1;
    const int m2s = 1 - im2;
    const int ipp2 = ip + 2;
    const int ipph = (ip + 1) / 2;
    for (int ki = 1; ki <= lid; ++ki) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch1(1, m2, ki, 1) = cc1(1, m1, ki, 1);
            ch1(2, m2, ki, 1) = cc1(2, m1, ki, 1);
        }
    }

    for (int j = 2; j <= ipph; ++j) {
        const int jc = ipp2 - j;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch1(1, m2, ki, j) = cc1(1, m1, ki, j) + cc1(1, m1, ki, jc);
                ch1(1, m2, ki, jc) = cc1(1, m1, ki, j) - cc1(1, m1, ki, jc);
                ch1(2, m2, ki, j) = cc1(2, m1, ki, j) + cc1(2, m1, ki, jc);
                ch1(2, m2, ki, jc) = cc1(2, m1, ki, j) - cc1(2, m1, ki, jc);
            }
        }
    }
    for (int j = 2; j <= ipph; ++j) {
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc1(1, m1, ki, 1) = cc1(1, m1, ki, 1) + ch1(1, m2, ki, j);
                cc1(2, m1, ki, 1) = cc1(2, m1, ki, 1) + ch1(2, m2, ki, j);
            }
        }
    }
    for (int l = 2; l <= ipph; ++l) {
        const int lc = ipp2 - l;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc1(1, m1, ki, l) = ch1(1, m2, ki, 1) + wa(1, l - 1, 1) * ch1(1, m2, ki, 2);
                cc1(1, m1, ki, lc) = -(wa(1, l - 1, 2) * ch1(1, m2, ki, ip));
                cc1(2, m1, ki, l) = ch1(2, m2, ki, 1) + wa(1, l - 1, 1) * ch1(2, m2, ki, 2);
                cc1(2, m1, ki, lc) = -(wa(1, l - 1, 2) * ch1(2, m2, ki, ip));
            }
        }
        for (int j = 3; j <= ipph; ++j) {
            const int jc = ipp2 - j;
            const int idlj = fortran::mod((l - 1) * (j - 1), ip);
            const double war = wa(1, idlj, 1);
            const double wai = -wa(1, idlj, 2);
            for (int ki = 1; ki <= lid; ++ki) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    cc1(1, m1, ki, l) = cc1(1, m1, ki, l) + war * ch1(1, m2, ki, j);
                    cc1(1, m1, ki, lc) = cc1(1, m1, ki, lc) + wai * ch1(1, m2, ki, jc);
                    cc1(2, m1, ki, l) = cc1(2, m1, ki, l) + war * ch1(2, m2, ki, j);
                    cc1(2, m1, ki, lc) = cc1(2, m1, ki, lc) + wai * ch1(2, m2, ki, jc);
                }
            }
        }
    }
    if (!(1 < ido)) {
        const double sn = 1.0 / static_cast<double>(ip * l1);
        if (na == 1) {
            // 146
            for (int ki = 1; ki <= lid; ++ki) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    ch1(1, m2, ki, 1) = sn * cc1(1, m1, ki, 1);
                    ch1(2, m2, ki, 1) = sn * cc1(2, m1, ki, 1);
                }
            }
            for (int j = 2; j <= ipph; ++j) {
                const int jc = ipp2 - j;
                for (int ki = 1; ki <= lid; ++ki) {
                    int m2 = m2s;
                    for (int m1 = 1; m1 <= m1d; m1 += im1) {
                        m2 = m2 + im2;
                        ch1(1, m2, ki, j) = sn * (cc1(1, m1, ki, j) - cc1(2, m1, ki, jc));
                        ch1(2, m2, ki, j) = sn * (cc1(2, m1, ki, j) + cc1(1, m1, ki, jc));
                        ch1(1, m2, ki, jc) = sn * (cc1(1, m1, ki, j) + cc1(2, m1, ki, jc));
                        ch1(2, m2, ki, jc) = sn * (cc1(2, m1, ki, j) - cc1(1, m1, ki, jc));
                    }
                }
            }

            return;
        }
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc1(1, m1, ki, 1) = sn * cc1(1, m1, ki, 1);
                cc1(2, m1, ki, 1) = sn * cc1(2, m1, ki, 1);
            }
        }
        for (int j = 2; j <= ipph; ++j) {
            const int jc = ipp2 - j;
            for (int ki = 1; ki <= lid; ++ki) {
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    const double chold1 = sn * (cc1(1, m1, ki, j) - cc1(2, m1, ki, jc));
                    const double chold2 = sn * (cc1(1, m1, ki, j) + cc1(2, m1, ki, jc));
                    cc1(1, m1, ki, j) = chold1;
                    cc1(2, m1, ki, jc) = sn * (cc1(2, m1, ki, j) - cc1(1, m1, ki, jc));
                    cc1(2, m1, ki, j) = sn * (cc1(2, m1, ki, j) + cc1(1, m1, ki, jc));
                    cc1(1, m1, ki, jc) = chold2;
                }
            }
        }

        return;
    }

    // 136
    for (int ki = 1; ki <= lid; ++ki) {
        int m2 = m2s;
        for (int m1 = 1; m1 <= m1d; m1 += im1) {
            m2 = m2 + im2;
            ch1(1, m2, ki, 1) = cc1(1, m1, ki, 1);
            ch1(2, m2, ki, 1) = cc1(2, m1, ki, 1);
        }
    }
    for (int j = 2; j <= ipph; ++j) {
        const int jc = ipp2 - j;
        for (int ki = 1; ki <= lid; ++ki) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                ch1(1, m2, ki, j) = cc1(1, m1, ki, j) - cc1(2, m1, ki, jc);
                ch1(2, m2, ki, j) = cc1(2, m1, ki, j) + cc1(1, m1, ki, jc);
                ch1(1, m2, ki, jc) = cc1(1, m1, ki, j) + cc1(2, m1, ki, jc);
                ch1(2, m2, ki, jc) = cc1(2, m1, ki, j) - cc1(1, m1, ki, jc);
            }
        }
    }
    for (int i = 1; i <= ido; ++i) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc(1, m1, k, 1, i) = ch(1, m2, k, i, 1);
                cc(2, m1, k, 1, i) = ch(2, m2, k, i, 1);
            }
        }
    }
    for (int j = 2; j <= ip; ++j) {
        for (int k = 1; k <= l1; ++k) {
            int m2 = m2s;
            for (int m1 = 1; m1 <= m1d; m1 += im1) {
                m2 = m2 + im2;
                cc(1, m1, k, j, 1) = ch(1, m2, k, 1, j);
                cc(2, m1, k, j, 1) = ch(2, m2, k, 1, j);
            }
        }
    }
    for (int j = 2; j <= ip; ++j) {
        for (int i = 2; i <= ido; ++i) {
            for (int k = 1; k <= l1; ++k) {
                int m2 = m2s;
                for (int m1 = 1; m1 <= m1d; m1 += im1) {
                    m2 = m2 + im2;
                    cc(1, m1, k, j, i) =
                        wa(i, j - 1, 1) * ch(1, m2, k, i, j) + wa(i, j - 1, 2) * ch(2, m2, k, i, j);
                    cc(2, m1, k, j, i) =
                        wa(i, j - 1, 1) * ch(2, m2, k, i, j) - wa(i, j - 1, 2) * ch(1, m2, k, i, j);
                }
            }
        }
    }
}

}  // namespace barracuda::swan
