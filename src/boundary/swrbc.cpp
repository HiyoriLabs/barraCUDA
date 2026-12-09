// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "boundary/swrbc.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swrbc(model::Modules& m, fortran::Io& io, float* compda_) {
    static int ient = 0;
    strace(m, io, ient, "SWRBC");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const model::Swcomm1& c1 = m.swcomm1;
    const model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    const model::SwanGriddata& gd = m.swangriddata;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<float, 2> compda(compda_, {mcgrd, c3.mcmvar});

    if (c4.itest >= 100 || m.swcomm4.intes >= 30) {
        io.write(c4.printf, "*") << "  " << c3.icur << c2.igtype(2);
        io.write(c4.printf, "*") << "******** In subroutine SWRBC *******";
        if (c3.icur == 1) {
            io.write(c4.printf, "('P.index',5X,'coord.',14X,'depth',13X,'UX',13X,'UY')");
        } else {
            io.write(c4.printf, "('P.index',5X,'coord.',14X,'depth')");
        }
    }

    // The dummy grid point 1.
    compda(1, c3.jdp2) = -1.F;
    if (c3.jdp1 > 1) {
        compda(1, c3.jdp1) = -1.F;
    }
    if (c3.jdp3 > 1) {
        compda(1, c3.jdp3) = -1.F;
    }
    if (c2.varwlv) {
        compda(1, c3.jwlv2) = 0.F;
        if (c3.jwlv1 > 1) {
            compda(1, c3.jwlv1) = 0.F;
        }
        if (c3.jwlv3 > 1) {
            compda(1, c3.jwlv3) = 0.F;
        }
    }
    if (c3.icur > 0) {
        compda(1, c3.jvx2) = 0.F;
        compda(1, c3.jvy2) = 0.F;
        if (c3.jvx1 > 1) {
            compda(1, c3.jvx1) = 0.F;
        }
        if (c3.jvy1 > 1) {
            compda(1, c3.jvy1) = 0.F;
        }
        if (c3.jvx3 > 1) {
            compda(1, c3.jvx3) = 0.F;
        }
        if (c3.jvy3 > 1) {
            compda(1, c3.jvy3) = 0.F;
        }
    }
    if (c2.varfr) {
        compda(1, c3.jfrc2) = 0.F;
        compda(1, c3.jfrc3) = 0.F;
    } else if (c3.jfrc2 > 1) {
        compda(1, c3.jfrc2) = 0.F;
    }
    if (c2.varwi) {
        compda(1, c3.jwx2) = 0.F;
        compda(1, c3.jwy2) = 0.F;
        if (c3.jwx3 > 1) {
            compda(1, c3.jwx3) = 0.F;
        }
        if (c3.jwy3 > 1) {
            compda(1, c3.jwy3) = 0.F;
        }
    }
    if (c2.varast) {
        compda(1, c3.jastd2) = 0.F;
        compda(1, c3.jastd3) = 0.F;
    }
    if (c2.varmud) {
        compda(1, c3.jmudl1) = 0.F;
        compda(1, c3.jmudl2) = 0.F;
        compda(1, c3.jmudl3) = 0.F;
    }
    if (c2.varnpl) {
        compda(1, c3.jnpla2) = 0.F;
        compda(1, c3.jnpla3) = 0.F;
    }
    if (c2.vartur) {
        compda(1, c3.jturb2) = 0.F;
        compda(1, c3.jturb3) = 0.F;
    }
    if (c2.varaice) {
        compda(1, c3.jaice2) = 0.F;
        compda(1, c3.jaice3) = 0.F;
    }
    if (c2.varhice) {
        compda(1, c3.jhice2) = 0.F;
        compda(1, c3.jhice3) = 0.F;
    }
    if (c2.varhss) {
        compda(1, c3.jhss2) = 0.F;
        compda(1, c3.jhss3) = 0.F;
    }
    if (c2.vartss) {
        compda(1, c3.jtss2) = 0.F;
        compda(1, c3.jtss3) = 0.F;
    }
    if (c2.vardss) {
        compda(1, c3.jdss2) = 0.F;
        compda(1, c3.jdss3) = 0.F;
    }
    compda(1, c3.jbotlv) = 0.F;

    // The currents, limited to PNUMS(18) times the shallow water wave
    // speed, turned to the computational grid. The other quantities of the
    // structured and unstructured loops below follow the same pattern.
    const auto current = [&](int indx, float depw, float uu, float vv, auto&& report) {
        if (depw > 0.F) {
            const float vtot = math::sqrt((uu * uu) + (vv * vv));
            const float cgmax = c3.pnums(18) * math::sqrt(c3.grav * depw);
            if (vtot > cgmax) {
                const float cgfact = cgmax / vtot;
                uu = uu * cgfact;
                vv = vv * cgfact;
                report();
            }
            compda(indx, c3.jvx2) = (uu * c2.cosvc) + (vv * c2.sinvc);
            compda(indx, c3.jvy2) = -(uu * c2.sinvc) + (vv * c2.cosvc);
        } else {
            compda(indx, c3.jvx2) = 0.F;
            compda(indx, c3.jvy2) = 0.F;
        }
        if (c3.jvx1 > 1) {
            compda(indx, c3.jvx1) = compda(indx, c3.jvx2);
        }
        if (c3.jvy1 > 1) {
            compda(indx, c3.jvy1) = compda(indx, c3.jvy2);
        }
        if (c3.jvx3 > 1) {
            compda(indx, c3.jvx3) = compda(indx, c3.jvx2);
        }
        if (c3.jvy3 > 1) {
            compda(indx, c3.jvy3) = compda(indx, c3.jvy2);
        }
    };
    const auto turbulence = [&](int indx) {
        const float uu = compda(indx, c3.jvx2);
        const float vv = compda(indx, c3.jvy2);
        return (c3.pturbv(2) * math::sqrt((uu * uu) + (vv * vv))) * compda(indx, c3.jdp2);
    };

    // The structured grid.
    for (int ix = 1; ix <= c3.mxc; ++ix) {
        for (int iy = 1; iy <= c3.myc; ++iy) {
            const int indx = g.kgrpnt(ix, iy);
            if (indx <= 0 || indx > mcgrd) {
                msgerr(m, io, 3, "Grid error in subr. SWRBC");
                io.write(c4.printf, "(' IX, IY, INDX, MCGRD: ', 4I7)") << ix << iy << indx << mcgrd;
                continue;
            }
            if (indx == 1) {
                continue;
            }
            const float xp = g.xcgrid(ix, iy);
            const float yp = g.ycgrid(ix, iy);

            float dep = 0.F;
            if (c3.ibrag == 0) {
                dep = svalqi(m, io, xp, yp, 1, g.depth.data(), 1, ix, iy);
            } else {
                dep = m.swanbraggscat.dpmean(indx);
            }
            compda(indx, c3.jbotlv) = dep;

            if (c2.varwlv) {
                const float wlvl = svalqi(m, io, xp, yp, 7, g.wlevl.data(), 1, ix, iy);
                compda(indx, c3.jwlv2) = wlvl;
                if (c3.jwlv1 > 1) {
                    compda(indx, c3.jwlv1) = wlvl;
                }
                if (c3.jwlv3 > 1) {
                    compda(indx, c3.jwlv3) = wlvl;
                }
                dep = dep + wlvl;
            }

            const float depw = dep + c3.wlev;
            compda(indx, c3.jdp2) = depw;
            if (c3.jdp1 > 1) {
                compda(indx, c3.jdp1) = depw;
            }
            if (c3.jdp3 > 1) {
                compda(indx, c3.jdp3) = depw;
            }

            if (c3.icur == 1 && c2.igtype(2) >= 1) {
                float uu = 0.F;
                float vv = 0.F;
                if (depw > 0.F) {
                    uu = svalqi(m, io, xp, yp, 2, g.uxb.data(), 0, ix, iy);
                    vv = svalqi(m, io, xp, yp, 3, g.uyb.data(), 0, ix, iy);
                }
                current(indx, depw, uu, vv, [&] {
                    if (c1.errpts > 0 && m.m_parall.iammaster) {
                        io.write(c1.errpts, "(I4, 1X, I4, 1X, I2)")
                            << ix + m.m_parall.mxf - 1 << iy + m.m_parall.myf - 1 << 1;
                    }
                });
            }

            if (c4.itest >= 100 || m.swcomm4.intes >= 30) {
                if (c3.icur == 1) {
                    io.write(c4.printf, "(1X,I5,2X,5(E11.4,2X))")
                        << g.kgrpnt(ix, iy) << xp << yp << compda(indx, c3.jdp2)
                        << compda(indx, c3.jvx2) << compda(indx, c3.jvy2);
                } else {
                    io.write(c4.printf, "(1X,I5,2X,3(E11.4,2X))")
                        << g.kgrpnt(ix, iy) << xp << yp << compda(indx, c3.jdp2);
                }
            }

            if (c2.varfr) {
                const float fri = svalqi(m, io, xp, yp, 4, g.fric.data(), 1, ix, iy);
                compda(indx, c3.jfrc2) = fri;
                compda(indx, c3.jfrc3) = fri;
            }

            if (c2.varwi) {
                const float uu = svalqi(m, io, xp, yp, 5, g.wxi.data(), 0, ix, iy);
                const float vv = svalqi(m, io, xp, yp, 6, g.wyi.data(), 0, ix, iy);
                compda(indx, c3.jwx2) = (uu * c2.coswc) + (vv * c2.sinwc);
                compda(indx, c3.jwy2) = -(uu * c2.sinwc) + (vv * c2.coswc);
                if (c3.jwx3 > 1) {
                    compda(indx, c3.jwx3) = compda(indx, c3.jwx2);
                }
                if (c3.jwy3 > 1) {
                    compda(indx, c3.jwy3) = compda(indx, c3.jwy2);
                }
            }

            if (c2.varast) {
                const float astd = svalqi(m, io, xp, yp, 10, g.astdf.data(), 1, ix, iy);
                compda(indx, c3.jastd2) = astd;
                compda(indx, c3.jastd3) = astd;
            }

            if (c2.varnpl) {
                const float xnpl = svalqi(m, io, xp, yp, 11, g.nplaf.data(), 1, ix, iy);
                compda(indx, c3.jnpla2) = xnpl;
                compda(indx, c3.jnpla3) = xnpl;
            }

            if (c2.vartur) {
                float xtur = 0.F;
                if (c3.pturbv(2) < 0.F) {
                    xtur = svalqi(m, io, xp, yp, 12, g.turbf.data(), 0, ix, iy);
                } else {
                    xtur = turbulence(indx);
                }
                compda(indx, c3.jturb2) = xtur;
                compda(indx, c3.jturb3) = xtur;
            }

            if (c2.varmud) {
                const float xmud = svalqi(m, io, xp, yp, 13, g.mudlf.data(), 1, ix, iy);
                compda(indx, c3.jmudl1) = xmud;
                compda(indx, c3.jmudl2) = xmud;
                compda(indx, c3.jmudl3) = xmud;
            }

            if (c2.varaice) {
                const float xaice = svalqi(m, io, xp, yp, 14, g.aicef.data(), 1, ix, iy);
                compda(indx, c3.jaice2) = xaice;
                compda(indx, c3.jaice3) = xaice;
            }

            if (c2.varhice) {
                const float xhice = svalqi(m, io, xp, yp, 15, g.hicef.data(), 1, ix, iy);
                compda(indx, c3.jhice2) = xhice;
                compda(indx, c3.jhice3) = xhice;
            }

            if (c2.varhss) {
                const float xhss = svalqi(m, io, xp, yp, 16, g.hssf.data(), 1, ix, iy);
                compda(indx, c3.jhss2) = xhss;
                compda(indx, c3.jhss3) = xhss;
            }

            if (c2.vartss) {
                const float xtss = svalqi(m, io, xp, yp, 17, g.tssf.data(), 1, ix, iy);
                compda(indx, c3.jtss2) = xtss;
                compda(indx, c3.jtss3) = xtss;
            }

            if (c2.vardss) {
                const float xdss = svalqi(m, io, xp, yp, 18, g.dssf.data(), 1, ix, iy);
                compda(indx, c3.jdss2) = xdss;
                compda(indx, c3.jdss3) = xdss;
            }
        }
    }

    // The unstructured grid: a quantity given on the computational grid
    // itself (IGTYPE 3) is taken at the vertex.
    const auto field = [&](int igrid, fortran::Array<float, 1>& arrinp, int zero, float xp,
                           float yp, int jvert) {
        if (c2.igtype(igrid) == 3) {
            return arrinp(jvert);
        }
        return svalqi(m, io, xp, yp, igrid, arrinp.data(), zero, 0, 0);
    };
    for (int indx = 1; indx <= gd.nverts; ++indx) {
        const float xp = gd.xcugrd(indx);
        const float yp = gd.ycugrd(indx);

        int jvert = 0;
        if (!m.m_parall.parll) {
            jvert = indx;
        } else {
            jvert = gd.ivertg(indx);
        }

        float dep = 0.F;
        if (c2.igtype(1) == 3) {
            dep = g.depth(jvert);
        } else {
            if (c3.ibrag == 0) {
                dep = svalqi(m, io, xp, yp, 1, g.depth.data(), 1, 0, 0);
            } else {
                dep = m.swanbraggscat.dpmean(indx);
            }
        }
        compda(indx, c3.jbotlv) = dep;

        if (c2.varwlv) {
            const float wlvl = field(7, g.wlevl, 1, xp, yp, jvert);
            compda(indx, c3.jwlv2) = wlvl;
            if (c3.jwlv1 > 1) {
                compda(indx, c3.jwlv1) = wlvl;
            }
            if (c3.jwlv3 > 1) {
                compda(indx, c3.jwlv3) = wlvl;
            }
            dep = dep + wlvl;
        }

        const float depw = dep + c3.wlev;
        compda(indx, c3.jdp2) = depw;
        if (c3.jdp1 > 1) {
            compda(indx, c3.jdp1) = depw;
        }
        if (c3.jdp3 > 1) {
            compda(indx, c3.jdp3) = depw;
        }

        if (c3.icur == 1 && c2.igtype(2) >= 1) {
            float uu = 0.F;
            float vv = 0.F;
            if (depw > 0.F) {
                uu = field(2, g.uxb, 0, xp, yp, jvert);
                vv = field(3, g.uyb, 0, xp, yp, jvert);
            }
            current(indx, depw, uu, vv, [&] {
                if (c1.errpts > 0) {
                    io.write(c1.errpts, "(I4, 1X, I2)") << indx << 1;
                }
            });
        }

        if (c2.varfr) {
            const float fri = field(4, g.fric, 1, xp, yp, jvert);
            compda(indx, c3.jfrc2) = fri;
            compda(indx, c3.jfrc3) = fri;
        }

        if (c2.varwi) {
            const float uu = field(5, g.wxi, 0, xp, yp, jvert);
            const float vv = field(6, g.wyi, 0, xp, yp, jvert);
            compda(indx, c3.jwx2) = (uu * c2.coswc) + (vv * c2.sinwc);
            compda(indx, c3.jwy2) = -(uu * c2.sinwc) + (vv * c2.coswc);
            if (c3.jwx3 > 1) {
                compda(indx, c3.jwx3) = compda(indx, c3.jwx2);
            }
            if (c3.jwy3 > 1) {
                compda(indx, c3.jwy3) = compda(indx, c3.jwy2);
            }
        }

        if (c2.varast) {
            const float astd = field(10, g.astdf, 1, xp, yp, jvert);
            compda(indx, c3.jastd2) = astd;
            compda(indx, c3.jastd3) = astd;
        }

        if (c2.varnpl) {
            const float xnpl = field(11, g.nplaf, 1, xp, yp, jvert);
            compda(indx, c3.jnpla2) = xnpl;
            compda(indx, c3.jnpla3) = xnpl;
        }

        if (c2.vartur) {
            float xtur = 0.F;
            if (c3.pturbv(2) < 0.F) {
                xtur = field(12, g.turbf, 0, xp, yp, jvert);
            } else {
                xtur = turbulence(indx);
            }
            compda(indx, c3.jturb2) = xtur;
            compda(indx, c3.jturb3) = xtur;
        }

        if (c2.varmud) {
            const float xmud = field(13, g.mudlf, 1, xp, yp, jvert);
            compda(indx, c3.jmudl1) = xmud;
            compda(indx, c3.jmudl2) = xmud;
            compda(indx, c3.jmudl3) = xmud;
        }

        if (c2.varaice) {
            const float xaice = field(14, g.aicef, 1, xp, yp, jvert);
            compda(indx, c3.jaice2) = xaice;
            compda(indx, c3.jaice3) = xaice;
        }

        if (c2.varhice) {
            const float xhice = field(15, g.hicef, 1, xp, yp, jvert);
            compda(indx, c3.jhice2) = xhice;
            compda(indx, c3.jhice3) = xhice;
        }

        if (c2.varhss) {
            const float xhss = field(16, g.hssf, 1, xp, yp, jvert);
            compda(indx, c3.jhss2) = xhss;
            compda(indx, c3.jhss3) = xhss;
        }

        if (c2.vartss) {
            const float xtss = field(17, g.tssf, 1, xp, yp, jvert);
            compda(indx, c3.jtss2) = xtss;
            compda(indx, c3.jtss3) = xtss;
        }

        if (c2.vardss) {
            const float xdss = field(18, g.dssf, 1, xp, yp, jvert);
            compda(indx, c3.jdss2) = xdss;
            compda(indx, c3.jdss3) = xdss;
        }
    }

    if (c3.lsetup > 0) {
        for (int indx = 1; indx <= mcgrd; ++indx) {
            compda(indx, c3.jsetup) = 0.F;
            compda(indx, c3.jdpsav) = compda(indx, c3.jdp2);
        }
    }

    for (int indx = 1; indx <= mcgrd; ++indx) {
        compda(indx, c3.jhsibc) = 0.F;
    }
    for (int indx = 1; indx <= mcgrd; ++indx) {
        compda(indx, c3.jzel) = 1.E-4F;
    }
    for (int indx = 1; indx <= mcgrd; ++indx) {
        compda(indx, c3.justar) = 1.E-15F;
    }
    for (int indx = 1; indx <= mcgrd; ++indx) {
        compda(indx, c3.jubot) = 0.F;
    }
    if (c3.jpbot > 1) {
        for (int indx = 1; indx <= mcgrd; ++indx) {
            compda(indx, c3.jpbot) = 0.F;
        }
    }
    if (c3.isurf == 6 || c3.isurf == 7) {
        for (int indx = 1; indx <= mcgrd; ++indx) {
            compda(indx, c3.jgamma) = c3.psurf(2);
        }
    }
}

}  // namespace barracuda::swan
