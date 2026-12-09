// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanCompUnstruc.ftn90: the body of its loop over the vertices of
// a sweep (VERTLOOP), and the ALLOCATEs of the work arrays that it uses.

#include "solver/swanvertex.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/mesh.hpp"
#include "numerics/adddis.hpp"
#include "numerics/spredt.hpp"
#include "numerics/sproxy.hpp"
#include "numerics/swandispparm.hpp"
#include "numerics/swangraddepthork.hpp"
#include "numerics/swangradvel.hpp"
#include "numerics/swanpropvels.hpp"
#include "numerics/swanpropvelx.hpp"
#include "numerics/swansweepsel.hpp"
#include "numerics/swantranspac.hpp"
#include "numerics/swtrcf.hpp"
#include "physics/qcsource.hpp"
#include "physics/sintgrl.hpp"
#include "physics/windp1.hpp"
#include "physics/windp3.hpp"
#include "solver/philim.hpp"
#include "solver/rescale.hpp"
#include "solver/solmat.hpp"
#include "solver/solmt1.hpp"
#include "solver/solpre.hpp"
#include "solver/source.hpp"
#include "solver/swacc.hpp"
#include "solver/swsip.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

namespace {

// A LOGICAL work array, false at the start; std::vector<bool> has no data().
std::unique_ptr<bool[]> logicals(fortran::Index n) {
    return std::make_unique<bool[]>(static_cast<std::size_t>(n));
}

// ALL(MASK=UPDATED(:)==0) over every slot of vertex ivert's UPDATED, as SWAN
// tests it: the slots past the vertex's NOC included, which nothing sets.
// SwanGridTopology ALLOCATEs VERT_GRID without setting them, so in the
// reference they hold what the allocator returns: zero, from fresh pages, on
// the corpus's meshes. model::Verttype zeroes them, as the CUDA backend's
// copy does.
template <typename G>
BARRACUDA_HD bool none_updated(const G& g, int ivert) {
    for (int k = 1; k <= SwanGridobjects::maxvertcell; ++k) {
        if (g.updated(ivert, k) != 0) {
            return false;
        }
    }
    return true;
}

// A = value, for a work array: each element by one lane on a device.
template <typename T, std::size_t Rank>
void fill(fortran::Array<T, Rank>& a, T value) {
    a.fill(value);
}
template <typename T, std::size_t Rank>
BARRACUDA_HD void fill(const fortran::ArrayView<T, Rank>& a, T value) {
    T* const data = a.data();
    fortran::do_concurrent(0, static_cast<int>(a.size()) - 1, [&](int k) { data[k] = value; });
}

// SwanCompUnstruc's work at a vertex, with the work arrays and scalars of w:
// a VertexWork on the host, a VertexWorkView on a device.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename W>
BARRACUDA_HD void vertex(model::Sweep& m, fortran::Io& io, const VertexSweepCall& call, int ivert,
                         Computation& c, W& w, int& inocnt) {
    const auto g = BARRACUDA_MESH(m);
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto& c2 = m.swcomm2;
    const auto& s3 = m.m_snl3;
    const int nverts = g.nverts();
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> ac2(c.ac2, {mdc, msc, nverts});
    const fortran::ArrayView<float, 2> compda(c.compda, {nverts, c3.mcmvar});
    const fortran::ArrayView<const float, 2> spcdir(c.spcdir, {mdc, 6});
    const fortran::ArrayView<const int, 1> xytst(c.xytst, {c4.nptst});
    const fortran::ArrayView<const int, 1> cross(c.cross, {g.nfaces()});
    const fortran::ArrayView<float, 4> swtsda(c.swtsda, {mdc, msc, c4.nptsta, c3.mtsvar});
    const fortran::ArrayView<float, 1> urmstop(c.urmstop, {nverts});
    const auto pl = [&](int j) { return swtsda.at(1, 1, 1, j); };

    // An inactive vertex needs no update.
    if (!g.active(ivert)) {
        return;
    }

    // whether the vertex is a test point
    c4.iptst = 0;
    c4.testfl = false;
    if (c4.nptst > 0) {
        const int nptst = c4.nptst;
        for (int j = 1; j <= nptst; ++j) {
            if (ivert != xytst(j)) {
                continue;
            }
            c4.iptst = j;
            c4.testfl = true;
        }
    }

    // the gradients of depth or wave number at the vertex, for the turning
    // rate
    swangraddepthork(m, io, compda.at(1, c3.jdp2), compda.at(1, c3.jmudl2), c.spcsig, w.dhdx,
                     w.dhdy, w.dkdx.data(), w.dkdy.data(), ivert);

    // the derivatives of the current, for the velocities in spectral space
    if (c3.icur != 0) {
        swangradvel(m, io, compda.at(1, c3.jdp2), compda.at(1, c3.jvx2), compda.at(1, c3.jvy2),
                    w.duxdx, w.duxdy, w.duydx, w.duydy, ivert);
    }

    const int noc = g.noc(ivert);
    for (int jc = 1; jc <= noc; ++jc) {
        // On a device no lane sets a cell's stencil, KCGRD, COSLAT and the
        // like while another still reads the previous cell's.
        fortran::sync_lanes();

        w.icell = g.cellid(ivert, jc);

        w.v(1) = g.cellv(w.icell, 1);
        w.v(2) = g.cellv(w.icell, 2);
        w.v(3) = g.cellv(w.icell, 3);

        // the two upwave vertices
        for (int k = 1; k <= 3; ++k) {
            if (w.v(k) == ivert) {
                w.vu(1) = w.v(fortran::mod(k, 3) + 1);
                w.vu(2) = w.v(fortran::mod(k + 1, 3) + 1);
                break;
            }
        }

        // the vertices of the computational stencil, also as KCGRD, which the
        // structured grid's routines read (KCGRD = VS, all MICMAX elements)
        g.vs(1) = ivert;
        g.vs(2) = w.vu(1);
        g.vs(3) = w.vu(2);
        c3.kcgrd = g.stencil();

        // the Ursell number and the quadruplets once in each vertex during an
        // iteration: only before any of its cells is updated
        w.swpnr = 0;
        if (none_updated(g, ivert)) {
            w.swpnr = 1;
        }

        // the wave numbers and group velocities at the stencil
        swandispparm(m, io, w.kwave.data(), w.cgo.data(), w.dmw.data(), compda.at(1, c3.jdp2),
                     compda.at(1, c3.jmudl2), c.spcsig);

        // the velocities in geographical space at the stencil, for all
        // directions
        swanpropvelx(m, io, w.cax.data(), w.cay.data(), compda.at(1, c3.jvx2),
                     compda.at(1, c3.jvy2), w.cgo.data(), spcdir.at(1, 2), spcdir.at(1, 3));

        // the cell's contravariant base vectors at the vertex, and the
        // directions of its faces there
        for (int k = 1; k <= 3; ++k) {
            if (w.v(k) == ivert) {
                const model::Geomtype& geom = g.geom(w.icell, k);
                w.rdx(1) = geom.rdx1;
                w.rdx(2) = geom.rdx2;
                w.rdy(1) = geom.rdy1;
                w.rdy(2) = geom.rdy2;
                w.th1 = geom.th1;
                w.th2 = geom.th2;
                break;
            }
        }

        // on spherical coordinates, the cosine of the latitude, and the base
        // vectors in metres
        if (c4.kspher > 0) {
            const int icmax = c3.icmax;
            for (int k = 1; k <= icmax; ++k) {
                c3.coslat(k) = math::cos(c3.degrad * (g.y(g.vs(k)) + c2.yoffs));
            }
            for (int j = 1; j <= 2; ++j) {
                w.rdx(j) = w.rdx(j) / (c3.coslat(1) * c4.lendeg);
                w.rdy(j) = w.rdy(j) / c4.lendeg;
            }
        }

        // the face directions into the range of the sweeps
        if (w.th1 < g.asort() && w.th2 < g.asort()) {
            w.th1 = w.th1 + c3.pi2;
            w.th2 = w.th2 + c3.pi2;
        }
        if (w.th1 > g.asort() + c3.pi2 && w.th2 > g.asort() + c3.pi2) {
            w.th1 = w.th1 - c3.pi2;
            w.th2 = w.th2 - c3.pi2;
        }

        // the bounds of the sweep
        w.thmin = call.sdir - (c3.pi / static_cast<float>(call.n));
        w.thmax = call.sdir + (c3.pi / static_cast<float>(call.n));
        if (w.th1 < g.asort() && call.swpdir == call.n) {
            w.thmin = w.thmin - c3.pi2;
            w.thmax = w.thmax - c3.pi2;
        }
        if (w.th2 > g.asort() + c3.pi2 && call.swpdir == 1) {
            w.thmin = w.thmin + c3.pi2;
            w.thmax = w.thmax + c3.pi2;
        }

        // a cell outside the sweep: the next cell (CYCLE CELLOOP, which skips
        // its tag)
        if ((w.thmin < w.th1 && w.thmax < w.th1) || (w.thmin > w.th2 && w.thmax > w.th2)) {
            continue;
        }

        // the directions of the sweep at the vertex
        swansweepsel(m, io, w.idcmin.data(), w.idcmax.data(), w.anybin.get(), w.iscmin.data(),
                     w.iscmax.data(), w.iddlow, w.iddtop, w.idtot, w.isslow, w.isstop, w.istot,
                     w.cax.data(), w.cay.data(), w.rdx.data(), w.rdy.data(), c.spcsig);

        if (w.idtot > 0) {
            // the velocities in spectral space
            swanpropvels(m, io, w.cad.data(), w.cas.data(), compda.at(1, c3.jvx2),
                         compda.at(1, c3.jvy2), compda.at(1, c3.jdp1), compda.at(1, c3.jdp2),
                         w.cax.data(), w.cay.data(), w.kwave.data(), w.cgo.data(), c.spcsig,
                         w.iddlow, w.iddtop, spcdir.at(1, 2), spcdir.at(1, 3), spcdir.at(1, 4),
                         spcdir.at(1, 5), spcdir.at(1, 6), w.rdx.data(), w.rdy.data(), w.dhdx,
                         w.dhdy, w.dkdx.data(), w.dkdy.data(), w.duxdx, w.duxdy, w.duydx, w.duydy);

            // In the first iteration of a stationary cold start, where the
            // action density is zero, a first estimate, which SPREDT makes
            // after the obstacles' coefficients for a zero wave height: SWAN's
            // GOTO 20 and, after the obstacles, GOTO 10.
            w.lpredt = false;
            bool at20 = false;
            if (call.iter == 1 && c2.icond != 4 && c3.nstatc == 0) {
                w.lpredt = true;
                compda(ivert, c3.jhs) = 0.F;
                at20 = true;
            }
            for (;;) {
                if (!at20) {
                    // 10
                    if (w.lpredt) {
                        // SWAN passes SWPNR as SPREDT's SWPDIR, and DUMMY for
                        // the grid coordinates, which it reads only on a
                        // curvilinear grid. Off one, SPREDT reads only the
                        // centre's velocities, which a device's take from
                        // SwanPropvelX's, as SWOMPU's take SPROXY's.
#ifdef BARRACUDA_DEVICE_FAST
                        const float* difparam = m.m_diffr.difparam.data();
                        const StencilVelocities cax_at(c3, w.cax.data(), w.cgo.data(),
                                                       spcdir.at(1, 2), difparam,
                                                       compda.at(1, c3.jvx2));
                        const StencilVelocities cay_at(c3, w.cay.data(), w.cgo.data(),
                                                       spcdir.at(1, 3), difparam,
                                                       compda.at(1, c3.jvy2));
#endif
                        spredt(m, io, w.swpnr, c.ac2, w.cax.data(), w.cay.data(), w.idcmin.data(),
                               w.idcmax.data(), w.isstop, w.anybin.get(), &w.dummy, &w.dummy,
                               w.rdx.data(), w.rdy.data(),
                               w.obredf.data() BARRACUDA_ON_DEVICE(, cax_at, cay_at));
                        w.lpredt = false;
                    }

                    // the integral parameters
                    sintgrl(m, io, c.spcdir, w.kwave.data(), c.ac2, compda.at(1, c3.jdp2), w.qbloc,
                            compda.at(1, c3.jursel), compda.at(1, c3.jbiph), w.rdx.data(),
                            w.rdy.data(), w.dummy, w.etot, w.abrbot, compda.at(1, c3.jubot), w.hs,
                            compda.at(1, c3.jqb), w.hm, w.kmespc, w.smebrk, w.kteta,
                            compda.at(1, c3.jpbot), compda.at(1, c3.jbotlv),
                            compda.at(1, c3.jgamma), w.swpnr, urmstop(c3.kcgrd(1)), w.iddlow,
                            w.iddtop);

                    compda(ivert, c3.jhs) = w.hs;
                }
                at20 = false;
                // 20: the transmission and reflection of an obstacle that
                // crosses the stencil
                fill(w.obredf, 1.F);
                fill(w.reflso, 0.F);

                if (c3.numobs > 0) {
                    // the obstacle of each link of the stencil; a link that
                    // no face of the cell names (in a triangle both are
                    // named) keeps the previous cell's
                    const int nof = g.nof(w.icell);
                    for (int j = 1; j <= nof; ++j) {
                        w.vb = g.facev1(w.icell, j);
                        w.ve = g.facev2(w.icell, j);
                        if (w.vb == ivert || w.ve == ivert) {
                            if (w.vb == w.vu(1) || w.ve == w.vu(1)) {
                                w.iface = g.faceid(w.icell, j);
                                w.link(1) = cross(w.iface);
                            } else if (w.vb == w.vu(2) || w.ve == w.vu(2)) {
                                w.iface = g.faceid(w.icell, j);
                                w.link(2) = cross(w.iface);
                            }
                        }
                    }

                    if (w.link(1) != 0 || w.link(2) != 0) {
                        // SWAN passes DUMMY, a REAL, for KGRPNT, XCGRID and
                        // YCGRID, which SWTRCF reads only on a structured
                        // grid; the port passes no KGRPNT.
                        BARRACUDA_HOST_VIA_MODULES(
                            m, swtrcf(full, io, compda.at(1, c3.jdp2), compda.at(1, c3.jwlv2),
                                      compda.at(1, c3.jhs), w.link.data(), w.obredf.data(), c.ac2,
                                      w.reflso.data(), nullptr, &w.dummy, &w.dummy, w.cax.data(),
                                      w.cay.data(), w.rdx.data(), w.rdy.data(), w.anybin.get(),
                                      c.spcsig, c.spcdir, w.cgo.data(), w.kwave.data(),
                                      compda.at(1, c3.jhss2), compda.at(1, c3.jtss2),
                                      compda.at(1, c3.jdss2)));
                    }
                }
                // IF ( LPREDT ) GOTO 10
                if (!w.lpredt) {
                    break;
                }
            }

            // the transport part of the action balance equation
            swantranspac(m, io, w.amat.data(), w.rhs.data(), w.leakcf.data(), c.ac2, c.ac1,
                         w.cgo.data(), w.cax.data(), w.cay.data(), w.cad.data(), w.cas.data(),
                         w.anybin.get(), w.rdx.data(), w.rdy.data(), c.spcsig, c.spcdir,
                         w.obredf.data(), w.idcmin.data(), w.idcmax.data(), w.iscmin.data(),
                         w.iscmax.data(), w.iddlow, w.iddtop, w.isslow, w.isstop, w.anyblk.get(),
                         w.trac0.data(), w.trac1.data());

            // the source part of the action balance equation
            if (!c3.offsrc) {
                // the wind friction velocity and the Pierson-Moskowitz
                // frequency
                w.ufric = 1.E-15F;
                w.fpm = 1.E-15F;

                // the wind speed and mean direction, the PM frequency, the
                // friction velocity and the directions with wind input. With
                // the ECMWF drag (IDRAG 6) WINDP1 reads GENC0, which only
                // SOURCE sets: at the first active vertex of a computation
                // SWAN reads elements it never set.
                if (c3.iwind > 0) {
                    windp1(m, io, w.wind10, w.thetaw, w.idwmin, w.idwmax, w.fpm, w.ufric,
                           compda.at(1, c3.jwx2), compda.at(1, c3.jwy2), w.anywnd.get(), c.spcdir,
                           compda.at(1, c3.jvx2), compda.at(1, c3.jvy2), c.spcsig, c.ac2,
                           w.genc0.data(), w.kwave.data());
                }
                if (c3.iwind > 0 && c3.iwind != 4) {
                    compda(ivert, c3.justar) = w.ufric;
                }

                // the triads' interpolation and scaling factors at the vertex:
                // the array assignments QTL1(:,J) = QTRI1(:,J) and
                // QTL2(:,J) = QTRI2(:,KCGRD(1),J), over QTL's rows
                const auto qtl1 = fortran::view(w.qtl1);
                const auto qtl2 = fortran::view(w.qtl2);
                const int kcgrd = c3.kcgrd(1);
                const auto qtl1_from = [&](int rows, int j) {
                    fortran::do_concurrent(1, rows, [&](int i) { qtl1(i, j) = s3.qtri1(i, j); });
                };
                const auto qtl2_from = [&](int rows, int j) {
                    fortran::do_concurrent(1, rows,
                                           [&](int i) { qtl2(i, j) = s3.qtri2(i, kcgrd, j); });
                };
                if (c3.itriad == 1 || c3.itriad == 11) {
                    qtl2_from(msc, 1);
                    qtl2_from(msc, 2);
                } else if (c3.itriad == 2 || c3.itriad == 3) {
                    qtl1_from(s3.msc4d, 1);
                    qtl1_from(s3.msc4d, 2);
                    qtl2_from(s3.msc4d, 1);
                    qtl2_from(s3.msc4d, 2);
                    qtl2_from(s3.msc4d, 3);
                    qtl2_from(s3.msc4d, 4);
                } else if (c3.itriad == 5) {
                    qtl1_from(s3.msc4d, 1);
                    qtl1_from(s3.msc4d, 2);
                    qtl2_from(s3.msc4d, 1);
                    qtl2_from(s3.msc4d, 2);
                }

                // the source terms. SWAN passes IXCGRD(1) and IYCGRD(1), which
                // SwanCompUnstruc sets to -9999, SWPNR as SWPDIR, and DUMMY as
                // SMESPC and ETOTW.
                if (c3.igen != 4) {
                    source(m, io, call.iter, c3.ixcgrd(1), c3.iycgrd(1), w.swpnr, w.kwave.data(),
                           c.spcsig, spcdir.at(1, 2), spcdir.at(1, 3), c.ac2, compda.at(1, c3.jdp2),
                           w.amat.at(1, 1, 1), w.rhs.data(), w.abrbot, w.kmespc, w.dummy,
                           compda.at(1, c3.jubot), w.ufric, compda.at(1, c3.jvx2),
                           compda.at(1, c3.jvy2), w.idcmin.data(), w.idcmax.data(), w.iddlow,
                           w.iddtop, w.idwmin, w.idwmax, w.isstop, pl(c3.jpwnds), pl(c3.jpwndd),
                           pl(c3.jpwcap), pl(c3.jpbtfr), pl(c3.jpswel), pl(c3.jpwbrk), pl(c3.jp4s),
                           pl(c3.jp4d), pl(c3.jpvegt), pl(c3.jpturb), pl(c3.jpmud), pl(c3.jpice),
                           pl(c3.jpbrag), pl(c3.jptri), w.hs, w.etot, w.qbloc, w.thetaw, w.hm,
                           w.fpm, w.wind10, w.dummy, w.groww.get(), w.alimw.data(), w.smebrk,
                           w.kteta, c.snlc1, c.dal1, c.dal2, c.dal3, w.ue.data(), w.sa1.data(),
                           w.sa2.data(), w.da1c.data(), w.da1p.data(), w.da1m.data(), w.da2c.data(),
                           w.da2p.data(), w.da2m.data(), w.sfnl.data(), w.dsnl.data(), c.memnl4,
                           c.wwint, c.wwawg, c.wwswg, w.cgo.data(), compda.at(1, c3.justar),
                           compda.at(1, c3.jzel), c.spcdir, w.anywnd.get(), w.dmw.data(),
                           w.fbd.data(), c.membrg, w.cas.data(), w.qtl1.data(), w.qtl2.data(),
                           c.memsina, c.memsinb, w.disc0.data(), w.disc1.data(), w.genc0.data(),
                           w.genc1.data(), w.redc0.data(), w.redc1.data(), c.xis,
                           compda.at(1, c3.jfrc2), c.it, compda.at(1, c3.jnpla2),
                           compda.at(1, c3.jturb2), compda.at(1, c3.jmudl2),
                           compda.at(1, c3.jaice2), compda.at(1, c3.jhice2),
                           compda.at(1, c3.jursel), w.anybin.get(), w.reflso.data(),
                           compda.at(1, c3.jtauw), compda.at(1, c3.jbiph), urmstop(c3.kcgrd(1)));
                }
                // the QC model's, which only the host runs
                if (c3.iqcm > 0 || c3.igen == 4) {
                    BARRACUDA_HOST_ONLY(
                        m, qcsource(full, io, w.rhs.data(), w.amat.at(1, 1, 1), call.iter, c.ac2,
                                    compda.at(1, c3.jdp2), compda.at(1, c3.jvx2),
                                    compda.at(1, c3.jvy2), w.swpnr, c3.ixcgrd(1), c3.iycgrd(1),
                                    w.rdx.data(), w.rdy.data(), w.kwave.data(), w.cgo.data(),
                                    c.sigft, c.cgft, c.uxft, c.uyft, c.memqcm, c.memqcb,
                                    pl(c3.jpqcs), pl(c3.jpwbrk), w.disc0.data(), w.disc1.data(),
                                    w.genc0.data(), w.genc1.data(), w.redc0.data(), w.redc1.data(),
                                    c.spcsig, c.spcdir, w.idcmin.data(), w.idcmax.data(), w.isstop,
                                    spcdir.at(1, 2), spcdir.at(1, 3), w.etot, w.hm, w.qbloc,
                                    w.smebrk, w.kteta, w.kmespc, c.cft, c.rft, c.sft, c.wft,
                                    c.wsave, c.cfd, c.wfd, c.wsavd));
                }
            }

            // the update of the action density: the system of equations
            if (c3.acupda) {
                // the preparations
                solpre(m, io, c.ac2, w.ac2old.data(), w.rhs.data(), w.amat.at(1, 1, 4),
                       w.amat.at(1, 1, 1), w.amat.at(1, 1, 5), w.amat.at(1, 1, 2),
                       w.amat.at(1, 1, 3), w.idcmin.data(), w.idcmax.data(), w.anybin.get(),
                       w.idtot, w.istot, w.iddlow, w.iddtop, w.isstop, c.spcsig);

                if (c3.irefr == 0 && c3.itfre == 0) {
                    // Without refraction and frequency shift there is no system
                    // to solve. Each frequency on one lane, with the lane's
                    // own RVAL1 and RVAL2.
                    const auto amat = fortran::view(w.amat);
                    const auto rhs = fortran::view(w.rhs);
                    const auto idcmin = fortran::view(w.idcmin);
                    const auto idcmax = fortran::view(w.idcmax);
                    fortran::do_concurrent(1, msc, [&](int is) {
                        const int iddfirst = idcmin(is);
                        const int iddlast = idcmax(is);
                        for (int iddum = iddfirst; iddum <= iddlast; ++iddum) {
                            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                            w.rval1 = amat(id, is, 1);
                            if (std::abs(w.rval1) > 1.E-20F) {
                                w.rval2 = w.rval1;
                            } else {
                                w.rval2 = fortran::sign(1.E-20F, w.rval1);
                            }
                            ac2(id, is, ivert) = rhs(id, is) / w.rval2;
                        }
                    });

                    // the system set to zero: AMAT(:,:,1) = 0. and RHS = 0.
                    fortran::do_concurrent(1, mdc, 1, msc,
                                           [&](int id, int is) { amat(id, is, 1) = 0.F; });
                    fill(w.rhs, 0.F);
                } else if ((!c2.dyndep && c3.icur == 0) || static_cast<int>(c3.pnums(8)) == 0) {
                    // propagation in theta space only: the tridiagonal system
                    // by Thomas' algorithm
                    solmat(m, io, w.idcmin.data(), w.idcmax.data(), c.ac2, w.rhs.data(),
                           w.amat.at(1, 1, 1), w.amat.at(1, 1, 5), w.amat.at(1, 1, 4));
                } else {
                    // propagation in sigma and theta space
                    if (static_cast<int>(c3.pnums(8)) == 1) {
                        // implicit in sigma: the pentadiagonal system by SIP
                        swsip(m, io, c.ac2, w.amat.at(1, 1, 1), w.rhs.data(), w.amat.at(1, 1, 4),
                              w.amat.at(1, 1, 5), w.amat.at(1, 1, 2), w.amat.at(1, 1, 3),
                              w.ac2old.data(), c3.pnums(12), fortran::nint(c3.pnums(14)),
                              fortran::nint(c3.pnums(13)), inocnt, w.iddlow, w.iddtop, w.isstop,
                              w.idcmin.data(), w.idcmax.data());
                    } else if (static_cast<int>(c3.pnums(8)) == 2) {
                        // explicit in sigma: the tridiagonal system by Thomas'
                        // algorithm. ANYBLK is set by STRSSB, which
                        // SwanTranspAc calls only with frequency shifts
                        // (ITFRE /= 0): with refraction but no frequency
                        // shift, SOLMT1 reads elements SWAN never set.
                        BARRACUDA_HOST_VIA_MODULES(
                            m,
                            solmt1(full, io, w.idcmin.data(), w.idcmax.data(), c.ac2, w.rhs.data(),
                                   w.amat.at(1, 1, 1), w.amat.at(1, 1, 5), w.amat.at(1, 1, 4),
                                   w.isstop, w.anyblk.get(), w.iddlow, w.iddtop));
                    }
                }

                // negative action densities rescaled
                if (c3.brescl) {
                    rescale(m, io, c.ac2, w.isstop, w.idcmin.data(), w.idcmax.data(), c.nrscal);
                }

                // the propagation, generation, dissipation, redistribution, leak
                // and radiation stress at the vertex. Without sources (OFF
                // SOURCES) nothing sets DISC0 to REDC1, which ADDDIS reads.
                // On a device, only the mesh diagnostic image records them.
                if (c3.ladds) {
                    BARRACUDA_HOST_OR_DIAGNOSTIC(
                        m,
                        adddis(
                            full, io, compda.at(1, c3.jdiss), compda.at(1, c3.jleak), c.ac2,
                            w.anybin.get(), w.disc0.data(), w.disc1.data(), w.genc0.data(),
                            w.genc1.data(), w.redc0.data(), w.redc1.data(), w.trac0.data(),
                            w.trac1.data(), w.amat.at(1, 1, 4), w.amat.at(1, 1, 5),
                            w.amat.at(1, 1, 2), w.amat.at(1, 1, 3), compda.at(1, c3.jdsxb),
                            compda.at(1, c3.jdsxs), compda.at(1, c3.jdsxw), compda.at(1, c3.jdsxv),
                            compda.at(1, c3.jdsxt), compda.at(1, c3.jdsxm), compda.at(1, c3.jdsxi),
                            compda.at(1, c3.jdsxl), compda.at(1, c3.jgsxw), compda.at(1, c3.jgenr),
                            compda.at(1, c3.jrsxq), compda.at(1, c3.jrsxt), compda.at(1, c3.jrsxb),
                            compda.at(1, c3.jrsxc), compda.at(1, c3.jreds), compda.at(1, c3.jtsxg),
                            compda.at(1, c3.jtsxt), compda.at(1, c3.jtsxs), compda.at(1, c3.jtran),
                            w.leakcf.data(), compda.at(1, c3.jrads), c.spcsig));
                }

                // the limiter of the change of the spectrum
                if (c3.pnums(20) < 100.F) {
                    philim(m, c.ac2, w.ac2old.data(), w.cgo.data(), w.kwave.data(), c.spcsig,
                           w.anybin.get(), c.islmin, c.nflim, w.qbloc);
                }

                // first and second generation: the energy limited to the value
                // SOURCE computed. Without sources (OFF SOURCES, then GEN1 or
                // GEN2) nothing sets ALIMW and GROWW, which WINDP3 reads.
                if (c3.iwind == 1 || c3.iwind == 2) {
                    windp3(m, io, w.isstop, w.alimw.data(), c.ac2, w.groww.get(), w.idcmin.data(),
                           w.idcmax.data());
                }

                // the infinity norms of the stopping criterion of PNUMS(21) 2
                if (c3.pnums(21) == 2.F) {
                    BARRACUDA_HOST_ONLY_CALL(swacc(m, io, c.ac2, w.ac2old.data(), c.acnrms,
                                                   w.isstop, w.idcmin.data(), w.idcmax.data()));
                }
            }
        }

        // the cell's tag: updated
        g.updated(ivert, jc) = w.icell;
    }
}

}  // namespace

// SwanCompUnstruc allocates these after FAC4WW; the order of ALLOCATEs is not
// observable. Fortran's ALLOCATE leaves the elements undefined; these start
// at zero.
VertexWork::VertexWork(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    const auto& qcm = m.swanqcm;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int icmax = c3.icmax;
    constexpr int mdisp = model::Swcomm3::mdisp;
    constexpr int mgenr = model::Swcomm3::mgenr;
    constexpr int mreds = model::Swcomm3::mreds;
    constexpr int mtrnp = model::Swcomm3::mtrnp;

    cad.allocate({mdc, msc});
    cas.allocate({mdc, msc});
    cax.allocate({mdc, msc, icmax});
    cay.allocate({mdc, msc, icmax});
    cgo.allocate({msc, icmax});
    kwave.allocate({msc, icmax});
    dmw.allocate({msc, icmax});

    idcmax.allocate({msc});
    idcmin.allocate({msc});
    iscmax.allocate({mdc});
    iscmin.allocate({mdc});
    anybin = logicals(fortran::Index{mdc} * msc);

    amat.allocate({mdc, msc, 5});
    rhs.allocate({mdc, msc});
    ac2old.allocate({mdc, msc});

    anywnd = logicals(mdc);
    obredf.allocate({mdc, msc, 2});
    reflso.allocate({mdc, msc});
    alimw.allocate({mdc, msc});
    groww = logicals(fortran::Index{mdc} * msc);
    anyblk = logicals(fortran::Index{mdc} * msc);

    disc0.allocate({mdc, msc, mdisp});
    disc1.allocate({mdc, msc, mdisp});
    genc0.allocate({mdc, msc, mgenr});
    genc1.allocate({mdc, msc, mgenr});
    redc0.allocate({mdc, msc, mreds});
    redc1.allocate({mdc, msc, mreds});
    trac0.allocate({mdc, msc, mtrnp});
    trac1.allocate({mdc, msc, mtrnp});
    leakcf.allocate({mdc, msc});

    dkdx.allocate({msc});
    dkdy.allocate({msc});

    if (c3.ibrag > 1) {
        fbd.allocate({mdc, mdc, msc});
    } else {
        fbd.allocate({0, 0, 0});
    }

    // The FFTs of the QC model. SwanCompUnstruc initialises them with CFFT2I,
    // which is not ported yet and stops the run first.
    if (c3.iqcm > 0) {
        rft.allocate({qcm.ncoz, qcm.ncoz});
        sft.allocate({qcm.ncoz, qcm.ncoz});
        cft.allocate({qcm.ncoz, qcm.ncoz});
        wft.allocate({qcm.lenwft});
        wsave.allocate({qcm.lensav});
        sigft.allocate({qcm.ncoz, qcm.ncoz, msc});
        cgft.allocate({qcm.ncoz, qcm.ncoz, msc});
        uxft.allocate({qcm.ncoz, qcm.ncoz});
        uyft.allocate({qcm.ncoz, qcm.ncoz});
        sigft.fill(0.F);
        cgft.fill(0.F);
        uxft.fill(std::complex<float>(0.F, 0.F));
        uyft.fill(std::complex<float>(0.F, 0.F));
    } else {
        rft.allocate({0, 0});
        sft.allocate({0, 0});
        cft.allocate({0, 0});
        wft.allocate({0});
        wsave.allocate({0});
        sigft.allocate({0, 0, 0});
        cgft.allocate({0, 0, 0});
        uxft.allocate({0, 0});
        uyft.allocate({0, 0});
    }
    if (c3.isurf > 0 && c3.igen == 4) {
        cfd.allocate({qcm.myd, qcm.mxd});
        wfd.allocate({qcm.lenwfd});
        wsavd.allocate({qcm.lensvd});
    } else {
        cfd.allocate({0, 0});
        wfd.allocate({0});
        wsavd.allocate({0});
    }

    // The quadruplets', over the ranges FAC4WW sets.
    const std::array<fortran::Bounds, 2> quad{fortran::Bounds(c3.msc4mi, c3.msc4ma),
                                              fortran::Bounds(c3.mdc4mi, c3.mdc4ma)};
    const std::array<fortran::Bounds, 2> none{fortran::Bounds(0), fortran::Bounds(0)};
    if (c3.iquad > 0) {
        ue.allocate(quad);
        sa1.allocate(quad);
        sa2.allocate(quad);
        sfnl.allocate(quad);
        if (c3.iquad == 1) {
            da1c.allocate(quad);
            da1p.allocate(quad);
            da1m.allocate(quad);
            da2c.allocate(quad);
            da2p.allocate(quad);
            da2m.allocate(quad);
            dsnl.allocate(quad);
        } else {
            da1c.allocate(none);
            da1p.allocate(none);
            da1m.allocate(none);
            da2c.allocate(none);
            da2p.allocate(none);
            da2m.allocate(none);
            dsnl.allocate(none);
        }
    } else {
        ue.allocate(none);
        sa1.allocate(none);
        sa2.allocate(none);
        sfnl.allocate(none);
        da1c.allocate(none);
        da1p.allocate(none);
        da1m.allocate(none);
        da2c.allocate(none);
        da2p.allocate(none);
        da2m.allocate(none);
        dsnl.allocate(none);
    }

    // The triads', for each ITRIAD that has them.
    const int msc4d = m.m_snl3.msc4d;
    if (c3.itriad > 0) {
        if (c3.itriad == 1 || c3.itriad == 11) {
            qtl1.allocate({0, 0});
            qtl2.allocate({msc, 2});
        } else if (c3.itriad == 2 || c3.itriad == 3) {
            qtl1.allocate({msc4d, 2});
            qtl2.allocate({msc4d, 4});
        } else if (c3.itriad == 5) {
            qtl1.allocate({msc4d, 2});
            qtl2.allocate({msc4d, 2});
        }
    } else {
        qtl1.allocate({0, 0});
        qtl2.allocate({0, 0});
    }
}

void swanvertex(model::Sweep& m, fortran::Io& io, const VertexSweepCall& call, int ivert,
                Computation& c, VertexWork& w, int& inocnt) {
    vertex(m, io, call, ivert, c, w, inocnt);
}

#ifdef __CUDACC__
__device__ void swanvertex(model::Sweep& m, fortran::Io& io, const VertexSweepCall& call, int ivert,
                           Computation& c, VertexWorkView& w, int& inocnt) {
    vertex(m, io, call, ivert, c, w, inocnt);
}
#endif

}  // namespace barracuda::swan
