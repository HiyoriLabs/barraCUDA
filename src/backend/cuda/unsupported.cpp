// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/unsupported.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/calc_lfactor.hpp"
#include "physics/xnl_tables.hpp"
#include "service/fftpack_support.hpp"
#include "solver/source.hpp"

namespace barracuda::backend::cuda {

namespace {

// Whether array is allocated with the extents given, each from 1.
template <std::size_t Rank>
bool shaped(const fortran::Array<float, Rank>& array, const std::array<int, Rank>& extents) {
    if (!array.allocated()) {
        return false;
    }
    for (std::size_t d = 0; d < Rank; ++d) {
        if (array.lbound(d) != 1 || array.ubound(d) != extents[d]) {
            return false;
        }
    }
    return true;
}

// Whether a cosine of latitude that SWGEOM may leave at a stencil point is
// negative or not finite: one that m holds already, or SWGEOM's of a grid
// point's latitude.
bool unsure_cosine(const model::Modules& m, const fortran::ArrayView<const int, 2>& kgrpnt,
                   const float* ycgrid_) {
    const auto& c3 = m.swcomm3;
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const auto unsure = [](float cosine) { return std::signbit(cosine) || !std::isfinite(cosine); };
    for (int ic = 1; ic <= model::Swcomm3::micmax; ++ic) {
        if (unsure(c3.coslat(ic))) {
            return true;
        }
    }
    for (int iy = 1; iy <= c3.myc; ++iy) {
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            if (kgrpnt(ix, iy) > 1 &&
                unsure(math::cos(c3.degrad * (ycgrid(ix, iy) + m.swcomm2.yoffs)))) {
                return true;
            }
        }
    }
    return false;
}

// Whether every vertex off the boundary has a centroid dual of positive
// area, as SwanGradDepthorK and SwanGradVel compute it from the centroids of
// the cells around it. Where one has not, they warn in PRINT.
bool positive_duals(const model::Modules& m) {
    using model::SwanGridobjects;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    for (int ivert = 1; ivert <= m.swangriddata.nverts; ++ivert) {
        const model::Verttype& v = vert(ivert);
        if (v.atti(SwanGridobjects::vmarker) == 1) {
            continue;
        }
        double area = 0.;
        for (int jc = 1; jc <= v.noc; ++jc) {
            const model::Celltype& c0 = cell(v.cell(jc).atti(SwanGridobjects::cellid));
            const model::Celltype& c1 = cell(v.cell(jc).atti(SwanGridobjects::nextcell));
            const auto x0 = static_cast<double>(c0.attr(SwanGridobjects::cellcx));
            const auto y0 = static_cast<double>(c0.attr(SwanGridobjects::cellcy));
            const auto x1 = static_cast<double>(c1.attr(SwanGridobjects::cellcx));
            const auto y1 = static_cast<double>(c1.attr(SwanGridobjects::cellcy));
            area = (area + (x0 * y1)) - (x1 * y0);
        }
        if (!(area > 0.)) {
            return false;
        }
    }
    return true;
}

// The options of an unstructured grid that no case verifies on the device
// yet, by name, or empty, in groups by what they cover. A deck of the
// unstructured corpus without ADDDIS output that runs one on the device
// (tests/corpus/unstructured.py, in the section of the same topic) lifts it,
// and the change deletes its check from its group.
std::string unverified_on_meshes(const model::Modules& m) {
    const auto& c3 = m.swcomm3;

    // The vertex's plumbing: what the device can't run at a vertex until the
    // mesh path gains the code for it, before every other reason. The
    // gradients' warning:
    if ((c3.irefr != 0 || c3.itfre != 0) && !positive_duals(m)) {
        return "a centroid dual of no positive area";
    }

    // QCSOURCE, which a vertex calls on the host only (swanvertex.cpp).
    if (c3.iqcm != 0 || c3.igen == 4) {
        return "the quasi-coherent model";
    }

    // The exact quadruplets, which the device runs at a regular grid's
    // points: no deck verifies them at a mesh's vertices yet.
    if (c3.iquad >= 51 && c3.iquad <= 53) {
        return "the exact quadruplets (QUAD 51 to 53)";
    }

    // What no case can verify on a mesh. SWAN sets PNUMS(21) to 0 or 1 only,
    // so SwanCompUnstruc never calls SWACC. SETUP and SURFBEAT are errors on
    // an unstructured grid that clear LSETUP and LSRFB, unless they come
    // before CGRID; then SwanCompUnstruc ignores the set-up, and SWAN's surf
    // beat reads a regular grid's KGRPNT.
    if (c3.pnums(21) == 2.F) {
        return "the stopping criterion of SWACC (PNUMS(21) 2)";
    }
    if (c3.lsetup > 0) {
        return "wave-induced set-up";
    }
    if (c3.lsrfb) {
        return "surf beat's bound waves";
    }
    return {};
}

// a times b and a plus b, or false if that overflows.
template <typename T>
bool product(T a, T b, T& result) {
    return !__builtin_mul_overflow(a, b, &result);
}
template <typename T>
bool sum(T a, T b, T& result) {
    return !__builtin_add_overflow(a, b, &result);
}

// Why SVALQI's reads of field, given on input grid igrid, may leave field's
// allocation, from the points of the computational grid, or null: SVALQI
// interpolates a regular grid from the cell around a point, and reads a
// curvilinear grid without stagger at the point's own index, while the
// other grids reach code only the host runs.
const char* input_field(const model::Modules& m, int igrid, const fortran::Array<float, 1>& field) {
    const auto& c2 = m.swcomm2;
    const auto& par = m.m_parall;
    const int mxg = c2.mxg(igrid);
    const int myg = c2.myg(igrid);
    std::uint64_t extent = 0;
    if (mxg < 1 || myg < 1 ||
        !product(static_cast<std::uint64_t>(mxg), static_cast<std::uint64_t>(myg), extent) ||
        !field.allocated() || static_cast<std::uint64_t>(field.size()) < extent) {
        return "the quasi-coherent model with an input field smaller than its grid";
    }
    if (c2.igtype(igrid) == 3) {
        return "the quasi-coherent model with an unstructured input grid";
    }
    if (c2.igtype(igrid) == 2) {
        // svalqi.cpp: a stagger below 0.01 is none.
        if (!(std::abs(c2.stagx(igrid)) < 0.01F && std::abs(c2.stagy(igrid)) < 0.01F)) {
            return "the quasi-coherent model with a staggered curvilinear input grid";
        }
        std::uint64_t last = 0;
        if (par.mxcgl < 1 || par.mycgl < 1 ||
            !product(static_cast<std::uint64_t>(par.mycgl - 1), static_cast<std::uint64_t>(mxg),
                     last) ||
            last + static_cast<std::uint64_t>(par.mxcgl) > extent) {
            return "the quasi-coherent model with a curvilinear input grid smaller than the "
                   "computational grid";
        }
        return nullptr;
    }
    // A regular grid: SVALQI reads two points in x, and divides by the
    // spacings.
    if (mxg < 2 || c2.dxg(igrid) == 0.F || !std::isfinite(c2.dxg(igrid)) ||
        (myg > 1 && (c2.dyg(igrid) == 0.F || !std::isfinite(c2.dyg(igrid))))) {
        return "the quasi-coherent model with a regular input grid of one point in x or "
               "a spacing that is zero or not finite";
    }
    return nullptr;
}

// Why the device can't run the quasi-coherent model's scattering (IQCM > 0)
// as SWQCINIT set it up, or null.
const char* quasi_coherent(const model::Modules& m) {
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& g = m.m_genarr;
    const auto& q = m.swanqcm;
    // The input fields SVALQI interpolates over the coherent region:
    // SWQCDFT's bottom and water level, and SWQCUFT's current.
    if (c3.iqcm == 1) {
        if (const char* why = input_field(m, 1, g.depth)) {
            return why;
        }
        if (c2.varwlv) {
            if (const char* why = input_field(m, 7, g.wlevl)) {
                return why;
            }
        }
    }
    if (c3.icur == 1) {
        if (const char* why = input_field(m, 2, g.uxb)) {
            return why;
        }
        if (const char* why = input_field(m, 3, g.uyb)) {
            return why;
        }
    }
    // SWQCSCAT reads two frequencies around a wave number, and the Wigner
    // distribution two directions around one (direction 0 at JKB 0 with
    // one direction); both convert the wave numbers of the spectrum to
    // indices of its frequencies and directions, and of the wave number
    // grid, by their resolutions, as they compute them. CGRID admits
    // resolutions that make NaNs of those: a SECTOR with DIR1 = DIR2 gives
    // DDIR 0 (swanpre1.ftn:1792-1793), FLOW = FHIGH gives FRINTF 0 and FLOW 0
    // an infinite one (1770-1771, 4828), and a direction or frequency beyond
    // REAL's range, which INREAL makes infinite, infinite ones.
    if (c3.msc < 2) {
        return "the quasi-coherent model with fewer than two frequencies";
    }
    if (c3.mdc < 2) {
        return "the quasi-coherent model with fewer than two directions";
    }
    if (c3.ddir == 0.F || !std::isfinite(c3.ddir) || c3.frintf == 0.F ||
        !std::isfinite(c3.frintf)) {
        return "the quasi-coherent model with a directional or frequency resolution that is zero "
               "or not finite";
    }
    if (q.mkxc < 2 || q.mkyc < 2 || !q.kx.allocated() || !q.ky.allocated() ||
        q.kx.size() < q.mkxc || q.ky.size() < q.mkyc) {
        return "a wave number grid of the quasi-coherent model with fewer than two points";
    }
    const float dkx = (q.kx(q.mkxc) - q.kx(1)) / static_cast<float>(q.mkxc - 1);
    const float dky = (q.ky(q.mkyc) - q.ky(1)) / static_cast<float>(q.mkyc - 1);
    if (dkx == 0.F || !std::isfinite(dkx) || dky == 0.F || !std::isfinite(dky)) {
        return "a wave number grid of the quasi-coherent model whose spacing is zero or not "
               "finite";
    }
    return nullptr;
}

// Why the device can't run GEN4 as m sets it, or null: QC surf breaking,
// whose SWQCSURF and, between the iterations, SWCOLLECT run on the host only,
// and GEN4 without QC scattering, which SWMAIN doesn't set up.
const char* gen4(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    if (c3.igen == 4 && c3.isurf > 0) {
        return "the quasi-coherent model's surf breaking (GEN4 with BREAKING)";
    }
    if (c3.igen == 4 && c3.iqcm == 0) {
        return "GEN4 without QC scattering (SCAT)";
    }
    return nullptr;
}

// INT(LOG(REAL(N))/LOG(2.)), as SWQCINIT sizes the transforms' work arrays,
// converted as cvttss2si converts: INT_MIN where the value is beyond int or
// not a number.
std::int64_t single_log2(int n) {
    const float x = math::log(static_cast<float>(n)) / math::log(2.F);
    return x >= -2147483648.F && x < 2147483648.F ? static_cast<std::int64_t>(x)
                                                  : std::int64_t{-2147483648};
}

// 2 N + INT(LOG(REAL(N))/LOG(2.)), the part of a plan's length for one
// dimension of N points, in 64 bits, with SWQCINIT's single-precision
// logarithm or FFTPACK's double-precision one; false if that overflows.
bool dimension(std::int64_t n, std::int64_t log2, std::int64_t& result) {
    return product<std::int64_t>(2, n, result) && sum(result, log2, result);
}

// Whether SVALQI's position of (x, y) on input grid igrid, in meshes, which it
// converts to indices on a regular grid, is a number. On a curvilinear grid
// it reads at the point's own index.
bool position_is_a_number(const model::Swcomm2& c2, int igrid, float x, float y) {
    if (c2.igtype(igrid) != 1) {
        return true;
    }
    const float ixb =
        (((x - c2.xpg(igrid)) * c2.cospg(igrid)) + ((y - c2.ypg(igrid)) * c2.sinpg(igrid))) /
        c2.dxg(igrid);
    if (std::isnan(ixb)) {
        return false;
    }
    if (c2.myg(igrid) > 1) {
        const float iyb =
            (-((x - c2.xpg(igrid)) * c2.sinpg(igrid)) + ((y - c2.ypg(igrid)) * c2.cospg(igrid))) /
            c2.dyg(igrid);
        if (std::isnan(iyb)) {
            return false;
        }
    }
    return true;
}

// TRACE and TEST off in the module state while it lives, for host code that
// calls SWAN's routines in a step that SWAN doesn't take, and so must write
// nothing: such a routine writes only its trace and test lines.
class Quiet {
public:
    explicit Quiet(model::Ocpcomm4& o4) : o4_(o4), itrace_(o4.itrace), itest_(o4.itest) {
        o4_.itrace = 0;
        o4_.itest = 0;
    }
    Quiet(const Quiet&) = delete;
    Quiet& operator=(const Quiet&) = delete;
    Quiet(Quiet&&) = delete;
    Quiet& operator=(Quiet&&) = delete;
    ~Quiet() {
        o4_.itrace = itrace_;
        o4_.itest = itest_;
    }

private:
    model::Ocpcomm4& o4_;
    int itrace_;
    int itest_;
};

}  // namespace

int lfactor_frequencies(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    return swan::lfactor_frequencies(c3.msc, m.m_genarr.spcsig(c3.msc), c3.frintf);
}

std::string unsupported(const model::Modules& m) {
    std::vector<DiaCoefficients> dia;
    return unsupported(m, dia);
}

std::string unsupported(const model::Modules& m, std::vector<DiaCoefficients>& dia) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& c2 = m.swcomm2;
    const auto& o4 = m.ocpcomm4;
    // SwanCompUnstruc's vertices run on the device, in their refined levels
    // (vertex_sweep.hpp), with the options that cases verify there.
    if (c2.optg == 5) {
        const std::string option = unverified_on_meshes(m);
        if (!option.empty()) {
            return option + " on an unstructured grid";
        }
    }
    // A device loads FAC4WW's results for each lambda of the multiple DIA in
    // place of FAC4WW (swan::load_dia_set), so it can't write FAC4WW's lines
    // of TRACE, nor those of TEST, from level 40, wherever TRACE and TEST go:
    // the serial mode's replay can't place them either.
    if (c3.iquad == 4 && (o4.itrace != 0 || o4.itest >= 40)) {
        return "multiple DIA (QUAD 4) with TRACE or TEST level 40 and above, at which FAC4WW "
               "writes";
    }
    // S&L in a stationary computation, an error that only MAXERR 3 would let
    // a run past (ERRCHK), though no command reaches it: ERRCHK sets PROPSC to
    // PROPSS for a stationary COMPUTE, and PROPSS is only ever 1 or 2. The
    // CUDA backend makes S&L's old time level only in a nonstationary
    // computation.
    if (c4.propsc == 3 && c3.nstatc == 0) {
        return "the S&L scheme in a stationary computation";
    }
    // S&L on a grid that repeats in x with fewer than 3 meshes, an error too:
    // SWOMPU wraps the third neighbour across the seam once, and reads KGRPNT
    // outside the grid.
    if (c4.propsc == 3 && c4.kreptx > 0 && c3.mxc < 3) {
        return "the S&L scheme on a repeating grid of fewer than 3 meshes";
    }
    // The same for SORDUP with fewer than 2, whose second neighbour SWOMPU
    // wraps once.
    if (c4.propsc == 2 && c4.kreptx > 0 && c3.mxc < 2) {
        return "the SORDUP scheme on a repeating grid of fewer than 2 meshes";
    }
    // CALC_LFACTOR extends the frequencies to the first above 10 Hz, into
    // RDFSIN(100); where none of the next 100 is, or that takes more than 100,
    // SWAN writes past its arrays.
    if (c3.iwind == 8) {
        const int nf = lfactor_frequencies(m);
        if (nf == -99) {
            return "ST6 or BABANIN wind input on a frequency grid that 100 more frequencies do not "
                   "extend to 10 Hz";
        }
        if (nf > 100) {
            return "ST6 or BABANIN wind input on a frequency grid that, extended to 10 Hz, has "
                   "more than 100 frequencies";
        }
    }
    // MDIA's lambdas where SWAN is undefined (mdia.hpp).
    if (c3.iquad == 4) {
        MdiaCoefficients mdia = mdia_coefficients(m);
        if (!mdia.refusal.empty()) {
            return mdia.refusal;
        }
        dia = std::move(mdia.sets);
    }
    // The exact quadruplets, whose XNL_INIT runs on the host. On one direction
    // (CGRID's MDC 1, or 0 for a SECTOR) it reads DIRD(2). On two frequencies
    // (CGRID's MSC 1) Z_STEPS reads DX(2) before it sets it
    // (serv_xnl4v5.f90), and on one Q_ADDTAIL finds no frequency below its
    // tail. A spectral tail PWTAIL(1) below 1, which SET and GEN3 JANSSEN let
    // past with MAXERR 3, makes Q_CHKCONFIG fail, which SWAN ignores. Set-up
    // changes the depths between the iterations, away from those at which the
    // backend admits the quadruplets and makes their tables.
    if (c3.iquad >= 51 && c3.iquad <= 53) {
        if (c3.mdc < 2) {
            return "the exact quadruplets on fewer than 2 directions";
        }
        if (c3.msc < 3) {
            return "the exact quadruplets on fewer than 3 frequencies";
        }
        if (c3.pwtail(1) < 1.F) {
            return "the exact quadruplets with a spectral tail PWTAIL(1) below 1";
        }
        if (c3.lsetup > 0) {
            return "the exact quadruplets with wave-induced set-up";
        }
    }
    // Frequency-dependent breaking integrates moments of the spectrum of
    // powers 0 and POWER up to FMAX. SWANINTGRATSPC writes an error for a
    // moment whose tail beyond the highest frequency does not converge, where
    // its power is at least PWTAIL(1) - 1.
    if (c3.isurf >= 1 && c3.ifrsrf == 1 && c3.msc > 3 &&
        c3.pi2 * c3.psurf(18) > m.m_genarr.spcsig(c3.msc)) {
        for (const float power : {0.F, c3.psurf(16)}) {
            if (c3.pwtail(1) <= power + 1.F) {
                return "frequency-dependent breaking with FMAX above the highest frequency and a "
                       "moment's power (0 or POWER) at least PWTAIL(1) - 1, for which SWAN writes "
                       "an error";
            }
        }
    }
    // SVEG reads the first layer of vegetation for IVEG 1 and 2, which a
    // VEGETATION command without layers leaves out, an error that only MAXERR
    // 2 or more lets a run past.
    if ((c3.iveg == 1 || c3.iveg == 2) && c3.ilmax < 1) {
        return "vegetation of IVEG 1 or 2 without layers";
    }
    // DIFPAR writes DIFPARAM, DIFPARDX and DIFPARDY at every grid point,
    // which SWPREP allocates only for IDIFFR 1, and a later COMPUTE that
    // enables diffraction leaves as they were.
    const auto& diffr = m.m_diffr;
    if (c3.idiffr > 0 &&
        (c3.idiffr != 1 || !shaped(diffr.difparam, {c3.mcgrd}) ||
         !shaped(diffr.difpardx, {c3.mcgrd}) || !shaped(diffr.difpardy, {c3.mcgrd}))) {
        return "diffraction other than IDIFFR 1 with its parameters at every point";
    }
    // The quasi-coherent model reads DEP2, which set-up changes between
    // the iterations.
    if (c3.lsetup > 0 && (c3.iqcm != 0 || c3.igen == 4)) {
        return "the quasi-coherent model with wave-induced set-up";
    }
    // SWBRAGG1 reads FBDXY at every pair of directions and frequency of the
    // point, and SWFB interpolates FB between neighbouring wave numbers. A
    // later COMPUTE on another grid leaves them as they were.
    const auto& bragg = m.swanbraggscat;
    if (c3.ibrag == 1 && !shaped(bragg.fbdxy, {c3.mdc, c3.mdc, c3.msc, c3.mcgrd})) {
        return "Bragg scattering without the bottom spectra of every point";
    }
    if ((c3.ibrag == 2 || c3.ibrag == 3) &&
        (bragg.mkbx < 2 || bragg.mkby < 2 ||
         !shaped(bragg.fb, {bragg.mkbx, bragg.mkby, c3.mcgrd}))) {
        return "Bragg scattering without a bottom spectrum of at least 2 by 2 wave numbers at "
               "every point";
    }
    if (const char* why = gen4(m)) {
        return why;
    }
    if (c3.iqcm != 0) {
        if (const char* why = quasi_coherent(m)) {
            return why;
        }
    }
    return {};
}

std::string unsupported(const model::Modules& m, const swan::Computation& computation) {
    std::vector<DiaCoefficients> dia;
    return unsupported(m, computation, dia);
}

std::string unsupported(const model::Modules& m, const swan::Computation& computation,
                        std::vector<DiaCoefficients>& dia) {
    std::string why = unsupported(m, dia);
    if (!why.empty()) {
        return why;
    }
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const fortran::ArrayView<const int, 2> kgrpnt(computation.kgrpnt, {c3.mxc, c3.myc});
    // An unstructured grid's points are its vertices, by number: it allocates
    // KGRPNT empty (SwanInitCompGrid).
    const bool mesh = m.swcomm2.optg == 5;
    // KSCIP1 makes NaN wave numbers at a wet point of depth 0 or less, and
    // a device's NaNs don't have the host's bits, which binary output such as
    // a HOTFILE writes. The water level changes the depths between SWCOMPs.
    if (c3.depmin < 0.F) {
        const fortran::ArrayView<const float, 1> dep2(
            computation.compda + (static_cast<std::ptrdiff_t>(c3.jdp2 - 1) * c3.mcgrd), {c3.mcgrd});
        const auto wet_and_shallow = [&](int k) { return dep2(k) > c3.depmin && dep2(k) <= 0.F; };
        if (mesh) {
            for (int k = 1; k <= c3.mcgrd; ++k) {
                if (wet_and_shallow(k)) {
                    return "wet grid points of non-positive depth";
                }
            }
        } else {
            for (int iy = 1; iy <= c3.myc; ++iy) {
                for (int ix = 1; ix <= c3.mxc; ++ix) {
                    const int k = kgrpnt(ix, iy);
                    if (k > 1 && wet_and_shallow(k)) {
                        return "wet grid points of non-positive depth";
                    }
                }
            }
        }
    }
    // Below -1, the depth of the dummy grid point, SORDUP's and S&L's stencils
    // keep exception points, all at the dummy point's index, 1. The CUDA
    // backend clears its action density before each sweep that visits an
    // exception point, the state SWAN's first exception point leaves, as
    // every read of it follows a clear on a grid that doesn't repeat.
    if (!mesh && c4.propsc > 1 && c3.depmin < -1.F) {
        // Across a repeating grid's seam, SWAN reads the action density that
        // the sweep starts with, until its first exception point clears it.
        // That is +0 unless SwanIEM's bound waves wrote it.
        if (c4.kreptx > 0) {
            const fortran::ArrayView<const float, 3> ac2(computation.ac2,
                                                         {c3.mdc, c3.msc, c3.mcgrd});
            for (int is = 1; is <= c3.msc; ++is) {
                for (int id = 1; id <= c3.mdc; ++id) {
                    if (std::bit_cast<std::uint32_t>(ac2(id, is, 1)) != 0U) {
                        return "SORDUP or S&L with DEPMIN below -1 on a repeating grid, with "
                               "action density at the dummy grid point";
                    }
                }
            }
        }
        // SWGEOM leaves the cosine of latitude at an exception point as an
        // earlier point set it, which differs on a device. Its terms there
        // are products with zero velocities, so only its sign can show, or a
        // value that isn't finite.
        if (c4.kspher > 0 && unsure_cosine(m, kgrpnt, computation.ycgrid)) {
            return "SORDUP or S&L with DEPMIN below -1 in spherical coordinates, with a "
                   "negative or non-finite cosine of latitude";
        }
    }
    // SSURF takes BKD's mean frequency from M_WCAP's SIGM_WAM, which SINTGRL
    // sets only where EDRKTOT is positive. A point with energy but no positive
    // EDRKTOT, which takes negative action densities, reads an earlier point's
    // value: in SWAN the previous point's, on a device that of the previous
    // point its warp ran. With rescaling, the only negative action densities
    // are those a computation starts from, a hotstart's or a boundary
    // spectrum's; without it, the solver makes them too. The serial mode would
    // carry SIGM_WAM as SWAN does, but stays refused because no serial case
    // runs BKD.
    if (c3.isurf == 6) {
        if (!c3.brescl) {
            return "BKD breaking without rescaling negative action densities";
        }
        const std::size_t spectra = static_cast<std::size_t>(c3.mdc) *
                                    static_cast<std::size_t>(c3.msc) *
                                    static_cast<std::size_t>(c3.mcgrd);
        if (std::any_of(computation.ac2, computation.ac2 + spectra,
                        [](float action) { return action < 0.F; })) {
            return "BKD breaking with negative action densities, from a hotstart or a boundary "
                   "spectrum";
        }
    }
    return {};
}

namespace {

// Whether the obstacle that a link of CROSS names, nmpo, or any obstacle if
// nmpo is absent, is a dam of d'Angremond and Van der Meer (TRTYPE 2), whose
// transmission SWTRCF writes to PRINT.
bool dangremond(const model::Modules& m, int nmpo) {
    const auto& list = m.m_obsta.fobstac;
    return nmpo != 0 &&
           list[static_cast<std::size_t>(model::obstacle_at(nmpo, static_cast<int>(list.size())))]
                   .trtype == 2;
}
bool dangremond(const model::Modules& m) {
    const auto& list = m.m_obsta.fobstac;
    return std::any_of(list.begin(), list.end(),
                       [](const model::Obstdat& o) { return o.trtype == 2; });
}

// What the sweep writes at every point, by name, or empty if it writes
// nothing there.
std::string output_everywhere(const model::Modules& m) {
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& o4 = m.ocpcomm4;
    if (o4.itest >= 10) {
        return "TEST level " + std::to_string(o4.itest) + " (the GPU runs levels below 10)";
    }
    if (o4.itrace != 0) {
        return "TRACE";
    }
    if (m.swcomm1.errpts > 0) {
        return "the ERRPTS file of TEST";
    }
    // SWSIP, where it solves for a frequency shift by a current or a changing
    // depth, writes to PRINT at its output level OUTP above 0, at any level
    // of TEST.
    if ((c3.irefr != 0 || c3.itfre != 0) && (c2.dyndep || c3.icur == 1) &&
        static_cast<int>(c3.pnums(8)) == 1 && fortran::nint(c3.pnums(13)) > 0) {
        return "the output of SIGIMPL's solver (OUTP above 0)";
    }
    return {};
}

}  // namespace

std::string sweep_output(const model::Modules& m) {
    std::string everywhere = output_everywhere(m);
    if (!everywhere.empty()) {
        return everywhere;
    }
    if (m.swcomm4.nptst > 0 && (m.swcomm2.optg != 5 || split_writes(m))) {
        return "test points";
    }
    if (dangremond(m)) {
        return "the transmission of d'Angremond and Van der Meer";
    }
    return {};
}

bool split_admits(const model::Modules& m) {
    return m.swcomm2.optg != 5 && (m.swcomm4.nptst > 0 || dangremond(m)) &&
           output_everywhere(m).empty();
}

bool split_writes(const model::Modules& m) {
    return m.ocpcomm4.itest >= 5 || m.swcomm3.numobs != 0;
}

std::vector<std::array<int, 2>> split_writers(const model::Modules& m, const swan::Computation& c,
                                              const swan::SweepCall& call) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    std::vector<std::array<int, 2>> writers;
    if (split_writes(m)) {
        for (int k = 0; k < c4.nptst; ++k) {
            const auto at = 2 * static_cast<std::size_t>(k);
            writers.push_back({c.xytst[at], c.xytst[at + 1]});
        }
    }
    if (c3.numobs == 0 || !dangremond(m)) {
        return writers;
    }
    const fortran::ArrayView<const int, 2> kgrpnt(c.kgrpnt, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 2> cross(c.cross, {2, c3.mcgrd});
    for (const swan::SweepPoint& p : call.points) {
        // SWOMPU's stencil: the point, and its upwind neighbours in x, across
        // the seam of a grid that repeats in x, and in y.
        int ix2 = p.ix + call.ksx;
        if (c4.kreptx > 0) {
            ix2 = ix2 < 1 ? ix2 + c3.mxc : (ix2 > c3.mxc ? ix2 - c3.mxc : ix2);
        }
        const int iy3 = p.iy + call.ksy;
        const int k1 = kgrpnt(p.ix, p.iy);
        const int k2 = ix2 >= 1 && ix2 <= c3.mxc ? kgrpnt(ix2, p.iy) : 1;
        const int k3 = iy3 >= 1 && iy3 <= c3.myc ? kgrpnt(p.ix, iy3) : 1;
        // SWOMPU returns before the obstacles at an inactive point, and at
        // one whose upwind neighbour lies outside the grid.
        if (k1 <= 1 || k2 <= 1 || (!c3.oned && k3 <= 1)) {
            continue;
        }
        // CROSS holds the obstacle on the link from a point to its neighbour
        // below in x (side 1) and in y (side 2).
        const int link1 = cross(1, call.ksx < 0 ? k1 : k2);
        const int link2 = cross(2, call.ksy < 0 ? k1 : k3);
        if (dangremond(m, link1) || dangremond(m, link2)) {
            writers.push_back({p.ix, p.iy});
        }
    }
    return writers;
}

std::string unsupported_quasi_coherent(const model::Modules& m, bool after) {
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    if (!after) {
        // SWQCINIT would grow MKXC and MKYC, and write KX and KY beyond the
        // arrays it allocated for the first computation, as SWAN does.
        if (q.kx.allocated() || q.ky.allocated()) {
            return "a second computation with the quasi-coherent model";
        }
        // SWQCINIT computes MKXC and MKYC where both are left out (-1), and
        // otherwise takes both as given: one left out, or either below 1,
        // makes it allocate a grid of no point, or fewer, and write its first.
        if (!((q.mkxc == -1 && q.mkyc == -1) || (q.mkxc >= 1 && q.mkyc >= 1))) {
            return "a wave number grid of the quasi-coherent model with only one of MKXC and "
                   "MKYC, or either below 1";
        }
        return {};
    }
    // Before SWCOMP sets up the plans of QC surf breaking's transforms, which
    // have no sizes where SWQCINIT didn't run.
    if (const char* why = gen4(m)) {
        return why;
    }
    if (c3.iqcm == 0) {
        return {};
    }
    // SWQCINIT's sizes in int, which SWCOMP allocates: in 64 bits they must
    // be the same.
    const std::int64_t ncoz = q.ncoz;
    const std::int64_t mxd = q.mxd;
    const std::int64_t myd = q.myd;
    std::int64_t lenwft = 0;
    std::int64_t lensav = 0;
    std::int64_t lenwfd = 0;
    std::int64_t lensvd = 0;
    std::int64_t lensvd_y = 0;
    const bool sized =
        product(ncoz, ncoz, lenwft) && product<std::int64_t>(2, lenwft, lenwft) &&
        dimension(ncoz, single_log2(q.ncoz), lensav) && sum<std::int64_t>(lensav, 4, lensav) &&
        product<std::int64_t>(2, lensav, lensav) && product(mxd, myd, lenwfd) &&
        product<std::int64_t>(2, lenwfd, lenwfd) && dimension(mxd, single_log2(q.mxd), lensvd) &&
        dimension(myd, single_log2(q.myd), lensvd_y) && sum(lensvd, lensvd_y, lensvd) &&
        sum<std::int64_t>(lensvd, 8, lensvd);
    if (!sized || q.lenwft != lenwft || q.lensav != lensav || q.lenwfd != lenwfd ||
        q.lensvd != lensvd) {
        return "the quasi-coherent model with sizes beyond SWAN's integers";
    }
    // FFTPACK's own requirement of the plan, which CFFT2I sets up and CFFT2F
    // reads (service/cfft2.cpp), whose work array LENWFT is as CFFT2F needs:
    // SWQCINIT takes the logarithm in single precision, FFTPACK in double, so
    // that at NCOZ 8192, for one, FFTPACK needs 32802 doubles where SWQCINIT
    // gives 32800.
    const std::int64_t log2 =
        swan::fft_int(math::log(static_cast<double>(q.ncoz)) / math::log(2.0));
    std::int64_t plan = 0;
    if (ncoz < 1 || !dimension(ncoz, log2, plan) || !product<std::int64_t>(2, plan, plan) ||
        !sum<std::int64_t>(plan, 8, plan) || q.lensav < plan) {
        return "a coherent region of the quasi-coherent model whose transforms FFTPACK refuses";
    }
    return {};
}

std::string unsupported_coherent_zones(const model::Modules& m, std::span<const float> dep2) {
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& g = m.m_genarr;
    const auto& q = m.swanqcm;
    if (c3.iqcm == 0) {
        return {};
    }
    // The input grids that SVALQI reads over the coherent zones: SWQCDFT's
    // bottom and water level, and SWQCUFT's current.
    std::vector<int> grids;
    if (c3.iqcm == 1) {
        grids.push_back(1);
        if (c2.varwlv) {
            grids.push_back(7);
        }
    }
    if (c3.icur == 1) {
        grids.push_back(2);
        grids.push_back(3);
    }
    // SVALQI and EQREAL take the module state writable, as SWAN's routines
    // do, and write only their trace and test lines, which the serial mode
    // would have this scan, a step SWAN doesn't take, write too
    // (DeviceImage::kSerial): it samples with TRACE and TEST off.
    auto& state = const_cast<model::Modules&>(m);
    const Quiet quiet(state.ocpcomm4);
    fortran::Io io;
    const int ncoz = q.ncoz;
    for (int iy = 1; iy <= c3.myc; ++iy) {
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            const int kc = g.kgrpnt(ix, iy);
            if (kc <= 1 || static_cast<std::size_t>(kc) > dep2.size()) {
                continue;
            }
            // SWQCDFT, SWQCUFT and SWQCSCAT run at a point deeper than
            // DEPMIN, and SWQCWIG takes its neighbours' Wigner distributions
            // where they are. Such a point is deeper than 0 too: with DEPMIN
            // below 0, unsupported(m, computation) refuses the others first.
            const float dp = dep2[static_cast<std::size_t>(kc - 1)];
            if (!(dp > c3.depmin)) {
                continue;
            }
            // The zone's samples, in SWQCDFT's order, with their depths as it
            // computes them, and the least and greatest of those not the
            // bottom's exception value.
            const float xp = g.xcgrid(ix, iy);
            const float yp = g.ycgrid(ix, iy);
            float hmin = 99999.F;
            float hmax = -99999.F;
            bool dry = false;
            for (int i = 1; i <= ncoz; ++i) {
                for (int j = 1; j <= ncoz; ++j) {
                    const float x = xp + q.xpsc(i);
                    const float y = yp + q.xpsc(j);
                    for (const int igrid : grids) {
                        if (!position_is_a_number(c2, igrid, x, y)) {
                            return "the quasi-coherent model with a coherent zone whose position "
                                   "on an input grid is not a number";
                        }
                    }
                    if (c3.iqcm != 1) {
                        continue;
                    }
                    float d = swan::svalqi(state, io, x, y, 1, g.depth.data(), 1, ix, iy);
                    if (d != c2.excfld(1)) {
                        if (c2.varwlv) {
                            d = d + swan::svalqi(state, io, x, y, 7, g.wlevl.data(), 1, ix, iy);
                        }
                        d = d + c3.wlev;
                        dry = dry || !(d > 0.F);
                        hmin = fortran::minss(hmin, d);
                        hmax = fortran::maxss(hmax, d);
                    }
                }
            }
            // SWQCDFT skips a zone at a frequency whose wave number times
            // HMIN exceeds 2.3, which HMIN no greater than 0 never does, and
            // a flat zone at every frequency; it transforms the others. A
            // sample that is not a number counts as no deeper than 0.
            if (dry && !((hmax - hmin) / (q.xpsc(ncoz) - q.xpsc(1)) < 0.001F)) {
                return "the quasi-coherent model with a coherent zone that reaches a depth of 0 "
                       "or less";
            }
        }
    }
    return {};
}

std::string unsupported_exact_quadruplets(const model::Modules& m, std::span<const float> dep2) {
    const auto& c3 = m.swcomm3;
    // QUAD 51 and 52 compute at deep water's depth, 2000 m. With DEPMIN above
    // that (SET DEPMIN), XNL_MAIN finds it below the minimum depth, and at
    // each point a sweep calls it at, writes a warning and returns no
    // transfer.
    if ((c3.iquad == 51 || c3.iquad == 52) && c3.depmin > 2000.F) {
        // The depths XNL_INIT gets, at the points but the dummy one.
        const std::span<const float> depth = dep2.subspan(1);
        if (swan::xnl_possible_caller(m, depth.data(), static_cast<int>(depth.size()))) {
            return "the exact quadruplets of deep water (QUAD 51 and 52) with DEPMIN above "
                   "2000 m";
        }
    }
    return {};
}

std::string memory_shortfall(std::span<const Allocation> allocations, std::size_t free) {
    std::uint64_t more = 0;
    std::string parts;
    for (const Allocation& a : allocations) {
        if (a.next <= a.now) {
            continue;
        }
        const std::uint64_t grows = a.next - a.now;
        if (__builtin_add_overflow(more, grows, &more)) {
            return "more GPU memory than 64 bits count";
        }
        parts += std::string(parts.empty() ? "" : ", ") + a.name + " " + std::to_string(grows);
    }
    if (more <= free) {
        return {};
    }
    return std::to_string(more) + " more bytes of GPU memory (" + parts + ") than the " +
           std::to_string(free) + " free";
}

std::string xnl_tables_shortfall(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth, std::span<const Allocation> growth, std::size_t free) {
    const std::string why = memory_shortfall(growth, free);
    if (why.empty()) {
        return {};
    }
    return "it needs " + why + swan::xnl_files_left(m, io, depth, ndepth);
}

}  // namespace barracuda::backend::cuda
