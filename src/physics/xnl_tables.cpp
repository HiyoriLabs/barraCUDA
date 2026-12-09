// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The host's part of the exact quadruplets on a device (xnl_tables.hpp): the
// admission before XNL_INIT, and the tables after it, from mod_xnl4v5.f90's
// XNL_INIT, Q_SETCONFIG, Q_ALLOCATE, Q_INIT, Q_CTRGRID and Q_GETLOCUS.

#include "physics/xnl_tables.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "physics/m_fileio.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_device.hpp"

namespace barracuda::swan {

namespace {

// The settings that XNL_INIT makes without a file xnl4v5.cfg: SWAN's inputs
// and Q_SETCONFIG's defaults for IQUAD (xnl_main.cpp, xnl_admin.cpp).
model::MXnldata defaults(const model::Modules& m) {
    const model::Swcomm3& c3 = m.swcomm3;
    const int iquad = c3.iquad - 50;
    model::MXnldata d{};
    // XNL_INIT's arguments and its own settings.
    d.q_mindepth = m.m_constants.trshdep;
    d.q_maxdepth = 2000.F;
    d.q_dstep = 0.1F;
    d.iufind = 1;
    d.q_grav = c3.grav;
    d.qf_tail = -c3.pwtail(1);
    d.iq_type = iquad;
    d.iq_prt = 0;
    d.iq_test = 0;
    d.iq_trace = 0;
    d.iq_log = 0;
    d.iq_grid = 3;
    d.iq_screen = 0;
    d.nkq = c3.msc;
    d.naq = c3.mdc;
    // Q_SETCONFIG's.
    d.nlocus0 = 30;
    d.iq_compact = 1;
    d.id_facmax = 2;
    d.iq_filt = 1;
    d.iq_gauleg = 0;
    d.iq_interp = 1;
    d.iq_locus = 2;
    d.iq_lump = 0;
    d.iq_make = 1;
    d.iq_mod = 1;
    d.iq_nsimp = 0;
    d.iq_qrule = 1;
    d.iq_search = 0;
    d.iq_sym = 1;
    d.iq_tail = 1;
    d.iq_xdia = 0;
    d.qf_krat = 2.5F;
    d.qf_dmax = 75.F;
    d.qf_frac = 0.1F;
    d.ff_tail = 0.75F;
    d.iq_geom = 0;
    d.iq_dscale = iquad == 2 ? 1 : 0;
    d.iq_disp = iquad == 3 ? 2 : 1;
    d.iq_cple = iquad == 3 ? 2 : 1;
    d.iq_integ = 0;
    d.iq_trf = 0;
    d.iq_t13 = 0;
    // XNL_INIT's.
    d.klocus = d.nlocus0;
    return d;
}

// The first setting of x that is not d's, or empty.
std::string changed_setting(const model::MXnldata& x, const model::MXnldata& d) {
    const std::array<std::pair<const char*, bool>, 43> same = {{
        {"Q_MINDEPTH", x.q_mindepth == d.q_mindepth},
        {"Q_MAXDEPTH", x.q_maxdepth == d.q_maxdepth},
        {"Q_DSTEP", x.q_dstep == d.q_dstep},
        {"IUFIND", x.iufind == d.iufind},
        {"Q_GRAV", x.q_grav == d.q_grav},
        {"QF_TAIL", x.qf_tail == d.qf_tail},
        {"IQ_TYPE", x.iq_type == d.iq_type},
        {"IQ_PRT", x.iq_prt == d.iq_prt},
        {"IQ_TEST", x.iq_test == d.iq_test},
        {"IQ_TRACE", x.iq_trace == d.iq_trace},
        {"IQ_LOG", x.iq_log == d.iq_log},
        {"IQ_GRID", x.iq_grid == d.iq_grid},
        {"IQ_SCREEN", x.iq_screen == d.iq_screen},
        {"NKQ", x.nkq == d.nkq},
        {"NAQ", x.naq == d.naq},
        {"NLOCUS0", x.nlocus0 == d.nlocus0},
        {"IQ_COMPACT", x.iq_compact == d.iq_compact},
        {"ID_FACMAX", x.id_facmax == d.id_facmax},
        {"IQ_FILT", x.iq_filt == d.iq_filt},
        {"IQ_GAULEG", x.iq_gauleg == d.iq_gauleg},
        {"IQ_INTERP", x.iq_interp == d.iq_interp},
        {"IQ_LOCUS", x.iq_locus == d.iq_locus},
        {"IQ_LUMP", x.iq_lump == d.iq_lump},
        {"IQ_MAKE", x.iq_make == d.iq_make},
        {"IQ_MOD", x.iq_mod == d.iq_mod},
        {"IQ_NSIMP", x.iq_nsimp == d.iq_nsimp},
        {"IQ_QRULE", x.iq_qrule == d.iq_qrule},
        {"IQ_SEARCH", x.iq_search == d.iq_search},
        {"IQ_SYM", x.iq_sym == d.iq_sym},
        {"IQ_TAIL", x.iq_tail == d.iq_tail},
        {"IQ_XDIA", x.iq_xdia == d.iq_xdia},
        {"QF_KRAT", x.qf_krat == d.qf_krat},
        {"QF_DMAX", x.qf_dmax == d.qf_dmax},
        {"QF_FRAC", x.qf_frac == d.qf_frac},
        {"FF_TAIL", x.ff_tail == d.ff_tail},
        {"IQ_GEOM", x.iq_geom == d.iq_geom},
        {"IQ_DSCALE", x.iq_dscale == d.iq_dscale},
        {"IQ_DISP", x.iq_disp == d.iq_disp},
        {"IQ_CPLE", x.iq_cple == d.iq_cple},
        {"IQ_INTEG", x.iq_integ == d.iq_integ},
        {"IQ_TRF", x.iq_trf == d.iq_trf},
        {"IQ_T13", x.iq_t13 == d.iq_t13},
        {"KLOCUS", x.klocus == d.klocus},
    }};
    for (const auto& [name, equal] : same) {
        if (!equal) {
            return name;
        }
    }
    return {};
}

// The extents of the interaction grids of the settings, as Q_ALLOCATE
// allocates them with IQ_GEOM 0: QUAD_NLOC(MKQ, MAQ) and the other arrays
// (MKQ, MAQ, KLOCUS).
struct Shape {
    int nkq = 0;
    int naq = 0;
    int mkq = 0;
    int maq = 0;
    int klocus = 0;

    [[nodiscard]] std::size_t loci() const {
        return static_cast<std::size_t>(mkq) * static_cast<std::size_t>(maq);
    }
    [[nodiscard]] std::size_t points() const { return loci() * static_cast<std::size_t>(klocus); }
};

Shape shape_of(const model::MXnldata& x) {
    return {.nkq = x.nkq,
            .naq = x.naq,
            .mkq = (x.nkq * (x.nkq + 1)) / 2,
            .maq = (x.naq / 2) + 1,
            .klocus = x.klocus};
}

// An interaction grid, what Q_GETLOCUS reads of it: QUAD_NLOC, and QUAD_IK2,
// QUAD_IA2, QUAD_IK4 and QUAD_IA4, then QUAD_W1K2 to QUAD_W4K2, QUAD_W1K4 to
// QUAD_W4K4, QUAD_ZZ, QUAD_T2 and QUAD_T4, in the order of the BQF file's
// records.
struct Grid {
    std::vector<std::int32_t> nloc;
    std::array<std::vector<std::int32_t>, 4> ints;
    std::array<std::vector<float>, 11> reals;
};

// Equal bit for bit, NaNs and signed zeros included.
bool same_bits(const Grid& a, const Grid& b) {
    const auto same = [](const auto& u, const auto& v) {
        return u.size() == v.size() && std::memcmp(u.data(), v.data(), u.size() * sizeof u[0]) == 0;
    };
    bool equal = same(a.nloc, b.nloc);
    for (std::size_t i = 0; i < a.ints.size(); ++i) {
        equal = equal && same(a.ints[i], b.ints[i]);
    }
    for (std::size_t i = 0; i < a.reals.size(); ++i) {
        equal = equal && same(a.reals[i], b.reals[i]);
    }
    return equal;
}

// The grid that XNL_INIT left in memory, or nothing when its arrays don't
// have the extents of shape.
bool memory_grid(const model::MXnldata& x, const Shape& shape, Grid& grid) {
    const std::array<const fortran::Array<int, 3>*, 4> ints = {&x.quad_ik2, &x.quad_ia2,
                                                               &x.quad_ik4, &x.quad_ia4};
    const std::array<const fortran::Array<float, 3>*, 11> reals = {
        &x.quad_w1k2, &x.quad_w2k2, &x.quad_w3k2, &x.quad_w4k2, &x.quad_w1k4, &x.quad_w2k4,
        &x.quad_w3k4, &x.quad_w4k4, &x.quad_zz,   &x.quad_t2,   &x.quad_t4};
    const auto points = static_cast<fortran::Index>(shape.points());
    if (!x.quad_nloc.allocated() ||
        x.quad_nloc.size() != static_cast<fortran::Index>(shape.loci())) {
        return false;
    }
    grid.nloc.assign(x.quad_nloc.data(), x.quad_nloc.data() + x.quad_nloc.size());
    for (std::size_t i = 0; i < ints.size(); ++i) {
        if (!ints[i]->allocated() || ints[i]->size() != points) {
            return false;
        }
        grid.ints[i].assign(ints[i]->data(), ints[i]->data() + points);
    }
    for (std::size_t i = 0; i < reals.size(); ++i) {
        if (!reals[i]->allocated() || reals[i]->size() != points) {
            return false;
        }
        grid.reals[i].assign(reals[i]->data(), reals[i]->data() + points);
    }
    return true;
}

// Why grid isn't an interaction grid of shape whose indices the point
// routine can take, or empty: each locus has NLOC -1 (k1 = k3, never made),
// 0 or up to KLOCUS points, each point IK2 and IK4 in 1 to NKQ, and IA2 and
// IA4 in -NAQ to NAQ, so that they stay small and exact as Q_GETLOCUS
// shifts and mirrors them.
std::string invalid(const Grid& grid, const Shape& shape) {
    const std::size_t loci = shape.loci();
    for (std::size_t l = 0; l < loci; ++l) {
        const std::int32_t n = grid.nloc[l];
        if (n < -1 || n > shape.klocus) {
            return "a locus of " + std::to_string(n) + " points, not -1 to " +
                   std::to_string(shape.klocus);
        }
        for (std::int32_t i = 0; i < n; ++i) {
            const std::size_t at = l + (static_cast<std::size_t>(i) * loci);
            for (const std::size_t k : {0U, 2U}) {
                const std::int32_t ik = grid.ints[k][at];
                if (ik < 1 || ik > shape.nkq) {
                    return "a wave number index " + std::to_string(ik) + " not in 1 to " +
                           std::to_string(shape.nkq);
                }
            }
            for (const std::size_t k : {1U, 3U}) {
                const std::int32_t ia = grid.ints[k][at];
                if (ia < -shape.naq || ia > shape.naq) {
                    return "a direction index " + std::to_string(ia) + " not in " +
                           std::to_string(-shape.naq) + " to " + std::to_string(shape.naq);
                }
            }
        }
    }
    return {};
}

// Why a point of a locus of grid, one of the NLOC that the point routine
// reads, has a weight, QUAD_ZZ, QUAD_T2 or QUAD_T4 that isn't finite, or
// empty. T13 would make NaNs of it whose bits a device doesn't reproduce: it
// drops a NaN's payload, and makes another NaN than x86 of 0 times infinity.
std::string non_finite(const Grid& grid, const Shape& shape) {
    constexpr std::array<const char*, 11> kNames = {
        "QUAD_W1K2", "QUAD_W2K2", "QUAD_W3K2", "QUAD_W4K2", "QUAD_W1K4", "QUAD_W2K4",
        "QUAD_W3K4", "QUAD_W4K4", "QUAD_ZZ",   "QUAD_T2",   "QUAD_T4"};
    const std::size_t loci = shape.loci();
    for (std::size_t l = 0; l < loci; ++l) {
        for (std::int32_t i = 0; i < grid.nloc[l]; ++i) {
            const std::size_t at = l + (static_cast<std::size_t>(i) * loci);
            for (std::size_t k = 0; k < grid.reals.size(); ++k) {
                if (!std::isfinite(grid.reals[k][at])) {
                    return std::string("a point of a locus whose ") + kNames[k] + " is not finite";
                }
            }
        }
    }
    return {};
}

// A file of records as gfortran writes them for sequential unformatted
// access, each between two 4-byte markers of its length, read raw on a unit
// of its own with stream access, which closes with it. A record too long for
// one marker continues in subrecords, whose markers gfortran makes negative
// where one continues another; this reads none of them, but notes them
// (continued()), as SWAN's sequential reads would join them.
class Records {
public:
    Records(fortran::Io& io, const std::string& file) : io_(io) {
        int ierr = 0;
        z_flunit(io_, unit_, ierr);
        if (unit_ > 0) {
            open_ = io_.open({.unit = unit_,
                              .file = file,
                              .status = "old",
                              .form = "unformatted",
                              .access = "stream",
                              .action = "read",
                              .handles = fortran::kIostat}) == 0;
        }
    }
    Records(const Records&) = delete;
    Records(Records&&) = delete;
    Records& operator=(const Records&) = delete;
    Records& operator=(Records&&) = delete;
    ~Records() {
        if (open_) {
            (void)io_.close(unit_);
        }
    }

    [[nodiscard]] bool open() const { return open_; }
    [[nodiscard]] bool continued() const { return continued_; }

    // The length of the next record, from the marker before it.
    bool start(std::size_t& length) {
        std::int32_t marker = 0;
        if (!read_marker(marker) || marker < 0) {
            return false;
        }
        length = static_cast<std::size_t>(marker);
        return true;
    }

    // The next bytes of the record.
    bool read(std::vector<char>& bytes) {
        if (bytes.empty()) {
            return true;
        }
        auto transfer = io_.read_unformatted(unit_, fortran::kIostat);
        transfer >> std::span<char>(bytes);
        return transfer.finish() == 0;
    }

    // Skips the next n bytes of the record.
    bool skip(std::size_t n) {
        std::vector<char> bytes(std::min<std::size_t>(n, 1U << 20U));
        for (std::size_t left = n; left > 0;) {
            bytes.resize(std::min(left, bytes.size()));
            if (!read(bytes)) {
                return false;
            }
            left -= bytes.size();
        }
        return true;
    }

    // The end of a record of length bytes: the marker after it.
    bool end(std::size_t length) {
        std::int32_t marker = 0;
        return read_marker(marker) && marker >= 0 && static_cast<std::size_t>(marker) == length;
    }

    // The next record, if it has exactly size bytes.
    bool next(std::vector<char>& bytes, std::size_t size) {
        std::size_t length = 0;
        if (!start(length) || length != size) {
            return false;
        }
        bytes.resize(size);
        return read(bytes) && end(size);
    }

private:
    bool read_marker(std::int32_t& marker) {
        int value = 0;
        auto transfer = io_.read_unformatted(unit_, fortran::kIostat);
        transfer >> value;
        marker = value;
        const bool read = transfer.finish() == 0;
        continued_ = continued_ || (read && marker < 0);
        return read;
    }

    fortran::Io& io_;
    int unit_ = -1;
    bool open_ = false;
    bool continued_ = false;
};

template <typename T>
std::vector<T> elements(const std::vector<char>& bytes) {
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

// What a BQF file holds for Q_CTRGRID.
enum class Bqf : std::uint8_t {
    // No such file: Q_CTRGRID makes it.
    kAbsent,
    // A header Q_CTRGRID can't read, or another than its own: it makes the
    // grid again.
    kRemade,
    // A grid of the settings, which Q_CTRGRID reads unless its frequencies,
    // directions or depth differ.
    kGrid,
    // A header Q_CTRGRID takes, but not what it then reads without a check;
    // or a record that continues in subrecords, which its reads would join.
    kMalformed,
};

struct BqfContents {
    std::vector<float> z_sig;
    std::vector<float> z_ad;
    float z_depth = 0.F;
    Grid grid;
};

// Reads the BQF file name as Q_CTRGRID would with the settings of shape and
// header, which expects 26 records: the header; NAZ and NKZ; Z_SIG(NKZ);
// Z_AD(NAZ); IQ_GEOM, IQ_DISP and IQ_GEOM again; Z_DEPTH; QUAD_NLOC; the
// fifteen arrays of grid; QUAD_JAC, QUAD_CPLE, QUAD_SYM and QUAD_WS.
Bqf read_bqf(fortran::Io& io, const std::string& name, const Shape& shape,
             const fortran::Character<23>& header, BqfContents& contents, std::string& why) {
    if (!io.inquire_file(name).exist) {
        return Bqf::kAbsent;
    }
    Records records(io, name);
    if (!records.open()) {
        why = "it can't be read";
        return Bqf::kMalformed;
    }
    // Q_CTRGRID reads on without a check after its header: why the file
    // doesn't hold what it reads. Its reads would join a record that
    // continues in subrecords, whichever record it is, which these don't.
    const std::string continued = "it continues a record in subrecords";
    const auto fail = [&](const std::string& what) {
        why = records.continued() ? continued : what;
        return Bqf::kMalformed;
    };

    // Q_CTRGRID's READ (LUQ_BQF, IOSTAT=IERR) R_HEADER, which fails, and
    // has Q_CTRGRID make the grid again, if the record is shorter, but joins
    // a header that continues in subrecords.
    fortran::Character<23> r_header{};
    std::vector<char> bytes(r_header.span().size());
    std::size_t length = 0;
    if (!records.start(length)) {
        return records.continued() ? fail(continued) : Bqf::kRemade;
    }
    if (length < bytes.size() || !records.read(bytes)) {
        return Bqf::kRemade;
    }
    std::copy(bytes.begin(), bytes.end(), r_header.span().begin());
    if (!fortran::equal(r_header.trimmed(), header.trimmed())) {
        return Bqf::kRemade;
    }

    if (!records.skip(length - bytes.size()) || !records.end(length)) {
        return fail("its header is not a record");
    }
    const std::size_t nkq = static_cast<std::size_t>(shape.nkq);
    const std::size_t naq = static_cast<std::size_t>(shape.naq);
    if (!records.next(bytes, 2 * sizeof(std::int32_t))) {
        return fail("its record of NAZ and NKZ is not two integers");
    }
    const std::vector<std::int32_t> sizes = elements<std::int32_t>(bytes);
    if (sizes[0] != shape.naq || sizes[1] != shape.nkq) {
        return fail("it has " + std::to_string(sizes[0]) + " directions and " +
                    std::to_string(sizes[1]) + " wave numbers, not " + std::to_string(shape.naq) +
                    " and " + std::to_string(shape.nkq));
    }
    if (!records.next(bytes, nkq * sizeof(float))) {
        return fail("its record of Z_SIG doesn't hold NKZ reals");
    }
    contents.z_sig = elements<float>(bytes);
    if (!records.next(bytes, naq * sizeof(float))) {
        return fail("its record of Z_AD doesn't hold NAZ reals");
    }
    contents.z_ad = elements<float>(bytes);
    if (!records.next(bytes, 3 * sizeof(std::int32_t))) {
        return fail("its record of IQ_GEOM, IQ_DISP and IQ_CPLE is not three integers");
    }
    if (!records.next(bytes, sizeof(float))) {
        return fail("its record of the depth is not one real");
    }
    contents.z_depth = elements<float>(bytes)[0];

    const std::size_t loci = shape.loci() * sizeof(std::int32_t);
    const std::size_t points = shape.points() * sizeof(float);
    if (!records.next(bytes, loci)) {
        return fail("its record of QUAD_NLOC doesn't hold MKQ*MAQ integers");
    }
    contents.grid.nloc = elements<std::int32_t>(bytes);
    for (auto& ints : contents.grid.ints) {
        if (!records.next(bytes, points)) {
            return fail("a record of its indices doesn't hold MKQ*MAQ*KLOCUS integers");
        }
        ints = elements<std::int32_t>(bytes);
    }
    for (auto& reals : contents.grid.reals) {
        if (!records.next(bytes, points)) {
            return fail("a record of its weights doesn't hold MKQ*MAQ*KLOCUS reals");
        }
        reals = elements<float>(bytes);
    }
    // QUAD_JAC, QUAD_CPLE, QUAD_SYM and QUAD_WS, which only test output reads.
    for (int record = 1; record <= 4; ++record) {
        if (!records.next(bytes, points)) {
            return fail("a record of its test data doesn't hold MKQ*MAQ*KLOCUS reals");
        }
    }
    why = invalid(contents.grid, shape);
    return why.empty() ? Bqf::kGrid : Bqf::kMalformed;
}

// The depth of each grid that XNL_INIT makes, in its order: those not below
// Q_MINDEPTH, and with IQUAD 1 the first only.
std::vector<float> init_depths(const model::MXnldata& d, int iquad, const float* depth,
                               int ndepth) {
    std::vector<float> depths;
    for (int i = 0; i < ndepth; ++i) {
        float q_depth = depth[i];
        if (iquad == 1 || iquad == 2) {
            q_depth = d.q_maxdepth;
        }
        if (!(q_depth < d.q_mindepth)) {
            depths.push_back(q_depth);
        }
        if (iquad == 1) {
            break;
        }
    }
    return depths;
}

// The grid file and depth S_DEPTH of each finite depth of XNL_INIT's grids.
std::vector<std::pair<std::string, float>> init_files(const model::MXnldata& d, int iquad,
                                                      const float* depth, int ndepth) {
    std::vector<std::pair<std::string, float>> files;
    for (const float q_depth : init_depths(d, iquad, depth, ndepth)) {
        if (std::isfinite(q_depth)) {
            const XnlBqfName bqf = xnl_bqf_name(d.iq_disp, q_depth, d.q_dstep, d.q_maxdepth);
            files.emplace_back(std::string(bqf.name.trimmed()), bqf.s_depth);
        }
    }
    return files;
}

// Whether INT(x), which truncates, is a default integer.
bool fits_int(float x) {
    constexpr float kLimit = 2147483648.F;
    return x >= -kLimit && x < kLimit;
}

// A depth in metres, to the centimetre: up to 39 digits before the point.
std::string metres(float depth) {
    std::array<char, 48> text{};
    (void)std::snprintf(text.data(), text.size(), "%.2f", static_cast<double>(depth));
    return text.data();
}

// "a", "a and b", "a, b and c".
std::string listed(const std::vector<std::string>& names) {
    std::string text;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) {
            text += i + 1 == names.size() ? " and " : ", ";
        }
        text += names[i];
    }
    return text;
}

}  // namespace

std::string xnl_files_left(const model::Modules& m, fortran::Io& io, const float* depth,
                           int ndepth) {
    const model::MXnldata d = defaults(m);
    std::vector<std::string> names;
    for (const char* name : {"xnl4v5.log", "xnl4v5.prt", "xnl4v5.err"}) {
        if (io.inquire_file(name).exist) {
            names.emplace_back(name);
        }
    }
    for (const auto& file : init_files(d, m.swcomm3.iquad - 50, depth, ndepth)) {
        if (std::find(names.begin(), names.end(), file.first) == names.end() &&
            io.inquire_file(file.first).exist) {
            names.push_back(file.first);
        }
    }
    return ". XNL_INIT has run already: it deleted any earlier xnl4v5.err and left " +
           listed(names) + " in the working directory";
}

std::string xnl_admission(const model::Modules& m, fortran::Io& io, const float* depth, int ndepth,
                          bool caller) {
    // Q_SETCONFIG takes settings from this file.
    if (io.inquire_file("xnl4v5.cfg").exist) {
        return "the exact quadruplets with the settings of xnl4v5.cfg";
    }

    // XNL_INIT's Q_ALLOCATE and this file's shape_of compute MKQ as
    // NKQ*(NKQ+1)/2 in default integers.
    const model::MXnldata d = defaults(m);
    const int iquad = m.swcomm3.iquad - 50;
    const auto nkq = static_cast<std::int64_t>(d.nkq);
    if (nkq * (nkq + 1) > std::numeric_limits<int>::max()) {
        return "the exact quadruplets on " + std::to_string(d.nkq) +
               " frequencies, where NKQ*(NKQ+1) overflows an integer";
    }

    // Q_CTRGRID, and xnl_bqf_name after it, convert a depth to an integer
    // for its file with IQ_DISP 2: its code INT(Q_DEPTH/Q_DSTEP+0.5), in
    // single precision, which JDEP takes as it is, INT(10*Q_DSTEP) being 1.
    for (const float q_depth : init_depths(d, iquad, depth, ndepth)) {
        if (!std::isfinite(q_depth)) {
            return "the exact quadruplets with a depth that is not finite";
        }
        if (d.iq_disp == 2 && !fits_int((q_depth / d.q_dstep) + 0.5F)) {
            return "the exact quadruplets with a depth of " + metres(q_depth) +
                   " m, whose code for its grid file overflows an integer";
        }
    }

    // Each grid file that XNL_INIT will read, whose header its Q_CTRGRID
    // takes for its own.
    const Shape shape = shape_of(d);
    const fortran::Character<23> header = xnl_bqf_header(d);
    const auto files = init_files(d, iquad, depth, ndepth);
    std::unordered_set<std::string> seen;
    for (const auto& file : files) {
        const std::string& name = file.first;
        if (!seen.insert(name).second) {
            continue;
        }
        BqfContents contents;
        std::string why;
        if (read_bqf(io, name, shape, header, contents, why) == Bqf::kMalformed) {
            return std::string("the exact quadruplets with the grid file ")
                .append(name)
                .append(", which XNL_INIT would read: ")
                .append(why);
        }
    }

    // A grid file of two depths S_DEPTH, which SWAN's sweep would make
    // again, at the first point of each depth that it reaches after the
    // other. Only IQ_DISP 2 names a file by its depth: each later depth of a
    // file against its first.
    if (caller && d.iq_disp == 2) {
        std::unordered_map<std::string, float> first;
        for (const auto& [name, s_depth] : files) {
            const auto [at, added] = first.try_emplace(name, s_depth);
            if (!added &&
                std::bit_cast<std::uint32_t>(at->second) != std::bit_cast<std::uint32_t>(s_depth)) {
                return "the exact quadruplets with depths of " + metres(at->second) + " and " +
                       metres(s_depth) + " m, which share the grid file " + name;
            }
        }
    }
    return {};
}

model::XnlView XnlTables::view() const {
    model::XnlView v;
    v.s = settings;
    v.q_sig = {q_sig.data(), {settings.nkq}};
    v.q_ad = {q_ad.data(), {settings.naq}};
    v.grid = {grid.data(), {3, settings.nkq, grids}};
    v.records = {records.data(),
                 {fortran::Bounds(0, static_cast<fortran::Index>(records.size()) - 1)}};
    v.offsets = {offsets.data(), {fortran::Bounds(0, loci), classes}};
    v.class_of_point = {class_of_point.data(), {mcgrd}};
    v.grid_of_point = {grid_of_point.data(), {mcgrd}};
    return v;
}

std::string xnl_tables(model::Modules& m, fortran::Io& io, int ierror, const float* depth,
                       int ndepth, bool caller, XnlTables& tables) {
    tables = XnlTables{};
    if (!caller) {
        return {};
    }
    model::MXnldata& x = m.m_xnldata;
    const model::Swcomm3& c3 = m.swcomm3;
    const int iquad = c3.iquad - 50;
    const auto refused = [&](const std::string& why) {
        return "the exact quadruplets: " + why + xnl_files_left(m, io, depth, ndepth);
    };

    if (ierror != 0) {
        return refused("XNL_INIT returned the error " + std::to_string(ierror));
    }
    if (x.iq_err != 0) {
        return refused("XNL_INIT met " + std::to_string(x.iq_err) + " errors");
    }
    if (const std::string name = changed_setting(x, defaults(m)); !name.empty()) {
        return refused("XNL_INIT's " + name + " is not that of Q_SETCONFIG's defaults");
    }
    const Shape shape = shape_of(x);
    const int nkq = x.nkq;
    const int naq = x.naq;

    // The class and spectral grid of each point a sweep may call SWINTFXNL
    // at: the grid file of its depth, as Q_CTRGRID names it, and its own
    // depth or deep water's, where Q_INIT makes the wave numbers.
    tables.mcgrd = ndepth + 1;
    tables.class_of_point.assign(static_cast<std::size_t>(tables.mcgrd), 0);
    tables.grid_of_point.assign(static_cast<std::size_t>(tables.mcgrd), 0);
    std::vector<std::string> class_files;
    std::vector<float> class_depths;
    std::unordered_map<std::string, int> class_of_file;
    std::vector<float> grid_depths;
    std::map<std::uint32_t, int> grid_of_depth;
    for (int kc = 2; kc <= tables.mcgrd; ++kc) {
        const float d = depth[kc - 2];
        // SWOMPU skips a point whose depth is at most DEPMIN.
        if (d <= c3.depmin) {
            continue;
        }
        if (!std::isfinite(d)) {
            return refused("a depth that is not finite");
        }
        float q_depth = d;
        if (iquad == 1 || iquad == 2) {
            q_depth = x.q_maxdepth;
        }
        if (q_depth < x.q_mindepth) {
            return refused("a depth below Q_MINDEPTH, where SWAN writes a warning");
        }
        const XnlBqfName bqf = xnl_bqf_name(x.iq_disp, q_depth, x.q_dstep, x.q_maxdepth);
        const std::string file(bqf.name.trimmed());
        const auto [entry, new_file] =
            class_of_file.try_emplace(file, static_cast<int>(class_files.size()) + 1);
        if (new_file) {
            class_files.push_back(file);
            class_depths.push_back(bqf.s_depth);
        } else if (std::bit_cast<std::uint32_t>(
                       class_depths[static_cast<std::size_t>(entry->second - 1)]) !=
                   std::bit_cast<std::uint32_t>(bqf.s_depth)) {
            return refused("two depths share the grid file " + file);
        }
        tables.class_of_point[static_cast<std::size_t>(kc - 1)] = entry->second;
        const auto [at, added] = grid_of_depth.try_emplace(
            std::bit_cast<std::uint32_t>(q_depth), static_cast<int>(grid_depths.size()) + 1);
        if (added) {
            grid_depths.push_back(q_depth);
        }
        tables.grid_of_point[static_cast<std::size_t>(kc - 1)] = at->second;
    }

    // Q_ADDTAIL reads Q_SIG(ISIG_TAIL), the last frequency below the start
    // of the tail, which must exist.
    if (x.iq_tail == 1) {
        const float sig_tail = x.ff_tail * x.q_sig(nkq);
        int isig_tail = 0;
        for (int isig = 1; isig <= nkq; ++isig) {
            if (x.q_sig(isig) < sig_tail) {
                isig_tail = isig;
            }
        }
        if (isig_tail < 1) {
            return refused("no frequency below the start of the parametric tail");
        }
    }

    // Each class's grid: with IQUAD 51 and 52 the one XNL_INIT made or read,
    // in memory, where SWAN's sweep finds it; with 53, from its file, as
    // Q_CTRGRID reads it and if it would, and the one in memory, which
    // SWAN's sweep finds first, the same.
    std::vector<Grid> grids;
    const std::string resident(x.lastquadfile.trimmed());
    for (std::size_t c = 0; c < class_files.size(); ++c) {
        const std::string& file = class_files[c];
        Grid grid;
        if (x.iq_disp == 1) {
            if (file != resident || !memory_grid(x, shape, grid)) {
                return refused("XNL_INIT left no grid of " + file + " in memory");
            }
            if (const std::string why = invalid(grid, shape); !why.empty()) {
                return refused(
                    std::string("the grid of ").append(file).append(" has ").append(why));
            }
        } else {
            BqfContents contents;
            std::string why;
            const Bqf read = read_bqf(io, file, shape, xnl_bqf_header(x), contents, why);
            if (read == Bqf::kAbsent) {
                return refused("the grid file " + file + " is missing");
            }
            if (read == Bqf::kRemade) {
                return refused("the grid file " + file + " has another header");
            }
            if (read == Bqf::kMalformed) {
                return refused(std::string("the grid file ")
                                   .append(file)
                                   .append(" is malformed: ")
                                   .append(why));
            }
            // Q_CTRGRID's tests, after which it makes the grid again.
            bool remade = false;
            for (int iaz = 1; iaz <= naq; ++iaz) {
                remade = remade ||
                         std::abs(x.q_ad(iaz) - contents.z_ad[static_cast<std::size_t>(iaz - 1)]) >
                             0.01F;
            }
            for (int ikz = 1; ikz <= nkq; ++ikz) {
                remade =
                    remade || std::abs(x.q_sig(ikz) -
                                       contents.z_sig[static_cast<std::size_t>(ikz - 1)]) > 0.01F;
            }
            remade =
                remade || (std::abs(contents.z_depth - class_depths[c]) > 0.09F && x.iq_disp > 1);
            if (remade) {
                return refused("SWAN's sweep would make the grid file " + file + " again");
            }
            grid = std::move(contents.grid);
            if (file == resident) {
                Grid memory;
                if (!memory_grid(x, shape, memory) || !same_bits(grid, memory)) {
                    return refused("the grid in memory differs from the grid file " + file);
                }
            }
        }
        if (const std::string why = non_finite(grid, shape); !why.empty()) {
            return refused(std::string("the grid of ").append(file).append(" has ").append(why));
        }
        grids.push_back(std::move(grid));
    }

    // The tables: each class's loci in the order of QUAD_NLOC's elements,
    // their points in ILOC's order.
    const std::size_t loci = shape.loci();
    tables.loci = static_cast<int>(loci);
    tables.classes = static_cast<int>(grids.size());
    std::uint64_t total = 0;
    for (const Grid& grid : grids) {
        for (std::size_t l = 0; l < loci; ++l) {
            tables.offsets.push_back(static_cast<std::uint32_t>(total));
            const std::int32_t n = std::max(grid.nloc[l], 0);
            total += static_cast<std::uint64_t>(n);
            if (total > std::numeric_limits<std::uint32_t>::max()) {
                return refused("more than 2^32 - 1 points on the loci");
            }
            for (std::int32_t i = 0; i < n; ++i) {
                const std::size_t at = l + (static_cast<std::size_t>(i) * loci);
                model::XnlLocusRecord& r = tables.records.emplace_back();
                r.ik2 = grid.ints[0][at];
                r.ia2 = grid.ints[1][at];
                r.ik4 = grid.ints[2][at];
                r.ia4 = grid.ints[3][at];
                r.w1k2 = grid.reals[0][at];
                r.w2k2 = grid.reals[1][at];
                r.w3k2 = grid.reals[2][at];
                r.w4k2 = grid.reals[3][at];
                r.w1k4 = grid.reals[4][at];
                r.w2k4 = grid.reals[5][at];
                r.w3k4 = grid.reals[6][at];
                r.w4k4 = grid.reals[7][at];
                r.zz = grid.reals[8][at];
                r.t2 = grid.reals[9][at];
                r.t4 = grid.reals[10][at];
            }
        }
        tables.offsets.push_back(static_cast<std::uint32_t>(total));
    }

    // The settings, and Q_INIT's grids, which no depth changes but Q_K,
    // Q_KPOW and Q_DK: those of each depth from the port's Q_INIT, on the
    // module state, which then gets its own back.
    model::XnlSettings& s = tables.settings;
    s.nkq = nkq;
    s.naq = naq;
    s.iaq1 = x.iaq1;
    s.iaq2 = x.iaq2;
    s.iaref = x.iaref;
    s.iamax = x.iamax;
    s.klocus = x.klocus;
    s.iq_type = x.iq_type;
    s.iq_sym = x.iq_sym;
    s.iq_filt = x.iq_filt;
    s.iq_tail = x.iq_tail;
    s.iq_dscale = x.iq_dscale;
    s.qf_krat = x.qf_krat;
    s.qf_dmax = x.qf_dmax;
    s.qf_frac = x.qf_frac;
    s.ff_tail = x.ff_tail;
    s.qf_tail = x.qf_tail;
    s.q_grav = x.q_grav;
    s.q_maxdepth = x.q_maxdepth;
    s.q_mindepth = x.q_mindepth;
    s.q_delta = x.q_delta;
    s.q_deltad = x.q_deltad;
    tables.q_sig.assign(x.q_sig.data(), x.q_sig.data() + nkq);
    tables.q_ad.assign(x.q_ad.data(), x.q_ad.data() + naq);
    tables.grids = static_cast<int>(grid_depths.size());
    {
        model::MXnldata saved = x;
        for (const float q_depth : grid_depths) {
            x.q_depth = q_depth;
            q_init(m, io);
            for (int ik = 1; ik <= nkq; ++ik) {
                tables.grid.push_back(x.q_k(ik));
                tables.grid.push_back(x.q_kpow(ik));
                tables.grid.push_back(x.q_dk(ik));
            }
        }
        x = std::move(saved);
    }

    // Every configuration that Q_XNL4V4 may visit keeps the directions it
    // interpolates at on the circle: MOD(T_IA - 1 + NAQ, NAQ) needs T_IA2
    // and T_IA4 of at least 1 - NAQ.
    const model::XnlView v = tables.view();
    for (int klass = 1; klass <= tables.classes; ++klass) {
        // Each locus's least and greatest directions.
        std::vector<std::array<int, 4>> bounds(loci);
        for (std::size_t l = 0; l < loci; ++l) {
            std::array<int, 4> b = {
                std::numeric_limits<int>::max(), std::numeric_limits<int>::max(),
                std::numeric_limits<int>::min(), std::numeric_limits<int>::min()};
            for (std::uint32_t r = v.offsets(static_cast<fortran::Index>(l), klass);
                 r < v.offsets(static_cast<fortran::Index>(l) + 1, klass); ++r) {
                b[0] = std::min(b[0], v.records(r).ia2);
                b[1] = std::min(b[1], v.records(r).ia4);
                b[2] = std::max(b[2], v.records(r).ia2);
                b[3] = std::max(b[3], v.records(r).ia4);
            }
            bounds[l] = b;
        }
        for (int ik1 = 1; ik1 <= nkq; ++ik1) {
            const int jk3 = s.iq_sym == 0 ? 1 : ik1;
            for (int ia1 = s.iaq1; ia1 <= s.iaq2; ++ia1) {
                for (int ik3 = jk3; ik3 <= nkq; ++ik3) {
                    for (int ia3 = 1; ia3 <= naq; ++ia3) {
                        if (ik1 == ik3 && ia1 == ia3) {
                            continue;
                        }
                        const XnlLocus l = xnl_locus(v, ik1, ia1, ik3, ia3);
                        const std::array<int, 4>& b = bounds[static_cast<std::size_t>(l.locus)];
                        if (b[0] > b[2]) {
                            continue;
                        }
                        // Each transformed direction moves with one of the
                        // reference's, one way, so its least is at an end.
                        int low2 = 0;
                        int low4 = 0;
                        int high2 = 0;
                        int high4 = 0;
                        xnl_directions(v, l, b[0], b[1], low2, low4);
                        xnl_directions(v, l, b[2], b[3], high2, high4);
                        if (std::min(low2, high2) < 1 - naq || std::min(low4, high4) < 1 - naq) {
                            return refused("a locus of the grid file " +
                                           class_files[static_cast<std::size_t>(klass - 1)] +
                                           " that leaves the circle of directions");
                        }
                    }
                }
            }
        }
    }
    return {};
}

}  // namespace barracuda::swan
