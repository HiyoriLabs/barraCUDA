// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The host's part of the exact quadruplets on a device (xnl_tables.hpp), for
// the CUDA backend's hooks around XNL_INIT: which sweeps may call
// SWINTFXNL; the names of the grid files, against Q_CTRGRID's at every 5 cm
// of depth; the admission before XNL_INIT, with the grid files it reads
// checked before it opens them; and the tables after it, against the
// arrays that Q_CTRGRID reads, with each refusal and the files a refusal
// leaves.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_tables.hpp"
#include "physics/xnl_test.hpp"
#include "solver/init_constants.hpp"
#include "solver/source.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern float __m_xnldata_MOD_q_depth;
extern char __m_xnldata_MOD_bqname[13];
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;

// Runs body in an empty directory of the test's own, which it then removes.
void in_directory(const std::function<void()>& body) {
    const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const fs::path start = fs::current_path();
    const fs::path dir =
        start / "xnl_tables_test" / (std::string(test->test_suite_name()) + "." + test->name());
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);
    body();
    fs::current_path(start);
    fs::remove_all(dir);
}

std::string file_bytes(const std::string& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Where the data of each record of a sequential unformatted file start, and
// their lengths.
std::vector<std::pair<std::size_t, std::size_t>> records_of(const std::string& file) {
    std::vector<std::pair<std::size_t, std::size_t>> records;
    const std::string bytes = file_bytes(file);
    for (std::size_t at = 0; at + 4 <= bytes.size();) {
        std::uint32_t length = 0;
        std::memcpy(&length, bytes.data() + at, sizeof length);
        records.emplace_back(at + 4, length);
        at += static_cast<std::size_t>(length) + 8;
    }
    return records;
}

template <typename T>
T peek(const std::string& file, std::size_t offset) {
    const std::string bytes = file_bytes(file);
    T value{};
    std::memcpy(&value, bytes.data() + offset, sizeof value);
    return value;
}

template <typename T>
void poke(const std::string& file, std::size_t offset, T value) {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(reinterpret_cast<const char*>(&value), sizeof value);  // NOLINT
}

// Writes record (from 1) of file as two subrecords, the first of first
// bytes, as gfortran writes a record too long for one: the first's leading
// marker and the second's trailing marker negative.
void split_record(const std::string& file, std::size_t record, std::size_t first) {
    const auto [at, length] = records_of(file)[record - 1];
    const auto marker = [](std::size_t size, bool negative) {
        const auto value = static_cast<std::int32_t>(size);
        const std::int32_t written = negative ? -value : value;
        std::string text(sizeof written, '\0');
        std::memcpy(text.data(), &written, sizeof written);
        return text;
    };
    std::string bytes = file_bytes(file);
    const std::string split = marker(first, true) + bytes.substr(at, first) + marker(first, false) +
                              marker(length - first, false) +
                              bytes.substr(at + first, length - first) +
                              marker(length - first, true);
    bytes.replace(at - 4, length + 8, split);
    std::ofstream(file, std::ios::binary) << bytes;
}

// The records of a BQF file, from 1: the header, NAZ and NKZ, Z_SIG, Z_AD,
// IQ_GEOM..., the depth, QUAD_NLOC, QUAD_IK2, QUAD_IA2, ..., QUAD_W1K2, ...,
// QUAD_ZZ, ...
constexpr std::size_t kHeaderRecord = 1;
constexpr std::size_t kNazRecord = 2;
constexpr std::size_t kDepthRecord = 6;
constexpr std::size_t kNlocRecord = 7;
constexpr std::size_t kIa2Record = 9;
constexpr std::size_t kW1k2Record = 12;
constexpr std::size_t kZzRecord = 20;

// The element of the first point of the first locus with points, in a BQF
// file's records of the locus points.
std::size_t first_point(const std::string& file) {
    const auto records = records_of(file);
    const auto [nloc, loci] = records[kNlocRecord - 1];
    for (std::size_t l = 0; l < loci / 4; ++l) {
        if (peek<std::int32_t>(file, nloc + (4 * l)) > 0) {
            return l;
        }
    }
    return 0;
}

// The element just beyond the last point of the first locus with points but
// fewer than the records hold, in a BQF file's records of the locus points.
std::size_t beyond_last_point(const std::string& file) {
    const auto records = records_of(file);
    const auto [nloc, bytes] = records[kNlocRecord - 1];
    const std::size_t loci = bytes / 4;
    const std::size_t klocus = records[kW1k2Record - 1].second / bytes;
    for (std::size_t l = 0; l < loci; ++l) {
        const auto n = peek<std::int32_t>(file, nloc + (4 * l));
        if (n > 0 && static_cast<std::size_t>(n) < klocus) {
            return l + (static_cast<std::size_t>(n) * loci);
        }
    }
    ADD_FAILURE() << file << " has no locus with fewer than " << klocus << " points";
    return 0;
}

TEST(XnlPossibleCaller, NeedsXnlAnIterationAndAWetPoint) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.iquad = 53;
    c3.itermx = 2;
    c3.depmin = 0.05F;
    c3.iwind = 3;
    const std::vector<float> wet = {-1.F, 0.05F, 3.F};
    const std::vector<float> dry = {-1.F, 0.05F};
    EXPECT_TRUE(xnl_possible_caller(m, wet.data(), 3));
    EXPECT_FALSE(xnl_possible_caller(m, dry.data(), 2));
    EXPECT_FALSE(xnl_possible_caller(m, wet.data(), 0));
    // SWOMPU computes at a depth that is not at most DEPMIN.
    const std::vector<float> nan = {std::numeric_limits<float>::quiet_NaN()};
    EXPECT_TRUE(xnl_possible_caller(m, nan.data(), 1));
    // A GEN2 first guess has XNL off in the first iteration.
    c3.itermx = 1;
    EXPECT_FALSE(xnl_possible_caller(m, wet.data(), 3));
    m.swcomm2.icond = 4;
    EXPECT_TRUE(xnl_possible_caller(m, wet.data(), 3));
    c3.itermx = 0;
    EXPECT_FALSE(xnl_possible_caller(m, wet.data(), 3));
    c3.itermx = 2;
    c3.iquad = 2;
    EXPECT_FALSE(xnl_possible_caller(m, wet.data(), 3));
}

// Q_CTRGRID on both sides, and the port's name of the grid file, at each
// depth; with output, each side's xnl4v5.prt has Q_CTRGRID's IDEP, which
// makes S_DEPTH, REAL(IDEP)*Q_DSTEP.
void expect_names(const std::string& name, const std::vector<float>& depths, int iq_prt) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    std::vector<std::string> port;
    std::vector<std::string> names;
    std::vector<std::string> reference;
    test::Case c;
    c.open_units = true;
    c.setup = [&] {
        model::Modules m = test::prepared(g, 3, 1.F);
        m.m_xnldata.iq_prt = iq_prt;
        return m;
    };
    c.reference = [&] {
        const int itask = 1;
        for (const float depth : depths) {
            __m_xnldata_MOD_q_depth = depth;
            int igrid = 0;
            __m_xnldata_MOD_q_ctrgrid(&itask, &igrid);
            reference.emplace_back(__m_xnldata_MOD_bqname, sizeof __m_xnldata_MOD_bqname);
        }
    };
    c.port = [&](model::Modules& m, fortran::Io& io) {
        auto& x = m.m_xnldata;
        for (const float depth : depths) {
            x.q_depth = depth;
            int igrid = 0;
            q_ctrgrid(m, io, 1, igrid);
            port.emplace_back(x.bqname.view());
            names.emplace_back(xnl_bqf_name(x.iq_disp, depth, x.q_dstep, x.q_maxdepth).name.view());
        }
    };
    c.outputs = [&] {
        std::string report;
        for (std::size_t i = 0; i < depths.size(); ++i) {
            if (names[i] != reference[i] || port[i] != reference[i]) {
                report += "depth " + std::to_string(depths[i]) + ": " + names[i] + ", " + port[i] +
                          " and " + reference[i] + "\n";
                break;
            }
        }
        return report;
    };
    EXPECT_EQ(test::compare(name, c), "") << name;
}

TEST(XnlBqfName, MatchesQCtrgridEvery5cm) {
    // Below 2000 m, the name holds IDEP; above, every file is quad20000.bqf.
    std::vector<float> depths;
    for (int i = 0; i <= 40020; ++i) {
        depths.push_back(static_cast<float>(i) * 0.05F);
    }
    depths.push_back(1999.96F);
    depths.push_back(2000.06F);
    expect_names("names", depths, 0);
    expect_names("depths beyond 2000 m",
                 {0.01F, 0.04F, 0.15F, 1999.94F, 1999.96F, 2000.F, 2000.04F, 2000.05F, 2000.06F,
                  2000.1F, 2000.14F, 2500.F, 9999.96F, 10000.06F},
                 2);
}

// The defaults of the computation of a grid and an IQUAD, as SWCOMP has
// them when it calls XNL_INIT.
model::Modules swan_state(const test::XnlGrid& g, int iquad) {
    model::Modules m{};
    test::set_constants(m);
    test::computation(m, g, iquad);
    return m;
}

// The grid files of a run of XNL_INIT, made in the working directory.
void make_grids(const test::XnlGrid& g, int iquad, const std::vector<float>& depths) {
    (void)test::initialised(g, iquad, depths);
    fs::remove("xnl4v5.log");
    fs::remove("xnl4v5.prt");
}

TEST(XnlAdmission, TakesTheGridFilesThatXnlInitReadsOrMakes) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        const model::Modules m = swan_state(g, 3);
        const std::vector<float> depths = {3.F, 6.F, 10.F, -1.F};
        fortran::Io io;
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 4, true), "");
        // Its own grid files, a file of another grid, which it makes again,
        // and one whose header it can't read.
        make_grids(g, 3, {3.F, 6.F});
        make_grids(test::xnl_grid(start, 7, 8, 0.05F, 0.5F), 3, {10.F});
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 4, true), "");
        {
            std::ofstream("quad00100.bqf", std::ios::binary)
                << std::string("\x05\0\0\0abcde\x05\0\0\0", 13);
        }
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 4, true), "");
        // Deep water's file.
        make_grids(g, 1, {50.F});
        const model::Modules deep = swan_state(g, 1);
        EXPECT_EQ(xnl_admission(deep, io, depths.data(), 4, true), "");
        EXPECT_FALSE(io.inquire_file("xnl4v5.log").exist);
    });
}

TEST(XnlAdmission, RefusesASettingsFile) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        const std::vector<float> depths = {3.F};
        {
            std::ofstream("xnl4v5.cfg") << "PRINT 0\n";
        }
        fortran::Io io;
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, depths.data(), 1, false),
                  "the exact quadruplets with the settings of xnl4v5.cfg");
    });
}

// A grid file that XNL_INIT would read, as its header is its own, but that
// doesn't hold what it then reads unchecked: refused before XNL_INIT opens
// it, which the admission leaves as it was.
TEST(XnlAdmission, RefusesMalformedGridFilesBeforeXnlInit) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    const std::vector<float> depths = {3.F, 6.F};
    const std::string file = "quad00060.bqf";
    const std::vector<std::pair<std::string, std::function<void()>>> edits = {
        {"it has 9 directions and 6 wave numbers, not 8 and 6",
         [&] { poke<std::int32_t>(file, records_of(file)[kNazRecord - 1].first, 9); }},
        {"a record of its weights doesn't hold MKQ*MAQ*KLOCUS reals",
         [&] {
             // The record of QUAD_W1K2 a real shorter.
             const auto [at, length] = records_of(file)[kW1k2Record - 1];
             const auto shorter = static_cast<std::uint32_t>(length - 4);
             std::string bytes = file_bytes(file);
             bytes.erase(at + length - 4, 4);
             std::memcpy(bytes.data() + at - 4, &shorter, 4);
             std::memcpy(bytes.data() + at + shorter, &shorter, 4);
             std::ofstream(file, std::ios::binary) << bytes;
         }},
        {"its record of the depth is not one real",
         [&] { fs::resize_file(file, records_of(file)[kDepthRecord - 1].first); }},
        {"a direction index 17 not in -8 to 8",
         [&] {
             const std::size_t at = records_of(file)[kIa2Record - 1].first;
             poke<std::int32_t>(file, at + (4 * first_point(file)), 17);
         }},
        {"a locus of 31 points, not -1 to 30",
         [&] {
             const std::size_t at = records_of(file)[kNlocRecord - 1].first;
             poke<std::int32_t>(file, at + (4 * first_point(file)), 31);
         }},
        // XNL_INIT's READ would join the header's subrecords, and read on.
        {"it continues a record in subrecords", [&] { split_record(file, kHeaderRecord, 10); }},
        {"it continues a record in subrecords", [&] { split_record(file, kNazRecord, 4); }},
    };
    for (const auto& edit : edits) {
        const std::string& why = edit.first;
        in_directory([&] {
            make_grids(g, 3, depths);
            edit.second();
            const std::string before = file_bytes(file);
            fortran::Io io;
            EXPECT_EQ(xnl_admission(swan_state(g, 3), io, depths.data(), 2, true),
                      std::format("the exact quadruplets with the grid file {}, which XNL_INIT "
                                  "would read: {}",
                                  file, why));
            EXPECT_EQ(file_bytes(file), before) << why;
            EXPECT_FALSE(io.inquire_file("xnl4v5.log").exist) << why;
        });
    }
}

// 1999.96 m and 2000.06 m both have quad20000.bqf, for 2000.0 and 2000.1 m.
TEST(XnlAdmission, RefusesTwoDepthsOfOneGridFileIfASweepMayReadIt) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        const std::vector<float> depths = {3.F, 1999.96F, 2000.06F};
        fortran::Io io;
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, depths.data(), 3, true),
                  "the exact quadruplets with depths of 2000.00 and 2000.10 m, which share the "
                  "grid file quad20000.bqf");
        const std::vector<float> infinite = {3.F, std::numeric_limits<float>::infinity()};
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, infinite.data(), 2, false),
                  "the exact quadruplets with a depth that is not finite");
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, depths.data(), 3, false), "");
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, depths.data(), 2, true), "");
    });
}

// So many frequencies, or with QUAD 53 so deep a point, that XNL_INIT's
// integers overflow, as the admission's would first: MKQ's NKQ*(NKQ+1) from
// 46341 frequencies on, and the code INT(Q_DEPTH/Q_DSTEP+0.5) of a grid
// file's name from about 2.15e8 m.
TEST(XnlAdmission, RefusesWhatOverflowsXnlInitsIntegers) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        fortran::Io io;
        const std::vector<float> depths = {3.F};
        model::Modules m = swan_state(g, 3);
        m.swcomm3.msc = 46341;
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 1, true),
                  "the exact quadruplets on 46341 frequencies, where NKQ*(NKQ+1) overflows an "
                  "integer");
        m.swcomm3.msc = 46340;
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 1, true), "");
        const std::vector<float> deep = {3.F, 3.E8F};
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, deep.data(), 2, true),
                  "the exact quadruplets with a depth of 300000000.00 m, whose code for its grid "
                  "file overflows an integer");
        const std::vector<float> deepest = {3.F, 2.E8F};
        EXPECT_EQ(xnl_admission(swan_state(g, 3), io, deepest.data(), 2, true), "");
        // QUAD 51 names no file by its depth.
        EXPECT_EQ(xnl_admission(swan_state(g, 1), io, deep.data(), 2, true), "");
        EXPECT_FALSE(io.inquire_file("xnl4v5.log").exist);
    });
}

// One grid of the tables, as Q_CTRGRID reads or keeps it: QUAD_NLOC and
// the fifteen arrays of the points.
struct ReadGrid {
    std::vector<std::int32_t> nloc;
    std::vector<std::vector<std::int32_t>> ints;
    std::vector<std::vector<float>> reals;
};

ReadGrid read_grid(const model::MXnldata& x) {
    ReadGrid r;
    r.nloc.assign(x.quad_nloc.data(), x.quad_nloc.data() + x.quad_nloc.size());
    for (const auto* a : {&x.quad_ik2, &x.quad_ia2, &x.quad_ik4, &x.quad_ia4}) {
        r.ints.emplace_back(a->data(), a->data() + a->size());
    }
    for (const auto* a :
         {&x.quad_w1k2, &x.quad_w2k2, &x.quad_w3k2, &x.quad_w4k2, &x.quad_w1k4, &x.quad_w2k4,
          &x.quad_w3k4, &x.quad_w4k4, &x.quad_zz, &x.quad_t2, &x.quad_t4}) {
        r.reals.emplace_back(a->data(), a->data() + a->size());
    }
    return r;
}

// What differs between the tables' class klass and the grid Q_CTRGRID read.
std::string table_differences(const XnlTables& t, int klass, const ReadGrid& r) {
    const model::XnlView v = t.view();
    const auto loci = static_cast<std::size_t>(t.loci);
    for (std::size_t l = 0; l < loci; ++l) {
        const std::uint32_t first = v.offsets(static_cast<fortran::Index>(l), klass);
        const std::uint32_t last = v.offsets(static_cast<fortran::Index>(l) + 1, klass);
        const auto n = static_cast<std::uint32_t>(std::max(r.nloc[l], 0));
        if (last - first != n) {
            return "class " + std::to_string(klass) + ", locus " + std::to_string(l) + ": " +
                   std::to_string(last - first) + " points, not " + std::to_string(n) + "\n";
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t at = l + (i * loci);
            const model::XnlLocusRecord& p = v.records(first + i);
            const std::vector<std::int32_t> ints = {p.ik2, p.ia2, p.ik4, p.ia4};
            const std::vector<float> reals = {p.w1k2, p.w2k2, p.w3k2, p.w4k2, p.w1k4, p.w2k4,
                                              p.w3k4, p.w4k4, p.zz,   p.t2,   p.t4};
            for (std::size_t k = 0; k < ints.size(); ++k) {
                if (ints[k] != r.ints[k][at]) {
                    return "class " + std::to_string(klass) + ", locus " + std::to_string(l) +
                           ", point " + std::to_string(i) + ": index " + std::to_string(k) + "\n";
                }
            }
            for (std::size_t k = 0; k < reals.size(); ++k) {
                if (std::bit_cast<std::uint32_t>(reals[k]) !=
                    std::bit_cast<std::uint32_t>(r.reals[k][at])) {
                    return "class " + std::to_string(klass) + ", locus " + std::to_string(l) +
                           ", point " + std::to_string(i) + ": real " + std::to_string(k) + "\n";
                }
            }
        }
    }
    return {};
}

// The tables of the grids of deep water, and of four depths, three of them
// wet, against the arrays that the reference's Q_CTRGRID reads from the grid
// files or keeps in memory; the port's Q_CTRGRID reads them too, so that the
// module states agree.
TEST(XnlTables, MatchTheArraysQCtrgridReads) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 7, 10, 0.05F, 0.5F);
    for (const int iquad : {1, 3}) {
        const std::vector<float> depths =
            iquad == 1 ? std::vector<float>{40.F, 60.F} : std::vector<float>{3.F, 6.F, 10.F, -1.F};
        const std::vector<float> classes =
            iquad == 1 ? std::vector<float>{2000.F} : std::vector<float>{3.F, 6.F, 10.F};
        XnlTables tables;
        std::string refused = "not run";
        std::vector<ReadGrid> read;
        test::Case c;
        c.open_units = true;
        c.setup = [&] {
            model::Modules m = test::initialised(g, iquad, depths);
            test::computation(m, g, iquad);
            fs::remove("xnl4v5.log");
            fs::remove("xnl4v5.prt");
            test::copy_to_sides();
            return m;
        };
        c.reference = [&] {
            const int itask = 2;
            for (const float depth : classes) {
                __m_xnldata_MOD_q_depth = depth;
                int igrid = 0;
                __m_xnldata_MOD_q_ctrgrid(&itask, &igrid);
                model::Modules after{};
                differential::load(after);
                read.push_back(read_grid(after.m_xnldata));
            }
        };
        c.port = [&](model::Modules& m, fortran::Io& io) {
            refused =
                xnl_tables(m, io, 0, depths.data(), static_cast<int>(depths.size()), true, tables);
            for (const float depth : classes) {
                m.m_xnldata.q_depth = depth;
                int igrid = 0;
                q_ctrgrid(m, io, 2, igrid);
            }
        };
        // Each wet point has the class and the spectral grid of its depth.
        const std::vector<int> points =
            iquad == 1 ? std::vector<int>{0, 1, 1} : std::vector<int>{0, 1, 2, 3, 0};
        c.outputs = [&] {
            std::string report = refused;
            if (tables.classes != static_cast<int>(classes.size()) ||
                tables.class_of_point != points || tables.grid_of_point != points) {
                report += "classes or grids of the points differ\n";
            }
            for (std::size_t k = 0; k < read.size() && report.empty(); ++k) {
                report += table_differences(tables, static_cast<int>(k) + 1, read[k]);
            }
            return report;
        };
        EXPECT_EQ(test::compare("IQUAD " + std::to_string(iquad), c), "");
    }
}

TEST(XnlTables, LeaveTheModuleStateAsTheyFoundIt) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        // 3.02 m has the grid file of 3 m, but a spectral grid of its own.
        const std::vector<float> depths = {3.F, 6.F, 3.02F};
        model::Modules m = test::initialised(g, 3, depths);
        test::computation(m, g, 3);
        const model::Modules before = m;
        fortran::Io io;
        XnlTables tables;
        EXPECT_EQ(xnl_tables(m, io, 0, depths.data(), 3, true, tables), "");
        EXPECT_TRUE(differential::differences(m, before).empty());
        // Three spectral grids, of the points' depths, for two classes.
        EXPECT_EQ(tables.grids, 3);
        EXPECT_EQ(tables.classes, 2);
        EXPECT_EQ(tables.grid.size(), 3U * 6U * 3U);
        // Without a caller, no tables.
        EXPECT_EQ(xnl_tables(m, io, 0, depths.data(), 3, false, tables), "");
        EXPECT_EQ(tables.classes, 0);
    });
}

struct Refusal {
    std::string name;
    int iquad = 3;
    // XNL_INIT's depths, and the tables', if others.
    std::vector<float> depths{3.F, 6.F};
    std::vector<float> table_depths{};
    float fhigh = 0.5F;
    // Changes the state or the files after XNL_INIT.
    std::function<void(model::Modules&)> change = [](model::Modules&) {};
    int ierror = 0;
    std::string why;
};

// Each reason why the tables refuse a computation after XNL_INIT.
TEST(XnlTables, RefuseWhatADeviceCannotRun) {
    // A point of quad00030.bqf's grid in memory, 3 m being the last depth.
    const auto first_point_ia2 = [](model::Modules& m) -> int& {
        auto& x = m.m_xnldata;
        const auto loci = x.quad_nloc.size();
        for (fortran::Index l = 0; l < loci; ++l) {
            if (x.quad_nloc.data()[l] > 0) {
                return x.quad_ia2.data()[l];
            }
        }
        return x.quad_ia2.data()[0];
    };
    const std::vector<Refusal> refusals = {
        {.name = "an error", .ierror = 7, .why = "XNL_INIT returned the error 7"},
        {.name = "errors",
         .change = [](model::Modules& m) { m.m_xnldata.iq_err = 2; },
         .why = "XNL_INIT met 2 errors"},
        {.name = "a setting",
         .change = [](model::Modules& m) { m.m_xnldata.iq_prt = 1; },
         .why = "XNL_INIT's IQ_PRT is not that of Q_SETCONFIG's defaults"},
        {.name = "no frequency before the tail",
         .fhigh = 0.06F,
         .why = "no frequency below the start of the parametric tail"},
        {.name = "a missing file",
         .change = [](model::Modules&) { fs::remove("quad00030.bqf"); },
         .why = "the grid file quad00030.bqf is missing"},
        {.name = "another header",
         .change = [](model::Modules&) { poke<char>("quad00030.bqf", 4, '1'); },
         .why = "the grid file quad00030.bqf has another header"},
        {.name = "a malformed file",
         .change =
             [](model::Modules&) {
                 const std::string file = "quad00030.bqf";
                 fs::resize_file(file, records_of(file)[kDepthRecord - 1].first);
             },
         .why = "the grid file quad00030.bqf is malformed: its record of the depth is not one "
                "real"},
        {.name = "another depth",
         .change =
             [](model::Modules&) {
                 const std::string file = "quad00030.bqf";
                 poke<float>(file, records_of(file)[kDepthRecord - 1].first, 3.1F);
             },
         .why = "SWAN's sweep would make the grid file quad00030.bqf again"},
        {.name = "another grid in memory",
         .depths = {6.F, 3.F},
         .change = [&](model::Modules& m) { first_point_ia2(m) += 1; },
         .why = "the grid in memory differs from the grid file quad00030.bqf"},
        {.name = "a locus off the circle",
         .depths = {6.F, 3.F},
         .change =
             [&](model::Modules& m) {
                 first_point_ia2(m) = -8;
                 const std::string file = "quad00030.bqf";
                 poke<std::int32_t>(
                     file, records_of(file)[kIa2Record - 1].first + (4 * first_point(file)), -8);
             },
         .why = "a locus of the grid file quad00030.bqf that leaves the circle of directions"},
        {.name = "no grid in memory",
         .iquad = 1,
         .change = [](model::Modules& m) { m.m_xnldata.lastquadfile = "quad?????.bqf"; },
         .why = "XNL_INIT left no grid of quad99999.bqf in memory"},
        {.name = "two depths of one file",
         .depths = {1999.96F, 2000.06F},
         .why = "two depths share the grid file quad20000.bqf"},
        {.name = "a depth not finite",
         .depths = {3.F},
         .table_depths = {3.F, std::numeric_limits<float>::infinity()},
         .why = "a depth that is not finite"},
    };
    for (const Refusal& r : refusals) {
        in_directory([&] {
            model::Modules start{};
            test::set_constants(start);
            const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, r.fhigh);
            model::Modules m = test::initialised(g, r.iquad, r.depths);
            test::computation(m, g, r.iquad);
            r.change(m);
            fortran::Io io;
            XnlTables tables;
            const std::vector<float>& depths = r.table_depths.empty() ? r.depths : r.table_depths;
            const std::string refused = xnl_tables(m, io, r.ierror, depths.data(),
                                                   static_cast<int>(depths.size()), true, tables);
            EXPECT_EQ(refused.substr(0, refused.find(". XNL_INIT has run")),
                      "the exact quadruplets: " + r.why)
                << r.name;
        });
    }
}

// A grid file that XNL_INIT reads, warm, with a NaN of a payload of its own
// in QUAD_ZZ at a point of a locus: T13 would carry it into NaNs whose bits a
// device doesn't reproduce, so the tables refuse it, from memory with QUAD
// 51 and from the file with 53; but not beyond the locus's NLOC points,
// which nothing reads. The admission reads no coefficients.
TEST(XnlTables, RefuseANonFiniteCoefficientOfAWarmGrid) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    const float nan = std::bit_cast<float>(0x7fc0beefU);
    for (const int iquad : {1, 3}) {
        const std::vector<float> depths =
            iquad == 1 ? std::vector<float>{50.F} : std::vector<float>{3.F, 6.F};
        const auto n = static_cast<int>(depths.size());
        const std::string file = iquad == 1 ? "quad99999.bqf" : "quad00030.bqf";
        for (const bool read : {true, false}) {
            in_directory([&] {
                make_grids(g, iquad, depths);
                const std::size_t point = read ? first_point(file) : beyond_last_point(file);
                poke<float>(file, records_of(file)[kZzRecord - 1].first + (4 * point), nan);
                fortran::Io io;
                EXPECT_EQ(xnl_admission(swan_state(g, iquad), io, depths.data(), n, true), "");
                model::Modules m = test::initialised(g, iquad, depths);
                test::computation(m, g, iquad);
                XnlTables tables;
                const std::string refused = xnl_tables(m, io, 0, depths.data(), n, true, tables);
                EXPECT_EQ(refused.substr(0, refused.find(". XNL_INIT has run")),
                          read ? "the exact quadruplets: the grid of " + file +
                                     " has a point of a locus whose QUAD_ZZ is not finite"
                               : "")
                    << "IQUAD " << iquad;
            });
        }
    }
}

// A depth below Q_MINDEPTH, where SWAN's XNL_MAIN writes a warning: deep
// water's 2000 m with DEPMIN 2500 m.
TEST(XnlTables, RefuseDeepWaterBelowTheMinimumDepth) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
        model::Modules m{};
        test::set_constants(m);
        m.swcomm3.depmin = 2500.F;
        init_constants(m);
        test::computation(m, g, 1);
        fortran::Io io;
        const std::vector<float> depths = {3000.F};
        int ierror = 0;
        xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, -4.F, m.swcomm3.grav,
                 depths.data(), 1, 1, 3, 1, ierror);
        XnlTables tables;
        const std::string refused = xnl_tables(m, io, ierror, depths.data(), 1, true, tables);
        EXPECT_EQ(refused.substr(0, refused.find(". XNL_INIT has run")),
                  "the exact quadruplets: a depth below Q_MINDEPTH, where SWAN writes a warning");
    });
}

// A refusal after XNL_INIT names what it left: its log and print files and
// the grid files of the depths, but not the error file of an earlier run,
// which it deleted, nor its test files, which it removes again.
TEST(XnlTables, NameTheFilesXnlInitLeft) {
    in_directory([] {
        model::Modules start{};
        test::set_constants(start);
        // No frequency below three quarters of the highest.
        const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.06F);
        const std::vector<float> depths = {3.F, 6.F, 3.F};
        {
            std::ofstream("xnl4v5.err") << "an earlier run's\n";
        }
        model::Modules m = swan_state(g, 3);
        fortran::Io io;
        EXPECT_EQ(xnl_admission(m, io, depths.data(), 3, true), "");
        int ierror = 0;
        xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, -4.F, m.swcomm3.grav,
                 depths.data(), 3, 3, 3, 1, ierror);
        XnlTables tables;
        EXPECT_EQ(xnl_tables(m, io, ierror, depths.data(), 3, true, tables),
                  "the exact quadruplets: no frequency below the start of the parametric tail. "
                  "XNL_INIT has run already: it deleted any earlier xnl4v5.err and left "
                  "xnl4v5.log, xnl4v5.prt, quad00030.bqf and quad00060.bqf in the working "
                  "directory");
        std::vector<std::string> left;
        for (const auto& entry : fs::directory_iterator(".")) {
            left.push_back(entry.path().filename().string());
        }
        std::sort(left.begin(), left.end());
        EXPECT_EQ(left, (std::vector<std::string>{"quad00030.bqf", "quad00060.bqf", "xnl4v5.log",
                                                  "xnl4v5.prt"}));
    });
}

}  // namespace
}  // namespace barracuda::swan
