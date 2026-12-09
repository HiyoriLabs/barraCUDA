// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// QCSOURCE, the quasi-coherent model's source terms, on a device against the
// same on the host (physics/qcsource.hpp), at points of QC scattering: by depth
// (IQCM 1) with and without a current and a varying water level, by current
// alone (IQCM 2), with GEN4 (without breaking), each PROPSL, the full circle
// and a sector, at a dry point, with coherent regions and wave number grids of
// more points than a warp has lanes, with two wave numbers in x, the fewest
// admitted, and at a point of a later sweep, which only adds the scattering
// stored at the point. The transforms SIGFT, CGFT, UXFT and UYFT, the
// scattering MEMQCM, and IMATRA and IMATDA must have the same bits. The
// device's work arrays start as NaNs, which a value read before it was
// written would carry into them, as each warp's arrays hold whatever its last
// point left. The inputs make no NaN: a device makes NaNs of another sign than
// the host's.
//
// Also SVALQI's and STPNOW's trace, which counts their entries through either
// overload as one, as SWAN's SAVE count is one. Their Sweep overloads exist
// only where CUDA compiles, as here (model/sweep.hpp).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/cuda/scratch.hpp"
#include "backend/cuda/sweep_arrays.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "grid/svalqi.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/qc_point.hpp"
#include "physics/qcsource.hpp"

namespace barracuda {
namespace {

template <typename N>
std::size_t extent(N n) {
    return static_cast<std::size_t>(n);
}

// n elements on the device, a copy of host's.
template <typename T>
class Device {
public:
    explicit Device(const std::vector<T>& host) : n_(host.size()) {
        if (n_ > 0) {
            EXPECT_EQ(cudaMalloc(&data_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(data_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
    }
    Device(const T* host, std::size_t n) : Device(std::vector<T>(host, host + n)) {}
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    ~Device() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }

    [[nodiscard]] T* get() const { return data_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(n_);
        if (n_ > 0) {
            EXPECT_EQ(cudaMemcpy(host.data(), data_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t n_;
};

// A view on the device of a copy of a host array.
fortran::ArrayView<float, 1> device_view(fortran::Array<float, 1>& host,
                                         const Device<float>& copy) {
    const fortran::ArrayView<float, 1> view = host.view();
    return {copy.get(), {fortran::Bounds(view.lbound(0), view.ubound(0))}};
}

// m's sweep state on the device, as the CUDA backend gives a warp its own.
class DeviceSweep {
public:
    explicit DeviceSweep(model::Modules& m) {
        model::Sweep s;
        model::load(s, m);
        s.host = nullptr;
        EXPECT_EQ(cudaMalloc(&data_, sizeof s), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(data_, &s, sizeof s, cudaMemcpyHostToDevice), cudaSuccess);
    }
    DeviceSweep(const DeviceSweep&) = delete;
    DeviceSweep& operator=(const DeviceSweep&) = delete;
    DeviceSweep(DeviceSweep&&) = delete;
    DeviceSweep& operator=(DeviceSweep&&) = delete;
    ~DeviceSweep() { (void)cudaFree(data_); }

    [[nodiscard]] model::Sweep* get() const { return data_; }

private:
    model::Sweep* data_ = nullptr;
};

// The arrays QCSOURCE writes.
struct Outputs {
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> sigft;
    std::vector<float> cgft;
    std::vector<std::complex<float>> uxft;
    std::vector<std::complex<float>> uyft;
    std::vector<float> memqcm;
};

// QCSOURCE's arguments on the device but the quasi-coherent model's arrays,
// which it takes from model::qc_work.
struct Args {
    float* imatra;
    float* imatda;
    int iter;
    const float* ac2;
    const float* dep2;
    const float* ux2;
    const float* uy2;
    int swpdir;
    int ix;
    int iy;
    const float* rdx;
    const float* rdy;
    const float* kwave;
    const float* cgo;
    float* coefficients;
    const float* spcsig;
    const float* spcdir;
    const int* idcmin;
    const int* idcmax;
    int isstop;
    const float* ecos;
    const float* esin;
    float etot;
    float hm;
    float qb;
    float smebrk;
    float kteta;
    float kmespc;
};

// QCSOURCE on the device as SWOMPU calls it there, with null pointers for the
// arrays it takes from model::qc_work, and with the processes' coefficients,
// which a device doesn't record, all at one address.
__global__ void run_qcsource(model::Sweep* m, fortran::Io* io, Args a) {
    swan::qcsource(*m, *io, a.imatra, a.imatda, a.iter, a.ac2, a.dep2, a.ux2, a.uy2, a.swpdir, a.ix,
                   a.iy, a.rdx, a.rdy, a.kwave, a.cgo, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr, nullptr, nullptr, a.coefficients, a.coefficients, a.coefficients,
                   a.coefficients, a.coefficients, a.coefficients, a.spcsig, a.spcdir, a.idcmin,
                   a.idcmax, a.isstop, a.ecos, a.esin, a.etot, a.hm, a.qb, a.smebrk, a.kteta,
                   a.kmespc, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr);
}

// The inputs every run starts from, and where SWQCDFT and SWQCUFT don't write
// SIGFT, CGFT, UXFT and UYFT, SWCOMP's zeros.
Outputs start(const swan::test::QcPoint& p, const std::vector<float>& memqcm) {
    const auto& c3 = p.m->swcomm3;
    const auto& q = p.m->swanqcm;
    const std::size_t spectrum = extent(c3.mdc) * extent(c3.msc);
    const std::size_t region = extent(q.ncoz) * extent(q.ncoz);
    Outputs o;
    o.imatra.assign(spectrum, 0.5F);
    o.imatda.assign(spectrum, 0.25F);
    o.sigft.assign(region * extent(c3.msc), 0.F);
    o.cgft.assign(region * extent(c3.msc), 0.F);
    o.uxft.assign(region, 0.F);
    o.uyft.assign(region, 0.F);
    o.memqcm = memqcm;
    return o;
}

// QCSOURCE on the host.
Outputs on_host(const swan::test::QcPoint& p, const std::vector<float>& memqcm) {
    model::Modules m = *p.m;
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    const std::size_t spectrum = extent(c3.mdc) * extent(c3.msc);
    const std::size_t region = extent(q.ncoz) * extent(q.ncoz);
    Outputs o = start(p, memqcm);
    std::vector<float> coefficients(spectrum * model::Swcomm3::mdisp, 0.F);
    std::vector<float> plqcs(spectrum, 0.F);
    std::vector<std::complex<double>> cft(region);
    std::vector<double> rft(region);
    std::vector<double> sft(region);
    std::vector<double> wft(extent(q.lenwft));
    std::vector<double> wsave = p.wsave;
    fortran::Io io;
    swan::qcsource(
        m, io, o.imatra.data(), o.imatda.data(), p.iter, p.ac2.data(), p.dep2.data(), p.ux2.data(),
        p.uy2.data(), p.swpdir, p.ix, p.iy, p.rdx.data(), p.rdy.data(), p.waves.kwave.data(),
        p.waves.cgo.data(), o.sigft.data(), o.cgft.data(), o.uxft.data(), o.uyft.data(),
        o.memqcm.data(), nullptr, plqcs.data(), nullptr, coefficients.data(), coefficients.data(),
        coefficients.data(), coefficients.data(), coefficients.data(), coefficients.data(),
        p.grid.spcsig.data(), p.grid.spcdir.data(), p.sweep.idcmin.data(), p.sweep.idcmax.data(),
        p.isstop, p.ecos.data(), p.esin.data(), p.etot, p.hm, p.qb, p.smebrk, p.kteta, p.kmespc,
        cft.data(), rft.data(), sft.data(), wft.data(), wsave.data(), nullptr, nullptr, nullptr);
    return o;
}

// QCSOURCE on a device: a warp of 32 lanes.
Outputs on_device(const swan::test::QcPoint& p, const std::vector<float>& memqcm) {
    model::Modules m = *p.m;
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    const std::size_t spectrum = extent(c3.mdc) * extent(c3.msc);
    const std::size_t region = extent(q.ncoz) * extent(q.ncoz);
    const Outputs in = start(p, memqcm);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const double nand = std::numeric_limits<double>::quiet_NaN();

    // The work arrays the device writes before it reads, as NaNs.
    std::vector<float> sigft = in.sigft;
    std::vector<float> cgft = in.cgft;
    std::vector<std::complex<float>> uxft = in.uxft;
    std::vector<std::complex<float>> uyft = in.uyft;
    if (c3.iqcm == 1) {
        sigft.assign(sigft.size(), nan);
        cgft.assign(cgft.size(), nan);
    }
    if (c3.icur == 1) {
        uxft.assign(uxft.size(), {nan, nan});
        uyft.assign(uyft.size(), {nan, nan});
    }
    const Device<float> d_imatra(in.imatra), d_imatda(in.imatda), d_sigft(sigft), d_cgft(cgft);
    const Device<std::complex<float>> d_uxft(uxft), d_uyft(uyft);
    const Device<float> d_memqcm(in.memqcm);
    const Device<float> d_coefficients(std::vector<float>(spectrum * model::Swcomm3::mdisp, 0.F));
    const Device<std::complex<double>> d_cft(
        std::vector<std::complex<double>>(region, {nand, nand}));
    const Device<double> d_rft(std::vector<double>(region, nand));
    const Device<double> d_sft(std::vector<double>(region, nand));
    const Device<double> d_wft(std::vector<double>(extent(q.lenwft), nand));
    const Device<double> d_wsave(p.wsave);
    const Device<float> d_ac2(p.ac2), d_dep2(p.dep2), d_ux2(p.ux2), d_uy2(p.uy2);
    const Device<float> d_rdx(p.rdx), d_rdy(p.rdy), d_kwave(p.waves.kwave), d_cgo(p.waves.cgo);
    const Device<float> d_spcsig(p.grid.spcsig), d_spcdir(p.grid.spcdir);
    const Device<int> d_idcmin(p.sweep.idcmin), d_idcmax(p.sweep.idcmax);
    const Device<float> d_ecos(p.ecos), d_esin(p.esin);

    // The module arrays the device reads through model::SweepArrays.
    auto& g = m.m_genarr;
    auto& sq = m.swanqcm;
    const Device<float> d_depth(g.depth.data(), extent(g.depth.size()));
    const Device<float> d_wlevl(g.wlevl.data(), extent(g.wlevl.size()));
    const Device<float> d_uxb(g.uxb.data(), extent(g.uxb.size()));
    const Device<float> d_uyb(g.uyb.data(), extent(g.uyb.size()));
    const Device<float> d_xcgrid(g.xcgrid.data(), extent(g.xcgrid.size()));
    const Device<float> d_ycgrid(g.ycgrid.data(), extent(g.ycgrid.size()));
    const Device<float> d_kx(sq.kx.data(), extent(sq.kx.size()));
    const Device<float> d_ky(sq.ky.data(), extent(sq.ky.size()));
    const Device<float> d_xpsc(sq.xpsc.data(), extent(sq.xpsc.size()));
    model::SweepArrays arrays;
    arrays.genarr.spcsig = {d_spcsig.get(), {c3.msc}};
    arrays.genarr.ac2 = {d_ac2.get(), {c3.mdc, c3.msc, c3.mcgrd}};
    arrays.genarr.depth = device_view(g.depth, d_depth);
    arrays.genarr.wlevl = device_view(g.wlevl, d_wlevl);
    arrays.genarr.uxb = device_view(g.uxb, d_uxb);
    arrays.genarr.uyb = device_view(g.uyb, d_uyb);
    arrays.genarr.xcgrid = {d_xcgrid.get(), {c3.mxc, c3.myc}};
    arrays.genarr.ycgrid = {d_ycgrid.get(), {c3.mxc, c3.myc}};
    arrays.qcm.mkxc = sq.mkxc;
    arrays.qcm.mkyc = sq.mkyc;
    arrays.qcm.mxd = sq.mxd;
    arrays.qcm.myd = sq.myd;
    arrays.qcm.ncoz = sq.ncoz;
    arrays.qcm.lensav = sq.lensav;
    arrays.qcm.lenwft = sq.lenwft;
    arrays.qcm.kx = device_view(sq.kx, d_kx);
    arrays.qcm.ky = device_view(sq.ky, d_ky);
    arrays.qcm.xpsc = device_view(sq.xpsc, d_xpsc);
    // The work arrays of block 0's warp.
    model::QcWork& w = arrays.qc_work;
    w.memqcm = d_memqcm.get();
    w.wsave = d_wsave.get();
    w.sigft = d_sigft.get();
    w.cgft = d_cgft.get();
    w.uxft = d_uxft.get();
    w.uyft = d_uyft.get();
    w.cft = d_cft.get();
    w.rft = d_rft.get();
    w.sft = d_sft.get();
    w.wft = d_wft.get();
    backend::cuda::set_sweep_arrays(arrays);

    // The scratch of the warp's Automatic arrays.
    constexpr std::size_t kScratch = std::size_t{1} << 20;
    const Device<std::byte> arena{std::vector<std::byte>(kScratch)};
    const Device<std::size_t> tops{std::vector<std::size_t>(backend::cuda::kScratchTopsPerWarp)};
    backend::cuda::set_scratch(backend::cuda::scratch_arenas(arena.get(), kScratch, 1, tops.get()));

    const DeviceSweep sweep(m);
    fortran::Io io;
    const Args a{.imatra = d_imatra.get(),
                 .imatda = d_imatda.get(),
                 .iter = p.iter,
                 .ac2 = d_ac2.get(),
                 .dep2 = d_dep2.get(),
                 .ux2 = d_ux2.get(),
                 .uy2 = d_uy2.get(),
                 .swpdir = p.swpdir,
                 .ix = p.ix,
                 .iy = p.iy,
                 .rdx = d_rdx.get(),
                 .rdy = d_rdy.get(),
                 .kwave = d_kwave.get(),
                 .cgo = d_cgo.get(),
                 .coefficients = d_coefficients.get(),
                 .spcsig = d_spcsig.get(),
                 .spcdir = d_spcdir.get(),
                 .idcmin = d_idcmin.get(),
                 .idcmax = d_idcmax.get(),
                 .isstop = p.isstop,
                 .ecos = d_ecos.get(),
                 .esin = d_esin.get(),
                 .etot = p.etot,
                 .hm = p.hm,
                 .qb = p.qb,
                 .smebrk = p.smebrk,
                 .kteta = p.kteta,
                 .kmespc = p.kmespc};
    run_qcsource<<<1, 32>>>(sweep.get(), &io, a);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Outputs o;
    o.imatra = d_imatra.download();
    o.imatda = d_imatda.download();
    o.sigft = d_sigft.download();
    o.cgft = d_cgft.download();
    o.uxft = d_uxft.download();
    o.uyft = d_uyft.download();
    o.memqcm = d_memqcm.download();
    return o;
}

// Where name's elements on the device first differ from the host's, bit for
// bit, or nothing.
std::string difference(const char* name, std::span<const float> device,
                       std::span<const float> host) {
    if (device.size() != host.size()) {
        return std::string(name) + ": " + std::to_string(device.size()) + " elements, not " +
               std::to_string(host.size());
    }
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(device[i]) != std::bit_cast<std::uint32_t>(host[i])) {
            return std::string(name) + "[" + std::to_string(i) + "]: device " +
                   std::to_string(device[i]) + ", host " + std::to_string(host[i]);
        }
    }
    return {};
}

std::span<const float> parts(const std::vector<std::complex<float>>& c) {
    return {reinterpret_cast<const float*>(c.data()), 2 * c.size()};
}

// Where the device's outputs differ from the host's: with transforms, SIGFT,
// CGFT, UXFT and UYFT too, which a later sweep leaves as the warp's last point
// did, as it doesn't read them.
std::string differences(const Outputs& device, const Outputs& host, bool transforms) {
    std::string text;
    for (const std::string& found : {difference("IMATRA", device.imatra, host.imatra),
                                     difference("IMATDA", device.imatda, host.imatda),
                                     difference("MEMQCM", device.memqcm, host.memqcm)}) {
        if (!found.empty()) {
            text += found + "\n";
        }
    }
    if (transforms) {
        for (const std::string& found :
             {difference("SIGFT", device.sigft, host.sigft),
              difference("CGFT", device.cgft, host.cgft),
              difference("UXFT", parts(device.uxft), parts(host.uxft)),
              difference("UYFT", parts(device.uyft), parts(host.uyft))}) {
            if (!found.empty()) {
                text += found + "\n";
            }
        }
    }
    return text;
}

bool has_nan(const Outputs& o) {
    const auto nan = [](float x) { return std::isnan(x); };
    return std::ranges::any_of(o.imatra, nan) || std::ranges::any_of(o.imatda, nan) ||
           std::ranges::any_of(o.sigft, nan) || std::ranges::any_of(o.cgft, nan) ||
           std::ranges::any_of(parts(o.uxft), nan) || std::ranges::any_of(parts(o.uyft), nan) ||
           std::ranges::any_of(o.memqcm, nan);
}

TEST(DeviceQcm, QcsourceMatchesHost) {
    const std::array<swan::test::QcScattering, 8> points{{
        {},
        {.current = true,
         .propsl = 1,
         .sector = true,
         .ncoz = 12,
         .mkxc = 25,
         .mkyc = 25,
         .seed = 4192},
        {.iqcm = 2, .current = true, .ncoz = 6, .seed = 4193},
        {.igen = 4, .ncoz = 10, .varwlv = true, .seed = 4194},
        {.current = true, .dry = true, .seed = 4195},
        {.propsl = 1, .ncoz = 34, .mkxc = 7, .mkyc = 41, .varwlv = true, .seed = 4196},
        {.iqcm = 2,
         .current = true,
         .igen = 4,
         .sector = true,
         .ncoz = 16,
         .mkxc = 33,
         .mkyc = 5,
         .seed = 4197},
        {.current = true, .ncoz = 4, .mkxc = 2, .mkyc = 3, .extent = 0.6F, .seed = 4198},
    }};
    for (std::size_t k = 0; k < points.size(); ++k) {
        fortran::Io io;
        swan::test::QcPoint p = swan::test::qc_point(io, points[k]);
        const auto& c3 = p.m->swcomm3;
        const std::vector<float> memqcm(extent(c3.mdc) * extent(c3.msc) * extent(c3.mcgrd), 0.F);
        const Outputs host = on_host(p, memqcm);
        ASSERT_FALSE(has_nan(host)) << "point " << k;
        // The scattering is there to compare, but at the dry point.
        EXPECT_EQ(std::ranges::any_of(host.memqcm, [](float x) { return x != 0.F; }),
                  !points[k].dry)
            << "point " << k;
        EXPECT_EQ(differences(on_device(p, memqcm), host, true), "") << "point " << k;
        // A later sweep at the point adds the scattering stored there.
        p.swpdir = 3;
        EXPECT_EQ(differences(on_device(p, host.memqcm), on_host(p, host.memqcm), false), "")
            << "point " << k << ", sweep 3";
    }
}

// The PRINT unit of a test of the trace: a file in a directory of the test's
// own under the working directory, which the destructor removes.
class TraceUnit {
public:
    TraceUnit(int unit, const std::string& name)
        : unit_(unit),
          dir_(std::filesystem::current_path() / "qcm_test" / name),
          file_((dir_ / "print.txt").string()) {
        std::filesystem::remove_all(dir_);
        std::filesystem::create_directories(dir_);
        EXPECT_EQ(io_.open({.unit = unit_, .file = file_}), 0);
    }
    TraceUnit(const TraceUnit&) = delete;
    TraceUnit& operator=(const TraceUnit&) = delete;
    TraceUnit(TraceUnit&&) = delete;
    TraceUnit& operator=(TraceUnit&&) = delete;
    ~TraceUnit() {
        (void)io_.close(unit_);
        std::filesystem::remove_all(dir_);
    }

    fortran::Io& io() { return io_; }

    // The lines that STRACE has written for routine name.
    int traced(const std::string& name) {
        (void)io_.flush(unit_);
        std::ifstream file(file_, std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        const std::string line = " ++ trace subr: " + name + "\n";
        int n = 0;
        for (std::size_t at = text.find(line); at != std::string::npos;
             at = text.find(line, at + 1)) {
            ++n;
        }
        return n;
    }

private:
    int unit_;
    std::filesystem::path dir_;
    std::string file_;
    fortran::Io io_;
};

// Module state whose TRACE writes each routine's first itrace + 1 entries to
// unit, as STRACE counts them.
std::unique_ptr<model::Modules> tracing(int itrace, int unit) {
    auto m = std::make_unique<model::Modules>();
    auto& o4 = m->ocpcomm4;
    o4.itrace = itrace;
    o4.prtest = unit;
    o4.printf = unit;
    o4.screen = unit;
    m->m_parall.iammaster = true;
    return m;
}

// With ITRACE 3, STRACE writes SVALQI's first four entries, as SWAN does
// from the start of a run: half of the eight calls come through each
// overload.
TEST(Svalqi, TracesBothOverloadsAsOne) {
    constexpr int kPrintUnit = 57;
    TraceUnit print(kPrintUnit, "svalqi_trace");
    const auto m = tracing(3, kPrintUnit);
    constexpr int igrid = 1;
    auto& c2 = m->swcomm2;
    c2.igtype(igrid) = 1;
    c2.mxg(igrid) = 4;
    c2.myg(igrid) = 3;
    c2.dxg(igrid) = 10.F;
    c2.dyg(igrid) = 10.F;
    c2.cospg(igrid) = 1.F;
    c2.excfld(igrid) = -99.F;
    const auto sweep = std::make_unique<model::Sweep>();
    model::load(*sweep, *m);
    const std::vector<float> arrinp = {1.F, 2.F, 3.F, 4.F,  5.F,  6.F,
                                       7.F, 8.F, 9.F, 10.F, 11.F, 12.F};
    const int entries = swan::detail::svalqi_entries();
    swan::detail::svalqi_entries() = 0;
    for (int call = 0; call < 8; ++call) {
        const float xp = 3.F * static_cast<float>(call);
        const float yp = 2.F * static_cast<float>(call);
        if (call % 2 == 0) {
            (void)swan::svalqi(*m, print.io(), xp, yp, igrid, arrinp.data(), 0, 1, 1);
        } else {
            (void)swan::svalqi(*sweep, print.io(), xp, yp, igrid, arrinp.data(), 0, 1, 1);
        }
    }
    swan::detail::svalqi_entries() = entries;
    EXPECT_EQ(print.traced("SVALQI"), 4);
}

// With ITRACE 2, STRACE writes STPNOW's first three entries of six, half
// through each overload.
TEST(Stpnow, TracesBothOverloadsAsOne) {
    constexpr int kPrintUnit = 58;
    TraceUnit print(kPrintUnit, "stpnow_trace");
    const auto m = tracing(2, kPrintUnit);
    const auto sweep = std::make_unique<model::Sweep>();
    model::load(*sweep, *m);
    const int entries = swan::detail::stpnow_entries();
    swan::detail::stpnow_entries() = 0;
    for (int call = 0; call < 6; ++call) {
        EXPECT_FALSE(call % 2 == 0 ? swan::stpnow(*m, print.io())
                                   : swan::stpnow(*sweep, print.io()));
    }
    swan::detail::stpnow_entries() = entries;
    EXPECT_EQ(print.traced("STPNOW"), 3);
}

}  // namespace
}  // namespace barracuda
