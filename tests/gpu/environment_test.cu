// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Slice C's routines of the sweep on a device against the same routines on
// the host, on inputs that the corpus reaches seldom or not at all. Their
// results must have the same bits, except that a NaN matches any NaN
// (mathlib/device_matches_host.cuh):
// - the wave cache (backend/cuda/wave_cache.hpp), with and without mud,
//   against SWAPAR at each grid point;
// - SWPSEL, where frequencies that propagate in every direction beside others
//   whose sectors wrap past the first direction make the sweep's range of
//   directions longer than the circle;
// - STRSSB and SOLMT1, the explicit scheme in frequency space, with blocked
//   and propagated bins, full, wrapped and empty sectors, and more frequencies
//   than a warp has lanes;
// - SVEG, after Suzuki with three layers and after Jacobsen, whose MU at each
//   height sums the whole spectrum;
// - Bragg scattering as SOURCE runs it for IBRAG 1 (SWBRAGG1), 2 (SWFB and
//   SWBRAGG2) and 3 (SWFB, SWBRAGG3 and FILBRG);
// - SWTRCF, with REFLECT, at a point whose links cross obstacles, with more
//   frequencies than a warp has lanes;
// - REFLECT where reflection and transmission exceed one at the last
//   frequency only, which every lane must see;
// - the propagation velocities at the stencil's points (StencilVelocities)
//   against SPROXY's, with and without diffraction and a current.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend/cuda/scratch.hpp"
#include "backend/cuda/sweep_arrays.hpp"
#include "backend/cuda/wave_cache.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/sweep_arrays.hpp"
#include "numerics/reflect.hpp"
#include "numerics/sproxy.hpp"
#include "numerics/strssb.hpp"
#include "numerics/swapar.hpp"
#include "numerics/swpsel.hpp"
#include "numerics/swtrcf.hpp"
#include "physics/filbrg.hpp"
#include "physics/sveg.hpp"
#include "physics/swbragg1.hpp"
#include "physics/swbragg2.hpp"
#include "physics/swbragg3.hpp"
#include "physics/swfb.hpp"
#include "solver/solmt1.hpp"

namespace barracuda {
namespace {

constexpr int micmax = model::Swcomm3::micmax;

auto extent(int n) {
    return static_cast<std::size_t>(n);
}

// n elements on the device, zero or a copy of host's.
template <typename T>
class Device {
public:
    explicit Device(std::size_t n) : n_(n) {
        if (n_ > 0) {
            EXPECT_EQ(cudaMalloc(&data_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(data_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }
    Device(const T* host, std::size_t n) : Device(n) {
        if (n_ > 0) {
            EXPECT_EQ(cudaMemcpy(data_, host, n_ * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
        }
    }
    explicit Device(const std::vector<T>& host) : Device(host.data(), host.size()) {}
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
    void download(T* host) const {
        if (n_ > 0) {
            EXPECT_EQ(cudaMemcpy(host, data_, n_ * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        }
    }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(n_);
        download(host.data());
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t n_;
};

// m's sweep state on the device, as the CUDA backend gives a warp its own.
// Its views of module arrays point to host memory, which the routines here
// don't read on the device.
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

// The scratch of one warp's Automatic arrays.
class Scratch {
public:
    Scratch() {
        backend::cuda::set_scratch(
            backend::cuda::scratch_arenas(arena_.get(), kBytes, 1, tops_.get()));
    }

private:
    static constexpr std::size_t kBytes = std::size_t{1} << 20;
    Device<std::byte> arena_{kBytes};
    Device<std::size_t> tops_{backend::cuda::kScratchTopsPerWarp};
};

// Where name's n elements on the device first differ from the host's, but
// for NaNs, which match any NaN; or nothing.
template <typename T>
std::string difference(const char* name, const T* device, const T* host, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        bool same = device[i] == host[i];
        if constexpr (std::is_same_v<T, float>) {
            same = (std::isnan(device[i]) && std::isnan(host[i])) ||
                   std::bit_cast<std::uint32_t>(device[i]) == std::bit_cast<std::uint32_t>(host[i]);
        }
        if (!same) {
            return std::string(name) + "[" + std::to_string(i) + "]: device " +
                   std::to_string(device[i]) + ", host " + std::to_string(host[i]);
        }
    }
    return "";
}

template <typename T>
std::string difference(const char* name, const std::vector<T>& device, const std::vector<T>& host) {
    return device.size() == host.size() ? difference(name, device.data(), host.data(), host.size())
                                        : std::string(name) + ": sizes differ";
}

// The wave cache at every one of SWAPAR's test points (swapar_test.cpp): 40
// depths, among them a negative one, DEPMIN and a shallower one, and mud
// layers up to 1.5 m thick, one of them none; for 36 frequencies.
TEST(DeviceEnvironment, WaveCacheMatchesSwapar) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.grav = 9.81F;
    c3.msc = 36;
    c3.icmax = 1;
    c3.mcgrd = 40;
    c3.depmin = 0.05F;
    c3.pmud(1) = 0.4F;
    c3.pmud(2) = 1300.F;
    c3.pmud(3) = 0.0076F;
    c3.pmud(4) = 1025.F;
    c3.pmud(5) = 1.3E-6F;
    const std::size_t msc = extent(c3.msc);
    const std::size_t points = extent(c3.mcgrd);
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> spcsig(msc), dep(points), mudl(points);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.2F * math::pow(1.1F, static_cast<float>(is));
    }
    for (std::size_t i = 0; i < points; ++i) {
        dep[i] = math::pow(10.F, -2.F + 5.F * unit(rng));
        mudl[i] = 1.5F * unit(rng);
    }
    dep[0] = -1.F;
    dep[1] = 0.05F;
    dep[2] = 0.01F;
    mudl[3] = 0.F;
    const Device<float> spcsig_d(spcsig), dep_d(dep), mudl_d(mudl);
    fortran::Io io;

    for (const int imud : {0, 1}) {
        for (const bool varmud : {false, true}) {
            c3.imud = imud;
            m.swcomm2.varmud = varmud;
            const DeviceSweep sweep(m);
            const Device<float> kwaveg(msc * points), cgog(msc * points);
            const Device<float> dmwg(imud == 1 ? msc * points : 0);
            backend::cuda::fill_wave_cache(sweep.get(), &io, c3, dep_d.get(),
                                           varmud ? mudl_d.get() : nullptr, spcsig_d.get(),
                                           kwaveg.get(), cgog.get(), dmwg.get());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> k = kwaveg.download();
            const std::vector<float> cg = cgog.download();
            const std::vector<float> d = dmwg.download();
            for (std::size_t i = 0; i < points; ++i) {
                c3.kcgrd(1) = static_cast<int>(i) + 1;
                std::vector<float> kwave(msc, 7.F), cgo(msc, 7.F), dmw(msc, 7.F);
                swan::swapar(m, io, dep.data(), mudl.data(), kwave.data(), cgo.data(), dmw.data(),
                             spcsig.data());
                const std::string at = "point " + std::to_string(i + 1) + ", IMUD " +
                                       std::to_string(imud) + ", VARMUD " + std::to_string(varmud);
                EXPECT_EQ(difference("KWAVE", &k[i * msc], kwave.data(), msc), "") << at;
                EXPECT_EQ(difference("CGO", &cg[i * msc], cgo.data(), msc), "") << at;
                if (imud == 1) {
                    EXPECT_EQ(difference("DMW", &d[i * msc], dmw.data(), msc), "") << at;
                }
            }
        }
    }
}

// SWPSEL's results: IDCMIN, IDCMAX, ANYBIN, ISCMIN and ISCMAX, then IDTOT,
// ISTOT, IDDLOW, IDDTOP and ISSTOP.
struct Sectors {
    std::vector<int> idcmin, idcmax, iscmin, iscmax, scalars;
    std::unique_ptr<bool[]> anybin;
};

__global__ void swpsel_on_device(model::Sweep* m, fortran::Io* io, const float* cax,
                                 const float* cay, const float* rdx, const float* rdy, int* idcmin,
                                 int* idcmax, bool* anybin, int* iscmin, int* iscmax,
                                 int* scalars) {
    int idtot = 0;
    int istot = 0;
    int iddlow = 0;
    int iddtop = 0;
    int isstop = 0;
    swan::swpsel(*m, *io, 1, idcmin, idcmax, cax, cay, anybin, iscmin, iscmax, idtot, istot, iddlow,
                 iddtop, isstop, nullptr, nullptr, nullptr, nullptr, rdx, rdy, nullptr);
    if (fortran::lane() == 0) {
        scalars[0] = idtot;
        scalars[1] = istot;
        scalars[2] = iddlow;
        scalars[3] = iddtop;
        scalars[4] = isstop;
    }
}

// 36 directions from 45 degrees and 40 frequencies in the first sweep, on a
// grid whose sweep takes the velocities as they are: the first 8 frequencies
// in a current that carries them into the sweep in every direction, the
// others without one, in the sweep from 5 to 85 degrees, the directions 33 to
// 36 and 1 to 5. The range of the sweep's directions is -3 to 36.
TEST(DeviceEnvironment, SwpselOwnsEachDirectionOnce) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.icur = 1;
    c3.fulcir = true;
    c3.mxc = 3;
    c3.myc = 3;
    c3.mcgrd = 10;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    std::vector<float> cax(mdc * msc * micmax, 0.F), cay = cax;
    for (std::size_t is = 0; is < msc; ++is) {
        const float current = is < 8 ? 3.F : 0.F;
        for (std::size_t id = 0; id < mdc; ++id) {
            const float dir = (45.F + 10.F * static_cast<float>(id)) * (3.14159265F / 180.F);
            cax[id + mdc * is] = math::cos(dir) + current;
            cay[id + mdc * is] = math::sin(dir) + current;
        }
    }
    std::vector<float> rdx(micmax, 0.F), rdy(micmax, 0.F);
    rdx[0] = 1.F;
    rdy[1] = 1.F;
    fortran::Io io;

    Sectors host{.idcmin = std::vector<int>(msc),
                 .idcmax = std::vector<int>(msc),
                 .iscmin = std::vector<int>(mdc),
                 .iscmax = std::vector<int>(mdc),
                 .scalars = std::vector<int>(5),
                 .anybin = std::make_unique<bool[]>(mdc * msc)};
    swan::swpsel(m, io, 1, host.idcmin.data(), host.idcmax.data(), cax.data(), cay.data(),
                 host.anybin.get(), host.iscmin.data(), host.iscmax.data(), host.scalars[0],
                 host.scalars[1], host.scalars[2], host.scalars[3], host.scalars[4], nullptr,
                 nullptr, nullptr, nullptr, rdx.data(), rdy.data(), nullptr);
    // The case is the one described: full and wrapped sectors.
    ASSERT_EQ(host.idcmin[0], 1);
    ASSERT_EQ(host.idcmax[0], 36);
    ASSERT_EQ(host.idcmin[msc - 1], -3);
    ASSERT_EQ(host.idcmax[msc - 1], 5);

    const Scratch scratch;
    const DeviceSweep sweep(m);
    const Device<float> cax_d(cax), cay_d(cay), rdx_d(rdx), rdy_d(rdy);
    const Device<int> idcmin(msc), idcmax(msc), iscmin(mdc), iscmax(mdc), scalars(5);
    const Device<bool> anybin(mdc * msc);
    swpsel_on_device<<<1, 32>>>(sweep.get(), &io, cax_d.get(), cay_d.get(), rdx_d.get(),
                                rdy_d.get(), idcmin.get(), idcmax.get(), anybin.get(), iscmin.get(),
                                iscmax.get(), scalars.get());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto device_anybin = std::make_unique<bool[]>(mdc * msc);
    anybin.download(device_anybin.get());
    EXPECT_EQ(difference("IDCMIN", idcmin.download(), host.idcmin), "");
    EXPECT_EQ(difference("IDCMAX", idcmax.download(), host.idcmax), "");
    EXPECT_EQ(difference("ISCMIN", iscmin.download(), host.iscmin), "");
    EXPECT_EQ(difference("ISCMAX", iscmax.download(), host.iscmax), "");
    EXPECT_EQ(difference("IDTOT, ISTOT, IDDLOW, IDDTOP, ISSTOP", scalars.download(), host.scalars),
              "");
    EXPECT_EQ(difference("ANYBIN", device_anybin.get(), host.anybin.get(), mdc * msc), "");
}

// STRSSB's and SOLMT1's arrays at the point.
struct Explicit {
    int iddlow;
    int iddtop;
    int isstop;
    int* idcmin;
    int* idcmax;
    float* cax;
    float* cay;
    float* cas;
    float* ac2;
    float* spcsig;
    float* imatra;
    float* imatda;
    float* imatua;
    float* imatla;
    float* rdx;
    float* rdy;
    float* trac0;
    bool* anyblk;
};

__global__ void explicit_scheme_on_device(model::Sweep* m, fortran::Io* io, Explicit a) {
    swan::strssb(*m, *io, a.iddlow, a.iddtop, a.idcmin, a.idcmax, a.isstop, a.cax, a.cay, a.cas,
                 a.ac2, a.spcsig, a.imatra, a.anyblk, a.rdx, a.rdy, a.trac0);
    swan::solmt1(*m, *io, a.idcmin, a.idcmax, a.ac2, a.imatra, a.imatda, a.imatua, a.imatla,
                 a.isstop, a.anyblk, a.iddlow, a.iddtop);
}

// Each frequency's sector of directions in turn: the whole circle, one that
// wraps past the first direction, one inside it, and none.
void sectors(std::vector<int>& idcmin, std::vector<int>& idcmax) {
    for (std::size_t is = 0; is < idcmin.size(); ++is) {
        constexpr int kLow[] = {1, -3, 10, 9};
        constexpr int kHigh[] = {36, 5, 20, -9};
        idcmin[is] = kLow[is % 4];
        idcmax[is] = kHigh[is % 4];
    }
}

// SIGEXPL at a point of 36 directions and 40 frequencies, the sweep's
// frequencies up to 38, with velocities in frequency space that block some
// bins and propagate others.
TEST(DeviceEnvironment, ExplicitSchemeMatchesHost) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.icmax = 5;
    c3.mcgrd = 3;
    c3.kcgrd(1) = 2;
    c3.pnums(7) = 0.5F;
    c3.pnums(19) = 0.5F;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t bins = mdc * msc;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto uniform = [&](std::size_t n, float low, float high) {
        std::uniform_real_distribution<float> d(low, high);
        std::vector<float> v(n);
        for (float& x : v) {
            x = d(rng);
        }
        return v;
    };
    std::vector<int> idcmin(msc), idcmax(msc);
    sectors(idcmin, idcmax);
    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * math::pow(1.07F, static_cast<float>(is));
    }
    const std::vector<float> cax = uniform(bins * extent(c3.icmax), -2.F, 2.F);
    const std::vector<float> cay = uniform(bins * extent(c3.icmax), -2.F, 2.F);
    const std::vector<float> cas = uniform(bins * extent(c3.icmax), -0.005F, 0.005F);
    std::vector<float> rdx(micmax, 0.F), rdy(micmax, 0.F);
    rdx[0] = rdx[1] = rdy[0] = rdy[1] = 0.02F;
    const std::vector<float> ac2 = uniform(bins * extent(c3.mcgrd), 0.F, 1.F);
    const std::vector<float> imatra = uniform(bins, 0.F, 1.F);
    const std::vector<float> imatda = uniform(bins, 1.F, 2.F);
    const std::vector<float> imatua = uniform(bins, -0.4F, 0.4F);
    const std::vector<float> imatla = uniform(bins, -0.4F, 0.4F);
    const int iddlow = -3;
    const int iddtop = 36;
    const int isstop = 38;
    fortran::Io io;

    // On the host.
    std::vector<float> h_ac2 = ac2, h_imatra = imatra, h_imatda = imatda;
    std::vector<float> h_imatua = imatua, h_imatla = imatla;
    std::vector<float> h_trac0(bins * model::Swcomm3::mtrnp, 0.F);
    const auto h_anyblk = std::make_unique<bool[]>(bins);
    swan::strssb(m, io, iddlow, iddtop, idcmin.data(), idcmax.data(), isstop, cax.data(),
                 cay.data(), cas.data(), h_ac2.data(), spcsig.data(), h_imatra.data(),
                 h_anyblk.get(), rdx.data(), rdy.data(), h_trac0.data());
    int blocked = 0;
    for (std::size_t i = 0; i < bins; ++i) {
        blocked += h_anyblk[i] ? 1 : 0;
    }
    swan::solmt1(m, io, idcmin.data(), idcmax.data(), h_ac2.data(), h_imatra.data(),
                 h_imatda.data(), h_imatua.data(), h_imatla.data(), isstop, h_anyblk.get(), iddlow,
                 iddtop);
    // Bins of both kinds among the 549 of the sectors up to ISSTOP.
    ASSERT_GT(blocked, 50);
    ASSERT_LT(blocked, 500);

    // On the device.
    const Scratch scratch;
    const DeviceSweep sweep(m);
    const Device<int> d_idcmin(idcmin), d_idcmax(idcmax);
    const Device<float> d_cax(cax), d_cay(cay), d_cas(cas), d_ac2(ac2), d_spcsig(spcsig);
    const Device<float> d_imatra(imatra), d_imatda(imatda), d_imatua(imatua), d_imatla(imatla);
    const Device<float> d_rdx(rdx), d_rdy(rdy), d_trac0(h_trac0.size());
    const Device<bool> d_anyblk(bins);
    const Explicit a{.iddlow = iddlow,
                     .iddtop = iddtop,
                     .isstop = isstop,
                     .idcmin = d_idcmin.get(),
                     .idcmax = d_idcmax.get(),
                     .cax = d_cax.get(),
                     .cay = d_cay.get(),
                     .cas = d_cas.get(),
                     .ac2 = d_ac2.get(),
                     .spcsig = d_spcsig.get(),
                     .imatra = d_imatra.get(),
                     .imatda = d_imatda.get(),
                     .imatua = d_imatua.get(),
                     .imatla = d_imatla.get(),
                     .rdx = d_rdx.get(),
                     .rdy = d_rdy.get(),
                     .trac0 = d_trac0.get(),
                     .anyblk = d_anyblk.get()};
    explicit_scheme_on_device<<<1, 32>>>(sweep.get(), &io, a);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto anyblk = std::make_unique<bool[]>(bins);
    d_anyblk.download(anyblk.get());
    EXPECT_EQ(difference("ANYBLK", anyblk.get(), h_anyblk.get(), bins), "");
    EXPECT_EQ(difference("AC2", d_ac2.download(), h_ac2), "");
    EXPECT_EQ(difference("IMATRA", d_imatra.download(), h_imatra), "");
    EXPECT_EQ(difference("IMATDA", d_imatda.download(), h_imatda), "");
    EXPECT_EQ(difference("IMATUA", d_imatua.download(), h_imatua), "");
    EXPECT_EQ(difference("IMATLA", d_imatla.download(), h_imatla), "");
}

// SVEG's arrays at the point.
struct Sveg {
    float* dep2;
    float* imatda;
    float etot;
    float smebrk;
    float* kwave;
    float kmespc;
    float* plvegt;
    int* idcmin;
    int* idcmax;
    int isstop;
    float* dissc1;
    float* npla2;
};

__global__ void sveg_on_device(model::Sweep* m, fortran::Io* io, Sveg a) {
    swan::sveg(*m, *io, a.dep2, a.imatda, a.etot, a.smebrk, a.kwave, a.kmespc, a.plvegt, a.idcmin,
               a.idcmax, a.isstop, a.dissc1, a.npla2);
}

// A view on the device of a copy of a host array.
template <std::size_t Rank>
fortran::ArrayView<float, Rank> on_device(fortran::Array<float, Rank>& host,
                                          const Device<float>& copy) {
    const fortran::ArrayView<float, Rank> view = host.view();
    std::array<fortran::Bounds, Rank> bounds{};
    for (std::size_t d = 0; d < Rank; ++d) {
        bounds[d] = fortran::Bounds(view.lbound(d), view.ubound(d));
    }
    return {copy.get(), bounds};
}

// SVEG at a point of 36 directions and 40 frequencies, the sweep's up to 38,
// in water whose depth puts the top of the vegetation below its surface,
// within the layers or above it, and with or without a varying density of
// plants: for IVEG 1, three layers 6, 2 and 2 m high, and a mean wave number
// that makes SVEG return at the greatest depth; for IVEG 2, one layer 8 m
// high, where the highest frequencies' wave numbers times the depth exceed 20.
TEST(DeviceEnvironment, SvegMatchesHost) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.mcgrd = 3;
    c3.kcgrd(1) = 2;
    c3.pi = 3.14159265F;
    c3.grav = 9.81F;
    c3.ddir = 0.17453292F;
    c3.frintf = 0.0677F;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t bins = mdc * msc;
    auto& g = m.m_genarr;
    g.spcsig.allocate({c3.msc});
    g.ac2.allocate({c3.mdc, c3.msc, c3.mcgrd});
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> kwave(msc * micmax, 0.F);
    for (int is = 1; is <= c3.msc; ++is) {
        g.spcsig(is) = 0.4F * math::pow(1.07F, static_cast<float>(is - 1));
        kwave[extent(is - 1)] = (g.spcsig(is) * g.spcsig(is)) / c3.grav;
    }
    for (int k = 1; k <= c3.mcgrd; ++k) {
        for (int is = 1; is <= c3.msc; ++is) {
            for (int id = 1; id <= c3.mdc; ++id) {
                g.ac2(id, is, k) = 0.01F * unit(rng);
            }
        }
    }
    std::vector<int> idcmin(msc), idcmax(msc);
    sectors(idcmin, idcmax);
    std::vector<float> imatda(bins);
    for (float& x : imatda) {
        x = unit(rng);
    }
    const int isstop = 38;
    fortran::Io io;
    const Scratch scratch;
    const Device<float> d_kwave(kwave), d_spcsig(g.spcsig.data(), msc);
    const Device<float> d_ac2(g.ac2.data(), bins * extent(c3.mcgrd));
    const Device<int> d_idcmin(idcmin), d_idcmax(idcmax);
    const Device<float> d_dissc1(bins * model::Swcomm3::mdisp);

    struct Canopy {
        int iveg;
        std::vector<float> layh;
        float kmespc;
    };
    for (const Canopy& canopy : {Canopy{1, {6.F, 2.F, 2.F}, 0.5F}, Canopy{2, {8.F}, 0.5F}}) {
        c3.iveg = canopy.iveg;
        c3.ilmax = static_cast<int>(canopy.layh.size());
        for (auto* a : {&g.layh, &g.vegdil, &g.vegdrl, &g.vegnsl}) {
            a->deallocate();
            a->allocate({c3.ilmax});
        }
        for (int il = 1; il <= c3.ilmax; ++il) {
            g.layh(il) = canopy.layh[extent(il - 1)];
            g.vegdil(il) = 0.01F / static_cast<float>(il);
            g.vegdrl(il) = 0.5F - 0.1F * static_cast<float>(il);
            g.vegnsl(il) = 50.F * static_cast<float>(il);
        }
        const Device<float> layh(g.layh.data(), extent(c3.ilmax));
        const Device<float> vegdil(g.vegdil.data(), extent(c3.ilmax));
        const Device<float> vegdrl(g.vegdrl.data(), extent(c3.ilmax));
        const Device<float> vegnsl(g.vegnsl.data(), extent(c3.ilmax));
        model::SweepArrays arrays;
        arrays.genarr = {.layh = on_device(g.layh, layh),
                         .vegdil = on_device(g.vegdil, vegdil),
                         .vegdrl = on_device(g.vegdrl, vegdrl),
                         .vegnsl = on_device(g.vegnsl, vegnsl),
                         .spcsig = on_device(g.spcsig, d_spcsig),
                         .ac2 = on_device(g.ac2, d_ac2),
                         .depth = {},
                         .wlevl = {},
                         .uxb = {},
                         .uyb = {},
                         .xcgrid = {},
                         .ycgrid = {}};
        backend::cuda::set_sweep_arrays(arrays);
        for (const float depth : {25.F, 12.F, 7.F, 4.F}) {
            for (const bool varnpl : {false, true}) {
                m.swcomm2.varnpl = varnpl;
                const std::vector<float> dep2(extent(c3.mcgrd), depth);
                const std::vector<float> npla2(extent(c3.mcgrd), 1.7F);
                std::vector<float> h_imatda = imatda;
                std::vector<float> dissc1(bins * model::Swcomm3::mdisp, 0.F);
                swan::sveg(m, io, dep2.data(), h_imatda.data(), 0.1F, 0.8F, kwave.data(),
                           canopy.kmespc, nullptr, idcmin.data(), idcmax.data(), isstop,
                           dissc1.data(), npla2.data());

                const DeviceSweep sweep(m);
                const Device<float> d_dep2(dep2), d_npla2(npla2), d_imatda(imatda);
                const Sveg a{.dep2 = d_dep2.get(),
                             .imatda = d_imatda.get(),
                             .etot = 0.1F,
                             .smebrk = 0.8F,
                             .kwave = d_kwave.get(),
                             .kmespc = canopy.kmespc,
                             .plvegt = nullptr,
                             .idcmin = d_idcmin.get(),
                             .idcmax = d_idcmax.get(),
                             .isstop = isstop,
                             .dissc1 = d_dissc1.get(),
                             .npla2 = d_npla2.get()};
                sveg_on_device<<<1, 32>>>(sweep.get(), &io, a);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                EXPECT_EQ(difference("IMATDA", d_imatda.download(), h_imatda), "")
                    << "IVEG " << canopy.iveg << ", depth " << depth << ", VARNPL " << varnpl;
                const bool returns = canopy.iveg == 1 && canopy.kmespc * depth > 10.F;
                EXPECT_EQ(difference("IMATDA", h_imatda, imatda).empty(), returns)
                    << "IVEG " << canopy.iveg << ", depth " << depth;
            }
        }
    }
}

// The arrays at the point of SOURCE's calls for Bragg scattering.
struct Bragg {
    float* imatra;
    const float* ac2;
    const float* dep2;
    const float* kwave;
    const float* cgo;
    float* fbd;
    const float* spcsig;
    const int* idcmin;
    const int* idcmax;
    int isstop;
    const float* ecos;
    const float* esin;
    float* plbrag;
    float* redc0;
    float* membrg;
};

// SOURCE's calls for IBRAG at a point where SWBRAGG3 runs. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#pragma nv_exec_check_disable
template <typename M>
__host__ __device__ void bragg_calls(M& m, fortran::Io& io, int ibrag, const Bragg& a) {
    if (ibrag == 1) {
        swan::swbragg1(m, io, a.imatra, a.ac2, a.dep2, a.kwave, a.cgo, a.spcsig, a.idcmin, a.idcmax,
                       a.isstop, a.ecos, a.esin, a.plbrag, a.redc0);
    } else if (ibrag == 2) {
        swan::swfb(m, io, a.fbd, a.dep2, a.kwave, a.ecos, a.esin);
        swan::swbragg2(m, io, a.imatra, a.ac2, a.dep2, a.kwave, a.cgo, a.fbd, a.spcsig, a.idcmin,
                       a.idcmax, a.isstop, a.ecos, a.esin, a.plbrag, a.redc0);
    } else {
        swan::swfb(m, io, a.fbd, a.dep2, a.kwave, a.ecos, a.esin);
        swan::swbragg3(m, io, a.membrg, a.ac2, a.dep2, a.kwave, a.cgo, a.fbd, a.spcsig, a.ecos,
                       a.esin);
        swan::filbrg(m, io, a.imatra, a.idcmin, a.idcmax, a.isstop, a.membrg, a.plbrag, a.redc0);
    }
}

__global__ void bragg_on_device(model::Sweep* m, fortran::Io* io, int ibrag, Bragg a) {
    bragg_calls(*m, *io, ibrag, a);
}

// Bragg scattering at a point 3 m deep, of 36 directions and 40 frequencies,
// the sweep's up to 38, where kd falls on both sides of 5: from bottom
// spectra FB of 17 by 16 wave numbers, and FBDXY, both random.
TEST(DeviceEnvironment, BraggMatchesHost) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.mcgrd = 3;
    c3.kcgrd(1) = 2;
    c3.pi2 = 6.28318531F;
    c3.ddir = c3.pi2 / 36.F;
    c3.pbrag(2) = 5.F;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t bins = mdc * msc;
    const std::size_t points = extent(c3.mcgrd);
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    auto& bragg = m.swanbraggscat;
    bragg.mkbx = 17;
    bragg.mkby = 16;
    bragg.dkbx = 0.05F;
    bragg.dkby = 0.04F;
    bragg.fb.allocate({bragg.mkbx, bragg.mkby, c3.mcgrd});
    for (float* x = bragg.fb.data(); x != bragg.fb.data() + bragg.fb.size(); ++x) {
        *x = unit(rng);
    }
    bragg.fbdxy.allocate({c3.mdc, c3.mdc, c3.msc, c3.mcgrd});
    for (float* x = bragg.fbdxy.data(); x != bragg.fbdxy.data() + bragg.fbdxy.size(); ++x) {
        *x = unit(rng);
    }
    std::vector<float> spcsig(msc), kwave(msc * micmax, 0.F), cgo(msc * micmax, 0.F);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * math::pow(1.07F, static_cast<float>(is));
        kwave[is] = (spcsig[is] * spcsig[is]) / 9.81F + 0.1F;
        cgo[is] = 1.F + 0.1F * static_cast<float>(is);
    }
    std::vector<float> ecos(mdc), esin(mdc);
    for (std::size_t id = 0; id < mdc; ++id) {
        ecos[id] = math::cos(c3.ddir * static_cast<float>(id));
        esin[id] = math::sin(c3.ddir * static_cast<float>(id));
    }
    std::vector<float> ac2(bins * points), imatra(bins);
    for (float& x : ac2) {
        x = unit(rng);
    }
    for (float& x : imatra) {
        x = unit(rng);
    }
    const std::vector<float> dep2(points, 3.F);
    std::vector<int> idcmin(msc), idcmax(msc);
    sectors(idcmin, idcmax);
    const int isstop = 38;
    fortran::Io io;

    const Device<float> d_fb(bragg.fb.data(), extent(static_cast<int>(bragg.fb.size())));
    const Device<float> d_fbdxy(bragg.fbdxy.data(), extent(static_cast<int>(bragg.fbdxy.size())));
    model::SweepArrays arrays;
    arrays.bragg = {.fb = on_device(bragg.fb, d_fb),
                    .fbdxy = on_device(bragg.fbdxy, d_fbdxy),
                    .mkbx = bragg.mkbx,
                    .mkby = bragg.mkby,
                    .dkbx = bragg.dkbx,
                    .dkby = bragg.dkby};
    backend::cuda::set_sweep_arrays(arrays);
    const DeviceSweep sweep(m);
    const Device<float> d_ac2(ac2), d_dep2(dep2), d_kwave(kwave), d_cgo(cgo), d_spcsig(spcsig);
    const Device<float> d_ecos(ecos), d_esin(esin);
    const Device<int> d_idcmin(idcmin), d_idcmax(idcmax);
    for (const int ibrag : {1, 2, 3}) {
        std::vector<float> h_imatra = imatra, h_fbd(mdc * bins, 0.F), h_membrg(bins * points, 0.F);
        std::vector<float> plbrag(bins, 0.F), redc0(bins * model::Swcomm3::mreds, 0.F);
        bragg_calls(m, io, ibrag,
                    Bragg{.imatra = h_imatra.data(),
                          .ac2 = ac2.data(),
                          .dep2 = dep2.data(),
                          .kwave = kwave.data(),
                          .cgo = cgo.data(),
                          .fbd = h_fbd.data(),
                          .spcsig = spcsig.data(),
                          .idcmin = idcmin.data(),
                          .idcmax = idcmax.data(),
                          .isstop = isstop,
                          .ecos = ecos.data(),
                          .esin = esin.data(),
                          .plbrag = plbrag.data(),
                          .redc0 = redc0.data(),
                          .membrg = h_membrg.data()});
        EXPECT_NE(difference("IMATRA", h_imatra, imatra), "") << "IBRAG " << ibrag;

        const Device<float> d_imatra(imatra), d_fbd(mdc * bins), d_membrg(bins * points);
        const Device<float> d_plbrag(bins), d_redc0(bins * model::Swcomm3::mreds);
        bragg_on_device<<<1, 32>>>(sweep.get(), &io, ibrag,
                                   Bragg{.imatra = d_imatra.get(),
                                         .ac2 = d_ac2.get(),
                                         .dep2 = d_dep2.get(),
                                         .kwave = d_kwave.get(),
                                         .cgo = d_cgo.get(),
                                         .fbd = d_fbd.get(),
                                         .spcsig = d_spcsig.get(),
                                         .idcmin = d_idcmin.get(),
                                         .idcmax = d_idcmax.get(),
                                         .isstop = isstop,
                                         .ecos = d_ecos.get(),
                                         .esin = d_esin.get(),
                                         .plbrag = d_plbrag.get(),
                                         .redc0 = d_redc0.get(),
                                         .membrg = d_membrg.get()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(difference("IMATRA", d_imatra.download(), h_imatra), "") << "IBRAG " << ibrag;
        EXPECT_EQ(difference("FBD", d_fbd.download(), h_fbd), "") << "IBRAG " << ibrag;
        EXPECT_EQ(difference("MEMBRG", d_membrg.download(), h_membrg), "") << "IBRAG " << ibrag;
    }
}

// What StencilVelocities makes on the device from the centre's plane centre,
// at every point of the stencil, MDC x MSC x ICMAX values in made.
__global__ void stencil_velocities_on_device(const model::Sweep* m, const float* centre,
                                             const float* cgo, const float* dir,
                                             const float* difparam, const float* current,
                                             float* made) {
    const auto& c3 = m->swcomm3;
    const swan::StencilVelocities v(c3, centre, cgo, dir, difparam, current);
    const int plane = c3.mdc * c3.msc;
    for (int i = static_cast<int>(threadIdx.x); i < plane * c3.icmax;
         i += static_cast<int>(blockDim.x)) {
        made[i] = v(i % c3.mdc + 1, (i % plane) / c3.mdc + 1, i / plane + 1);
    }
}

// The velocities at a stencil of 5 points, one of them a dummy, of 36
// directions and 40 frequencies, against the host's SPROXY: without
// diffraction, with it but CGMOD 0, and with the reduction, each with and
// without a current.
TEST(DeviceEnvironment, StencilVelocitiesMatchSproxy) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.icmax = 5;
    c3.mcgrd = 30;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t mcgrd = extent(c3.mcgrd);
    const std::size_t size = mdc * msc * extent(c3.icmax);
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> ecos(mdc), esin(mdc);
    for (std::size_t id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * (6.2831855F / 36.F);
        ecos[id] = math::cos(theta);
        esin[id] = math::sin(theta);
    }
    std::vector<float> ux2(mcgrd), uy2(mcgrd);
    m.m_diffr.difparam.allocate({c3.mcgrd});
    for (std::size_t i = 0; i < mcgrd; ++i) {
        ux2[i] = -2.F + 4.F * unit(rng);
        uy2[i] = -2.F + 4.F * unit(rng);
        m.m_diffr.difparam(static_cast<int>(i) + 1) = 0.3F + 1.2F * unit(rng);
    }
    std::vector<float> cgo(msc * micmax);
    for (float& c : cgo) {
        c = 0.5F + 20.F * unit(rng);
    }
    const std::array<int, 5> stencil{7, 12, 1, 25, 30};
    for (int ic = 1; ic <= c3.icmax; ++ic) {
        c3.kcgrd(ic) = stencil[extent(ic - 1)];
    }

    fortran::Io io;
    const Device<float> d_cgo(cgo), d_ecos(ecos), d_esin(esin), d_ux2(ux2), d_uy2(uy2);
    const Device<float> d_difparam(m.m_diffr.difparam.data(), mcgrd);
    for (const auto [idiffr, pdiffr3, icur] :
         {std::array{0, 0, 1}, std::array{1, 0, 1}, std::array{1, 1, 0}, std::array{1, 1, 1}}) {
        c3.idiffr = idiffr;
        c3.pdiffr(3) = static_cast<float>(pdiffr3);
        c3.icur = icur;
        std::vector<float> cax(size), cay(size);
        swan::sproxy(m, io, cax.data(), cay.data(), cgo.data(), ecos.data(), esin.data(),
                     ux2.data(), uy2.data(), 1);

        const DeviceSweep sweep(m);
        const Device<float> d_cax(cax), d_cay(cay), made_x(size), made_y(size);
        stencil_velocities_on_device<<<1, 32>>>(sweep.get(), d_cax.get(), d_cgo.get(), d_ecos.get(),
                                                d_difparam.get(), d_ux2.get(), made_x.get());
        stencil_velocities_on_device<<<1, 32>>>(sweep.get(), d_cay.get(), d_cgo.get(), d_esin.get(),
                                                d_difparam.get(), d_uy2.get(), made_y.get());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::string what = "IDIFFR " + std::to_string(idiffr) + ", PDIFFR(3) " +
                                 std::to_string(pdiffr3) + ", ICUR " + std::to_string(icur);
        EXPECT_EQ(difference("CAX", made_x.download(), cax), "") << what;
        EXPECT_EQ(difference("CAY", made_y.download(), cay), "") << what;
    }
}

// The arrays at the point of SWTRCF's call of REFLECT, and each lane's REF0
// and REFLTST after it.
struct Reflect {
    const float* ac2;
    float* reflso;
    const float* cax;
    const float* cay;
    const float* rdx;
    const float* rdy;
    const bool* anybin;
    const float* spcsig;
    const float* spcdir;
    const float* obredf;
    float* ref0;
    bool* refltst;
};

struct Reflection {
    int lrefdiff;
    float pown;
    int lrfrd;
};

// REFLECT at grid point (0,0) from a side from (5,-10) to (5,10), with RFD's
// coefficients of the corpus's case. nvcc makes no device code of the host's
// instance, whose calls of host code it needn't check.
#pragma nv_exec_check_disable
template <typename M>
__host__ __device__ void reflect_at(M& m, fortran::Io& io, const Reflect& a, const Reflection& r,
                                    float& ref0, bool& refltst) {
    swan::reflect(m, io, a.ac2, a.reflso, 0.F, 0.F, 0.F, 0.F, 5.F, -10.F, 5.F, 10.F, a.cax, a.cay,
                  a.rdx, a.rdy, 1, ref0, r.lrefdiff, r.pown, a.anybin, r.lrfrd, a.spcsig, a.spcdir,
                  0.565F, 0.75F, -21.F, 0.066F, a.obredf, refltst);
}

__global__ void reflect_on_device(model::Sweep* m, fortran::Io* io, Reflect a, Reflection r) {
    float ref0 = 0.5F;
    bool refltst = true;
    reflect_at(*m, *io, a, r, ref0, refltst);
    a.ref0[threadIdx.x] = ref0;
    a.refltst[threadIdx.x] = refltst;
}

// REFLECT at a point of 36 directions and 40 frequencies, specular and
// diffuse, with a constant coefficient and with RFD's, where only frequency
// 40 has a bin whose reflection and transmission exceed one. Every lane must
// end with REFLTST false and with the host's REF0, whichever lane works on
// that frequency.
TEST(DeviceEnvironment, ReflectFailsOnEveryLane) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.mcgrd = 3;
    c3.kcgrd(1) = 2;
    c3.pi = 3.14159265F;
    c3.ddir = 2.F * c3.pi / 36.F;
    c3.fulcir = true;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t bins = mdc * msc;
    constexpr std::size_t kLanes = 32;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto uniform = [&](std::size_t n, float low, float high) {
        std::uniform_real_distribution<float> d(low, high);
        std::vector<float> v(n);
        for (float& x : v) {
            x = d(rng);
        }
        return v;
    };
    const std::vector<float> ac2 = uniform(bins * extent(c3.mcgrd), 0.F, 0.01F);
    const std::vector<float> cax = uniform(bins * micmax, -2.F, 2.F);
    const std::vector<float> cay = uniform(bins * micmax, -2.F, 2.F);
    const std::vector<float> rdx = uniform(micmax, 0.F, 0.1F);
    const std::vector<float> rdy = uniform(micmax, 0.F, 0.1F);
    const std::vector<float> reflso = uniform(bins, 0.F, 0.001F);
    std::vector<float> spcsig(msc), spcdir(mdc * 6);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.2F * math::pow(1.07F, static_cast<float>(is));
    }
    for (std::size_t id = 0; id < mdc; ++id) {
        spcdir[id] = c3.ddir * (static_cast<float>(id) + 0.5F);
    }
    const auto anybin = std::make_unique<bool[]>(bins);
    for (std::size_t i = 0; i < bins; ++i) {
        anybin[i] = true;
    }
    // Transmission 0.3, but 0.6 in direction 5 of frequency 40, where with
    // the constant reflection 0.5 the two exceed one. RFD's coefficient stays
    // near 0.2, which exceeds nothing.
    std::vector<float> obredf(bins * 2, 0.3F);
    obredf[(msc - 1) * mdc + 4] = 0.6F;

    fortran::Io io;
    const Scratch scratch;
    const DeviceSweep sweep(m);
    const Device<float> d_ac2(ac2), d_cax(cax), d_cay(cay), d_rdx(rdx), d_rdy(rdy);
    const Device<float> d_spcsig(spcsig), d_spcdir(spcdir), d_obredf(obredf);
    const Device<bool> d_anybin(anybin.get(), bins);
    for (const Reflection r :
         {Reflection{0, 0.F, 0}, Reflection{1, 2.F, 0}, Reflection{1, 4.F, 1}}) {
        std::vector<float> h_reflso = reflso;
        float h_ref0 = 0.5F;
        bool h_refltst = true;
        reflect_at(m, io,
                   Reflect{.ac2 = ac2.data(),
                           .reflso = h_reflso.data(),
                           .cax = cax.data(),
                           .cay = cay.data(),
                           .rdx = rdx.data(),
                           .rdy = rdy.data(),
                           .anybin = anybin.get(),
                           .spcsig = spcsig.data(),
                           .spcdir = spcdir.data(),
                           .obredf = obredf.data(),
                           .ref0 = nullptr,
                           .refltst = nullptr},
                   r, h_ref0, h_refltst);
        EXPECT_EQ(h_refltst, r.lrfrd == 1) << "LRFRD " << r.lrfrd;

        const Device<float> d_reflso(reflso), d_ref0(kLanes);
        const Device<bool> d_refltst(kLanes);
        reflect_on_device<<<1, kLanes>>>(sweep.get(), &io,
                                         Reflect{.ac2 = d_ac2.get(),
                                                 .reflso = d_reflso.get(),
                                                 .cax = d_cax.get(),
                                                 .cay = d_cay.get(),
                                                 .rdx = d_rdx.get(),
                                                 .rdy = d_rdy.get(),
                                                 .anybin = d_anybin.get(),
                                                 .spcsig = d_spcsig.get(),
                                                 .spcdir = d_spcdir.get(),
                                                 .obredf = d_obredf.get(),
                                                 .ref0 = d_ref0.get(),
                                                 .refltst = d_refltst.get()},
                                         r);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::string what =
            "LREFDIFF " + std::to_string(r.lrefdiff) + ", LRFRD " + std::to_string(r.lrfrd);
        EXPECT_EQ(difference("REFLSO", d_reflso.download(), h_reflso), "") << what;
        EXPECT_EQ(difference("REF0", d_ref0.download(), std::vector<float>(kLanes, h_ref0)), "")
            << what;
        const auto refltst = std::make_unique<bool[]>(kLanes);
        d_refltst.download(refltst.get());
        const auto expected = std::make_unique<bool[]>(kLanes);
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            expected[lane] = h_refltst;
        }
        EXPECT_EQ(difference("REFLTST", refltst.get(), expected.get(), kLanes), "") << what;
    }
}

// The arrays at the point of SWOMPU's call of SWTRCF.
struct Swtrcf {
    const float* dep2;
    const float* wlev2;
    const float* chs;
    const int* link;
    float* obredf;
    const float* ac2;
    float* reflso;
    const int* kgrpnt;
    const float* xcgrid;
    const float* ycgrid;
    const float* cax;
    const float* cay;
    const float* rdx;
    const float* rdy;
    const bool* anybin;
    const float* spcsig;
    const float* spcdir;
    const float* cgo;
    const float* kwave;
    const float* hss2;
    const float* tss2;
    const float* dss2;
};

__global__ void swtrcf_on_device(model::Sweep* m, fortran::Io* io, Swtrcf a) {
    swan::swtrcf(*m, *io, a.dep2, a.wlev2, a.chs, a.link, a.obredf, a.ac2, a.reflso, a.kgrpnt,
                 a.xcgrid, a.ycgrid, a.cax, a.cay, a.rdx, a.rdy, a.anybin, a.spcsig, a.spcdir,
                 a.cgo, a.kwave, a.hss2, a.tss2, a.dss2);
}

// M_OBSTA's list on the device, as the CUDA backend gives it the sweep.
class DeviceObstacles {
public:
    explicit DeviceObstacles(std::vector<model::Obstdat>& list) {
        std::vector<model::ObstacleView> table;
        for (model::Obstdat& o : list) {
            table.push_back({.trtype = o.trtype,
                             .trcoef = o.trcoef,
                             .trcf1d = copy(o.trcf1d),
                             .trcf2d = copy(o.trcf2d),
                             .rftyp1 = o.rftyp1,
                             .rftyp2 = o.rftyp2,
                             .rftyp3 = o.rftyp3,
                             .rfcoef = o.rfcoef,
                             .fbtyp1 = o.fbtyp1,
                             .fbtyp2 = o.fbtyp2,
                             .fbcoef = o.fbcoef,
                             .igtyp = o.igtyp,
                             .igcoef = o.igcoef,
                             .igfrqd = copy(o.igfrqd),
                             .ncrpts = o.ncrpts,
                             .xcrp = copy(o.xcrp),
                             .ycrp = copy(o.ycrp)});
        }
        table_ = std::make_unique<Device<model::ObstacleView>>(table);
        arrays_.obstacles = table_->get();
        arrays_.nobstacles = static_cast<int>(list.size());
    }

    [[nodiscard]] const model::SweepArrays& arrays() const { return arrays_; }

private:
    template <std::size_t Rank>
    fortran::ArrayView<float, Rank> copy(fortran::Array<float, Rank>& host) {
        copies_.push_back(
            std::make_unique<Device<float>>(host.data(), extent(static_cast<int>(host.size()))));
        return on_device(host, *copies_.back());
    }

    std::vector<std::unique_ptr<Device<float>>> copies_;
    std::unique_ptr<Device<model::ObstacleView>> table_;
    model::SweepArrays arrays_;
};

// An obstacle with the given corners, which transmits a constant kt.
model::Obstdat wall(const std::vector<std::array<float, 2>>& corners, float kt) {
    model::Obstdat o{};
    o.trcoef(1) = kt;
    o.ncrpts = static_cast<int>(corners.size());
    o.xcrp.allocate({o.ncrpts});
    o.ycrp.allocate({o.ncrpts});
    for (int k = 1; k <= o.ncrpts; ++k) {
        o.xcrp(k) = corners[extent(k - 1)][0];
        o.ycrp(k) = corners[extent(k - 1)][1];
    }
    return o;
}

void reflects(model::Obstdat& o, float kr, int rdiff, float pown) {
    o.rftyp1 = 1;
    o.rfcoef(1) = kr;
    o.rftyp2 = rdiff;
    o.rfcoef(2) = pown;
}

void radiates(model::Obstdat& o, float ms, int msc) {
    o.igtyp = 1;
    o.igcoef(1) = 0.012F;
    o.igcoef(2) = 1.5F;
    o.igcoef(3) = 9.F;
    o.igcoef(4) = 250.F;
    o.igcoef(5) = ms;
    o.igfrqd.allocate({msc});
    for (int is = 1; is <= msc; ++is) {
        o.igfrqd(is) = 0.05F * static_cast<float>(1 + is % 7);
    }
}

// SWTRCF at grid point (3,3) of a 5 by 5 grid 10 m apart, of 36 directions
// and 40 frequencies, whose links to its neighbours at (2,3) and (3,2) cross
// the sides of obstacles 1 and 2: transmission constant, after Goda and
// Seelig, per frequency and per frequency and direction, scaled by the
// freeboard of a dam or a quay; reflection specular, diffuse (RDIFF) and per
// frequency (RFD), on full-circle and sector grids, and of surf beat's bound
// infragravity waves (EBIG) in place of AC2; infragravity energy with a
// broad, a uniform and a narrow directional spread, from the obstacle's
// parameters and from fields in both conventions; and a link that names an
// obstacle beyond the end of the list. Every combination keeps Kt^2 + Kr^2 at
// most one, whose report only the host writes.
TEST(DeviceEnvironment, SwtrcfMatchesHost) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 40;
    c3.mxc = 5;
    c3.myc = 5;
    c3.mcgrd = c3.mxc * c3.myc + 1;
    c3.pi = 3.14159265F;
    c3.ddir = 2.F * c3.pi / 36.F;
    c3.grav = 9.81F;
    m.swcomm2.optg = 1;
    const std::size_t mdc = extent(c3.mdc);
    const std::size_t msc = extent(c3.msc);
    const std::size_t bins = mdc * msc;
    const std::size_t points = extent(c3.mcgrd);
    std::vector<int> kgrpnt(extent(c3.mxc * c3.myc));
    std::vector<float> xcgrid(kgrpnt.size()), ycgrid(kgrpnt.size());
    for (int j = 1; j <= c3.myc; ++j) {
        for (int i = 1; i <= c3.mxc; ++i) {
            const std::size_t k = extent((i - 1) + (j - 1) * c3.mxc);
            kgrpnt[k] = static_cast<int>(k) + 2;
            xcgrid[k] = 10.F * static_cast<float>(i - 1);
            ycgrid[k] = 10.F * static_cast<float>(j - 1);
        }
    }
    const std::array<std::array<int, 2>, 3> stencil{{{3, 3}, {2, 3}, {3, 2}}};
    for (int ic = 1; ic <= 3; ++ic) {
        const auto [i, j] = stencil[extent(ic - 1)];
        c3.ixcgrd(ic) = i;
        c3.iycgrd(ic) = j;
        c3.kcgrd(ic) = kgrpnt[extent((i - 1) + (j - 1) * c3.mxc)];
    }
    const auto at = [&](int ic) { return extent(c3.kcgrd(ic) - 1); };
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto uniform = [&](std::size_t n, float low, float high) {
        std::uniform_real_distribution<float> d(low, high);
        std::vector<float> v(n);
        for (float& x : v) {
            x = d(rng);
        }
        return v;
    };
    // The neighbour across link 2 is shallower, which a quay doesn't
    // transmit to.
    std::vector<float> dep2(points, 6.F);
    dep2[at(3)] = 5.F;
    const std::vector<float> wlev2(points, 0.3F);
    std::vector<float> chs(points, 1.F);
    chs[at(2)] = 1.4F;
    chs[at(3)] = 0.9F;
    std::vector<float> hss2(points, 0.F), tss2(points, 0.F), dss2(points, 0.F);
    hss2[at(1)] = 1.2F;
    tss2[at(1)] = 8.F;
    dss2[at(1)] = 240.F;
    const std::vector<float> ac2 = uniform(bins * points, 0.F, 0.01F);
    const std::vector<float> cax = uniform(bins * micmax, -2.F, 2.F);
    const std::vector<float> cay = uniform(bins * micmax, -2.F, 2.F);
    const std::vector<float> rdx = uniform(micmax, 0.F, 0.1F);
    const std::vector<float> rdy = uniform(micmax, 0.F, 0.1F);
    const std::vector<float> reflso = uniform(bins, 0.F, 0.001F);
    const auto anybin = std::make_unique<bool[]>(bins);
    std::bernoulli_distribution active(0.8);
    for (std::size_t i = 0; i < bins; ++i) {
        anybin[i] = active(rng);
    }
    std::vector<float> spcsig(msc), spcdir(mdc * 6), kwave(msc * micmax, 0.F);
    std::vector<float> cgo(msc * micmax, 0.F);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.2F * math::pow(1.07F, static_cast<float>(is));
        kwave[is] = (spcsig[is] * spcsig[is]) / c3.grav + 0.05F;
        cgo[is] = 2.F + 0.1F * static_cast<float>(is);
    }
    for (std::size_t id = 0; id < mdc; ++id) {
        const float dir = c3.ddir * (static_cast<float>(id) + 0.5F);
        spcdir[id] = dir;
        spcdir[mdc + id] = math::cos(dir);
        spcdir[2 * mdc + id] = math::sin(dir);
    }

    // Sides that cross links 1 and 2, after one that crosses neither, and
    // the same sides the other way round, which FIG takes as seaward.
    const std::vector<std::array<float, 2>> across1{{30.F, 2.F}, {14.F, 2.F}, {16.F, 38.F}};
    const std::vector<std::array<float, 2>> across1_reversed{{16.F, 38.F}, {14.F, 2.F}};
    const std::vector<std::array<float, 2>> across2{{2.F, 16.F}, {38.F, 14.F}};
    struct Case {
        const char* name;
        std::vector<model::Obstdat> obstacles = {};
        std::array<int, 2> link{1, 2};
        bool fulcir = true;
        bool fields = false;
        bool nautical = false;
        bool bound_waves = false;
    };
    std::vector<Case> cases;
    {
        Case c{.name = "constant, a dam's freeboard, RDIFF and specular"};
        c.obstacles = {wall(across1, 0.4F), wall(across2, 0.3F)};
        c.obstacles[0].fbtyp1 = 1;
        c.obstacles[0].fbcoef(1) = 0.6F;
        c.obstacles[0].fbcoef(2) = 1.F;
        c.obstacles[0].fbcoef(3) = 1.2F;
        reflects(c.obstacles[0], 0.7F, 1, 2.F);
        reflects(c.obstacles[1], 0.8F, 0, 0.F);
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "the same on a sector"};
        c.obstacles = {wall(across1, 0.4F), wall(across2, 0.3F)};
        reflects(c.obstacles[0], 0.7F, 1, 4.F);
        reflects(c.obstacles[1], 0.8F, 0, 0.F);
        c.fulcir = false;
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "Goda and Seelig, a quay"};
        c.obstacles = {wall(across1, 0.F), wall(across2, 0.5F)};
        c.obstacles[0].trtype = 1;
        c.obstacles[0].trcoef(1) = 1.F;
        c.obstacles[0].trcoef(2) = 2.6F;
        c.obstacles[0].trcoef(3) = 0.15F;
        reflects(c.obstacles[0], 0.7F, 1, 3.F);
        c.obstacles[1].fbtyp1 = 1;
        c.obstacles[1].fbtyp2 = 1;
        c.obstacles[1].fbcoef(1) = 0.4F;
        c.obstacles[1].fbcoef(2) = 1.F;
        c.obstacles[1].fbcoef(3) = 1.F;
        reflects(c.obstacles[1], 0.7F, 0, 0.F);
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "TRANS1D with RFD, TRANS2D with FIG"};
        c.obstacles = {wall(across1, 0.F), wall(across2, 0.F)};
        c.obstacles[0].trtype = 11;
        c.obstacles[0].trcf1d.allocate({c3.msc});
        for (int is = 1; is <= c3.msc; ++is) {
            c.obstacles[0].trcf1d(is) = 0.2F - 0.004F * static_cast<float>(is);
        }
        reflects(c.obstacles[0], 0.5F, 0, 0.F);
        c.obstacles[0].rftyp3 = 1;
        c.obstacles[0].rfcoef(3) = 0.565F;
        c.obstacles[0].rfcoef(4) = 0.75F;
        c.obstacles[0].rfcoef(5) = -21.F;
        c.obstacles[0].rfcoef(6) = 0.066F;
        c.obstacles[1].trtype = 12;
        c.obstacles[1].trcf2d.allocate({c3.mdc, c3.msc});
        const std::vector<float> trcf2d = uniform(bins, 0.1F, 0.6F);
        std::copy(trcf2d.begin(), trcf2d.end(), c.obstacles[1].trcf2d.data());
        radiates(c.obstacles[1], 6.F, c3.msc);
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "FIG from fields, uniform and narrow"};
        c.obstacles = {wall(across1_reversed, 0.5F), wall(across2, 0.5F)};
        radiates(c.obstacles[0], 0.F, c3.msc);
        radiates(c.obstacles[1], 14.F, c3.msc);
        c.fields = true;
        c.nautical = true;
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "surf beat's bound waves, specular and RDIFF", .bound_waves = true};
        c.obstacles = {wall(across1, 0.4F), wall(across2, 0.3F)};
        reflects(c.obstacles[0], 0.7F, 1, 2.F);
        reflects(c.obstacles[1], 0.8F, 0, 0.F);
        cases.push_back(std::move(c));
    }
    {
        Case c{.name = "a link beyond the list"};
        c.obstacles = {wall(across1, 0.4F), wall(across2, 0.3F)};
        c.link = {3, 0};
        cases.push_back(std::move(c));
    }

    fortran::Io io;
    const Scratch scratch;
    const Device<int> d_kgrpnt(kgrpnt);
    const Device<float> d_dep2(dep2), d_wlev2(wlev2), d_chs(chs), d_ac2(ac2), d_xcgrid(xcgrid);
    const Device<float> d_ycgrid(ycgrid), d_cax(cax), d_cay(cay), d_rdx(rdx), d_rdy(rdy);
    const Device<float> d_spcsig(spcsig), d_spcdir(spcdir), d_cgo(cgo), d_kwave(kwave);
    const Device<float> d_hss2(hss2), d_tss2(tss2), d_dss2(dss2);
    const Device<bool> d_anybin(anybin.get(), bins);
    // SwanIEM's bound infragravity spectra, which the obstacles reflect in
    // place of AC2 in surf beat's second computation.
    m.swaniem.ebig.allocate({c3.mdc, c3.msc, c3.mcgrd});
    const std::vector<float> ebig = uniform(bins * points, 0.F, 0.01F);
    std::copy(ebig.begin(), ebig.end(), m.swaniem.ebig.data());
    const Device<float> d_ebig(ebig);
    for (Case& c : cases) {
        c3.lsrfb = c.bound_waves;
        m.swaniem.ntf = c.bound_waves ? c3.msc : -9;
        c3.fulcir = c.fulcir;
        c3.bnaut = c.nautical;
        c3.dnorth = c.nautical ? 90.F : 0.F;
        m.swcomm2.varhss = m.swcomm2.vartss = m.swcomm2.vardss = c.fields;
        m.m_obsta.fobstac = std::move(c.obstacles);
        const std::vector<int> link(c.link.begin(), c.link.end());

        std::vector<float> h_obredf(bins * 2, 0.F), h_reflso = reflso;
        swan::swtrcf(m, io, dep2.data(), wlev2.data(), chs.data(), link.data(), h_obredf.data(),
                     ac2.data(), h_reflso.data(), kgrpnt.data(), xcgrid.data(), ycgrid.data(),
                     cax.data(), cay.data(), rdx.data(), rdy.data(), anybin.get(), spcsig.data(),
                     spcdir.data(), cgo.data(), kwave.data(), hss2.data(), tss2.data(),
                     dss2.data());
        if (c.link[1] != 0) {
            EXPECT_NE(difference("REFLSO", h_reflso, reflso), "") << c.name;
        }

        const DeviceObstacles obstacles(m.m_obsta.fobstac);
        model::SweepArrays arrays = obstacles.arrays();
        arrays.ebig = d_ebig.get();
        backend::cuda::set_sweep_arrays(arrays);
        const DeviceSweep sweep(m);
        const Device<int> d_link(link);
        const Device<float> d_obredf(bins * 2), d_reflso(reflso);
        swtrcf_on_device<<<1, 32>>>(sweep.get(), &io,
                                    Swtrcf{.dep2 = d_dep2.get(),
                                           .wlev2 = d_wlev2.get(),
                                           .chs = d_chs.get(),
                                           .link = d_link.get(),
                                           .obredf = d_obredf.get(),
                                           .ac2 = d_ac2.get(),
                                           .reflso = d_reflso.get(),
                                           .kgrpnt = d_kgrpnt.get(),
                                           .xcgrid = d_xcgrid.get(),
                                           .ycgrid = d_ycgrid.get(),
                                           .cax = d_cax.get(),
                                           .cay = d_cay.get(),
                                           .rdx = d_rdx.get(),
                                           .rdy = d_rdy.get(),
                                           .anybin = d_anybin.get(),
                                           .spcsig = d_spcsig.get(),
                                           .spcdir = d_spcdir.get(),
                                           .cgo = d_cgo.get(),
                                           .kwave = d_kwave.get(),
                                           .hss2 = d_hss2.get(),
                                           .tss2 = d_tss2.get(),
                                           .dss2 = d_dss2.get()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << c.name;
        EXPECT_EQ(difference("OBREDF", d_obredf.download(), h_obredf), "") << c.name;
        EXPECT_EQ(difference("REFLSO", d_reflso.download(), h_reflso), "") << c.name;
    }
}

}  // namespace
}  // namespace barracuda
