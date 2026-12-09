#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The sweep's module state: what SWOMPU and the routines it calls on both
// backends read and write of SWAN's modules (modules.hpp). A Sweep is
// trivially copyable, so a device can hold copies of it: whole copies of the
// modules that hold only values, and of the others their values and views of
// their allocatable arrays. A point of a sweep sets nearly every variable it
// reads first, so a copy for each point in flight gives SWAN's results, as
// SWAN's OpenMP build keeps them for each thread. The few it may not set carry
// an earlier point's value, on a device another point's than in SWAN, and the
// CUDA backend refuses the runs where that can show (docs/parity-evidence.md,
// section 4).
//
// Host code that calls a routine of the sweep with the whole module state
// gives it a Sweep through a SweepScope; BARRACUDA_SWEEP_HOST declares that
// overload. From the sweep, a routine that only the host runs takes the whole
// module state through BARRACUDA_HOST_ONLY.

#include <type_traits>
#include <utility>

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"

namespace barracuda::model {

struct MWcapView : MWcapValues {
    fortran::ArrayView<float, 2> sigpow;
};

struct MSnl3View : MSnl3Values {
    fortran::ArrayView<float, 1> bphtmp;
    fortran::ArrayView<float, 2> qtri1;
    fortran::ArrayView<float, 3> qtri2;
};

struct MSnl4View : MSnl4Values {
    fortran::ArrayView<float, 1> af11;
    fortran::ArrayView<float, 1> cnl4_1;
    fortran::ArrayView<float, 1> cnl4_2;
    fortran::ArrayView<float, 1> lambda;
};

struct MDiffrView {
    fortran::ArrayView<float, 1> difparam;
    fortran::ArrayView<float, 1> difpardx;
    fortran::ArrayView<float, 1> difpardy;
};

struct Sweep {
    Ocpcomm4 ocpcomm4;
    Swcomm1 swcomm1;
    Swcomm2 swcomm2;
    Swcomm3 swcomm3;
    Swcomm4 swcomm4;
    Timecomm timecomm;
    MWcapView m_wcap;
    MSnl4View m_snl4;
    MSnl3View m_snl3;
    MParallValues m_parall;
    MDiffrView m_diffr;
    SwanIemValues swaniem;
    // The whole module state, for the routines that only the host runs. Null
    // on a device.
    Modules* host = nullptr;
};
static_assert(std::is_trivially_copyable_v<Sweep>);

// Reads m's values into s, and views of its arrays, which a routine that only
// the host runs may have allocated again.
inline void load(Sweep& s, Modules& m) {
    s.ocpcomm4 = m.ocpcomm4;
    s.swcomm1 = m.swcomm1;
    s.swcomm2 = m.swcomm2;
    s.swcomm3 = m.swcomm3;
    s.swcomm4 = m.swcomm4;
    s.timecomm = m.timecomm;
    static_cast<MWcapValues&>(s.m_wcap) = m.m_wcap;
    s.m_wcap.sigpow = m.m_wcap.sigpow.view();
    static_cast<MSnl4Values&>(s.m_snl4) = m.m_snl4;
    s.m_snl4.af11 = m.m_snl4.af11.view();
    s.m_snl4.cnl4_1 = m.m_snl4.cnl4_1.view();
    s.m_snl4.cnl4_2 = m.m_snl4.cnl4_2.view();
    s.m_snl4.lambda = m.m_snl4.lambda.view();
    static_cast<MSnl3Values&>(s.m_snl3) = m.m_snl3;
    s.m_snl3.bphtmp = m.m_snl3.bphtmp.view();
    s.m_snl3.qtri1 = m.m_snl3.qtri1.view();
    s.m_snl3.qtri2 = m.m_snl3.qtri2.view();
    s.m_parall = m.m_parall;
    s.m_diffr.difparam = m.m_diffr.difparam.view();
    s.m_diffr.difpardx = m.m_diffr.difpardx.view();
    s.m_diffr.difpardy = m.m_diffr.difpardy.view();
    s.swaniem = m.swaniem;
    s.host = &m;
}

// Writes s's values back into m. Its views write m's arrays as they go.
inline void store(Modules& m, const Sweep& s) {
    m.ocpcomm4 = s.ocpcomm4;
    m.swcomm1 = s.swcomm1;
    m.swcomm2 = s.swcomm2;
    m.swcomm3 = s.swcomm3;
    m.swcomm4 = s.swcomm4;
    m.timecomm = s.timecomm;
    static_cast<MWcapValues&>(m.m_wcap) = s.m_wcap;
    static_cast<MSnl4Values&>(m.m_snl4) = s.m_snl4;
    static_cast<MSnl3Values&>(m.m_snl3) = s.m_snl3;
    static_cast<MParallValues&>(m.m_parall) = s.m_parall;
    static_cast<SwanIemValues&>(m.swaniem) = s.swaniem;
}

// A Sweep of m for a call from host code, whose values go back to m when the
// scope ends.
class SweepScope {
public:
    explicit SweepScope(Modules& m) : m_(m) { load(sweep, m); }
    SweepScope(const SweepScope&) = delete;
    SweepScope& operator=(const SweepScope&) = delete;
    SweepScope(SweepScope&&) = delete;
    SweepScope& operator=(SweepScope&&) = delete;
    ~SweepScope() { store(m_, sweep); }

    Sweep sweep;

private:
    Modules& m_;
};

// From the sweep on the host, the whole module state with the sweep's values
// written to it, for a routine that only the host runs. The sweep reads the
// values back when the call ends.
class HostCall {
public:
    explicit HostCall(Sweep& s) : s_(s) { store(*s.host, s); }
    HostCall(const HostCall&) = delete;
    HostCall& operator=(const HostCall&) = delete;
    HostCall(HostCall&&) = delete;
    HostCall& operator=(HostCall&&) = delete;
    ~HostCall() { load(s_, *s_.host); }

    [[nodiscard]] Modules& modules() const { return *s_.host; }

private:
    Sweep& s_;
};

}  // namespace barracuda::model

// In code that both backends run, a call of a routine that only the host
// runs, in which `full` names the whole module state: the call on the host,
// a stop on a device, which no supported run takes there.
#ifdef __CUDA_ARCH__
#define BARRACUDA_HOST_ONLY(sweep, ...) __trap()
#else
#define BARRACUDA_HOST_ONLY(sweep, ...)                                           \
    do {                                                                          \
        const ::barracuda::model::HostCall host_call(sweep);                      \
        [[maybe_unused]] ::barracuda::model::Modules& full = host_call.modules(); \
        __VA_ARGS__;                                                              \
    } while (false)
#endif

// The same for a routine that the CUDA backend's diagnostic device image
// runs too (backend/cuda/cuda_backend.hpp): there `full` names the warp's
// Sweep, and the call reaches the routine's overload for it. The normal
// image stops there, as at BARRACUDA_HOST_ONLY.
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
#define BARRACUDA_HOST_OR_DIAGNOSTIC(sweep, ...)                  \
    do {                                                          \
        [[maybe_unused]] ::barracuda::model::Sweep& full = sweep; \
        __VA_ARGS__;                                              \
    } while (false)
#else
#define BARRACUDA_HOST_OR_DIAGNOSTIC(sweep, ...) BARRACUDA_HOST_ONLY(sweep, __VA_ARGS__)
#endif

// In code that both backends run, a call of a routine of the sweep from a
// caller whose host code must stay as it was when the routine ran on the host
// only: on the host the expansion of BARRACUDA_HOST_ONLY, in which `full`
// names the whole module state and the call goes to the routine's out-of-line
// overload for it, with its old signature; on a device the call itself, in
// which `full` names the warp's Sweep.
#ifdef __CUDA_ARCH__
#define BARRACUDA_HOST_VIA_MODULES(sweep, ...) \
    do {                                       \
        [[maybe_unused]] auto& full = sweep;   \
        __VA_ARGS__;                           \
    } while (false)
#else
#define BARRACUDA_HOST_VIA_MODULES(sweep, ...) BARRACUDA_HOST_ONLY(sweep, __VA_ARGS__)
#endif

// Whether a device image runs the sweep's heavy routines, those called
// through BARRACUDA_HEAVY_VIA_MODULES, whose code would spill registers in the
// rest of the sweep kernel: the CUDA backend's diagnostic image does, and the
// backend gives it every computation that runs them; its normal image links
// none of their code, so that its sweep kernel stays as it was.
#ifdef BARRACUDA_DEVICE_FAST
#define BARRACUDA_DEVICE_HEAVY 0
#else
#define BARRACUDA_DEVICE_HEAVY 1
#endif

// BARRACUDA_HOST_VIA_MODULES for a heavy routine: on a device the call only
// in an image that runs the heavy routines, and a stop in others.
#if defined(__CUDA_ARCH__) && !BARRACUDA_DEVICE_HEAVY
#define BARRACUDA_HEAVY_VIA_MODULES(sweep, ...) __trap()
#else
#define BARRACUDA_HEAVY_VIA_MODULES(sweep, ...) BARRACUDA_HOST_VIA_MODULES(sweep, __VA_ARGS__)
#endif

// The same for a call that takes no module state: the call on the host, a
// stop on a device.
#ifdef __CUDA_ARCH__
#define BARRACUDA_HOST_ONLY_CALL(...) __trap()
#else
#define BARRACUDA_HOST_ONLY_CALL(...) __VA_ARGS__
#endif

// The same for a function that returns a value of type `type`.
#ifdef __CUDA_ARCH__
#define BARRACUDA_HOST_ONLY_VALUE(sweep, type, ...) (__trap(), type{})
#else
#define BARRACUDA_HOST_ONLY_VALUE(sweep, type, ...)                               \
    ([&]() -> type {                                                              \
        const ::barracuda::model::HostCall host_call(sweep);                      \
        [[maybe_unused]] ::barracuda::model::Modules& full = host_call.modules(); \
        return __VA_ARGS__;                                                       \
    }())
#endif

// BARRACUDA_HOST_VIA_MODULES for a function that returns a value of type
// `type`: on the host the expansion of BARRACUDA_HOST_ONLY_VALUE, on a
// device the call itself.
#ifdef __CUDA_ARCH__
#define BARRACUDA_HOST_VIA_MODULES_VALUE(sweep, type, ...) \
    ([&]() -> type {                                       \
        [[maybe_unused]] auto& full = sweep;               \
        return __VA_ARGS__;                                \
    }())
#else
#define BARRACUDA_HOST_VIA_MODULES_VALUE(sweep, type, ...) \
    BARRACUDA_HOST_ONLY_VALUE(sweep, type, __VA_ARGS__)
#endif

// Parameters, or arguments, that only the device's shortcuts have
// (BARRACUDA_DEVICE_FAST, mathlib/hd.hpp): its arguments there, and nothing
// elsewhere, whose code stays as it is. A routine's declaration, its
// definition and its callers write them with a leading comma, as in
// `float* trac1_ BARRACUDA_ON_DEVICE(, const T& t)`.
#ifdef BARRACUDA_DEVICE_FAST
#define BARRACUDA_ON_DEVICE(...) __VA_ARGS__
#else
#define BARRACUDA_ON_DEVICE(...)
#endif

// After the declaration of a routine of the sweep, the overload that host code
// calls with the whole module state.
#define BARRACUDA_SWEEP_HOST(name)                                               \
    inline decltype(auto) name(::barracuda::model::Modules& m, auto&&... args) { \
        ::barracuda::model::SweepScope scope(m);                                 \
        return name(scope.sweep, std::forward<decltype(args)>(args)...);         \
    }

namespace barracuda::model {

// Whether the sweep records SWMATR's terms that only ADDDIS reads: the
// processes' coefficients (DISSC0, DISSC1, GENC0, GENC1, REDC0 and REDC1),
// the transports (TRAC0 and TRAC1) and the leak (LEAKC1). They are recorded
// on the host, as SWAN does, and in the CUDA backend's diagnostic device
// images, but not in its normal image (BARRACUDA_DEVICE_FAST, mathlib/hd.hpp)
// or its mesh image, which never run ADDDIS (the backend gives LADDS
// computations to the diagnostic image, or on a mesh to the mesh diagnostic
// image). The ECMWF drag, which WINDP1 passes GENC0 to, reads it
// only for a positive friction velocity, and SWOMPU starts the friction
// velocity it gives WINDP1 at 1.E-15, so in the sweep it never does.
// Code that both backends run records them under `if constexpr
// (kRecordAdddis)`, which leaves the host with SWAN's statements as they are.
// A check at run time would not: GCC then compiles the statements around it
// differently, and where two NaNs meet in a sum, which one it keeps can
// change.
#ifdef BARRACUDA_DEVICE_FAST
inline constexpr bool kRecordAdddis = false;
#else
inline constexpr bool kRecordAdddis = true;
#endif

}  // namespace barracuda::model
