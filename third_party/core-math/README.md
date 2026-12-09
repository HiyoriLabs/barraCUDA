# CORE-MATH

The correctly rounded transcendental functions of BarraCUDA's math shim
(`src/mathlib/`), from the [CORE-MATH](https://core-math.gitlabpages.inria.fr/)
project. The files here are unmodified copies from commit
`d4f457c7e66216e6bb85ca6a60bb4ebba17420e0`, which the `upstream-sources`
release holds as `core-math-d4f457c7e66216e6bb85ca6a60bb4ebba17420e0.tar.gz`
(SHA-256 `7d78b28ea41ee86f5d4701fb79a7b2ed3b51c19a1df5d6953ed6df5aebd2f61e`).
The source archive is held in `HiyoriLabs/barraCUDA`.
`LICENSE` is CORE-MATH's MIT licence.

They are the functions that the reference SWAN calls, plus `hypot` for its
`cabs`:

| Precision | Functions |
|---|---|
| binary32 | `acosf`, `asinf`, `atanf`, `atan2f`, `cosf`, `coshf`, `expf`, `logf`, `log10f`, `powf`, `sinf`, `sinhf`, `tanf`, `tanhf` |
| binary64 | `atan2`, `cos`, `hypot`, `log`, `pow`, `sin` |

Each `.c` file defines one function, `cr_<name>`; the `.h` files are the
headers its directory's file includes. `src/mathlib/CMakeLists.txt` compiles
them for the host, and from patched copies for the device (see
[The device](#the-device)). `tests/differential/mathlib/` checks that each
result is correctly rounded, and `tests/gpu/mathlib/` that the device's
results equal the host's.

The shim composes SWAN's other math calls from these instead of taking more
of CORE-MATH: `sincosf` and `sincos` call `sin` and `cos`, `cabs` calls
`hypot`, and `lroundf` and `lround` are exact.

## Known issue

On 26 of the worst cases in its own `atan2.wc`, all with `y/x` near `2^-50`,
CORE-MATH's `atan2` cannot decide the rounding, and it prints a message and
calls `exit`; on the device it traps instead. SWAN calls the double `atan2`
only in `SINTRP`, on single-precision values, which these 53-bit inputs are
not.

## Updating

Keep the files unmodified. To move to another commit, have the
`upstream-sources` workflow archive it, pin it in `third_party/sources.json`,
then replace the files from the new archive, carry
`src/mathlib/core_math_device.patch` over to them as its opening lines
describe, and run the differential and GPU tests:

```bash
commit=<full SHA>
gh release download upstream-sources -R HiyoriLabs/barraCUDA \
  --pattern "core-math-$commit.tar.gz" -D build/scratch
tar -xzf "build/scratch/core-math-$commit.tar.gz" -C third_party/core-math \
  --strip-components=1 "core-math-$commit/LICENSE" \
  $(cd third_party/core-math && find src -type f | sed "s|^|core-math-$commit/|")
```

## The device

`barracuda_mathlib_device` compiles these same functions for the device. The
build copies `src/` into the build tree and applies
`src/mathlib/core_math_device.patch` to the copies, so the files here stay as
upstream wrote them and every difference is in the patch, which says why each
kind of change is needed. Each copy first includes
`src/mathlib/core_math_device.cuh`, the device's versions of what CORE-MATH
takes from the C library and from GCC.
