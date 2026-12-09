# Working in this repository

This is the shared policy for coding agents. Procedures live in
[`docs/DEVELOPING.md`](docs/DEVELOPING.md); contribution rules in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## The parity contract

BarraCUDA must produce byte-identical output files and identical iteration
counts to a reference SWAN 41.51 built on the same machine. Every change
keeps that contract:

- The reference is upstream SWAN built with GCC 13.3.0 (`gfortran-13`),
  `-ffp-contract=off -fno-fast-math -finit-local-zero`, no FMA-enabling
  `-march`, and every math-library call served by our correctly rounded math
  shim. A local variable that SWAN reads before setting it is therefore zero,
  and the port starts it at zero too.
- The host port builds with `g++-13`, `-ffp-contract=off -fno-fast-math`.
  The device port builds with CUDA 13.5 `nvcc`, `--fmad=false
  -prec-div=true -prec-sqrt=true -ftz=false`, and never `--use_fast_math`.
  Its device link optimises with `-Xnvlink -Xnvvm=-fma=0`.
- Ported code evaluates in the order gfortran emits: single-precision
  literals stay single precision (`0.1f`), integer powers expand exactly as
  the reference expands them, and every floating-point reduction runs in
  Fortran loop order on one thread. No floating-point atomics.
- Comparisons normalise only wall-clock timestamps, run dates and the
  executable and version banner, through one tested rule set.
- The comparison with a stock SWAN build is a report, not a test.

When an output differs, find the first diverging iteration, sweep, point and
bin, and fix the port. Never change the reference, the comparison or the
corpus to make a case pass.

## Design

Follow SOLID without adding abstractions the change does not need. Add an
abstraction only when it has two implementations or is a test seam.

- All numerics live in `__host__ __device__` functions shared by both
  backends. The CPU and CUDA backends differ only in scheduling and memory.
- SWAN's module globals and `SAVE` state become explicit, trivially copyable
  structs.
- Source terms see a view of one point, not the whole model. Writers see
  output quantities, not solver internals.
- Device code dispatches with a `switch` on configuration enums, not with
  virtual calls.
- The solver depends on ports (`ComputeBackend`, `FileSystem`, `Clock`,
  `PrintLog`). The `bcuda` application wires the real implementations; tests
  use fakes.
- Kernels stay thin wrappers around shared functions, because coverage cannot
  see inside device code.

Remove stale and dead code. When code looks dead, first confirm nothing
reaches it, then propose its removal instead of deleting it silently.

## Tools

Run every lint, build and test command through
`python3 tools/bootstrap.py run --component <component> -- <command>`, so it
uses this checkout's pinned tools. Change a tool's version by editing its pin
and regenerating the locks, as [`docs/DEVELOPING.md`](docs/DEVELOPING.md)
describes.

## Tests and coverage

Every change comes with tests: unit tests through the module's ports, and
integration tests at the seams it touches. Add a regression test for each
bug fix and, where practical, confirm it fails without the fix.

Preserve required CI checks and the coverage floors in
[`docs/coverage-policy.md`](docs/coverage-policy.md). Never lower a floor,
narrow what is measured, or add an exclusion to make a check pass.

## Upstream code and data

- SWAN is GPL-3.0-or-later, and so is BarraCUDA. Keep attribution in
  [`NOTICE`](NOTICE) current when you add third-party code.
- Upstream tarballs, test cases and bathymetry are not committed. They come
  from the `upstream-sources` release, checked against their recorded
  SHA-256s.
- Commit only code and data you have the right to license under
  GPL-3.0-or-later.

## Collaboration

- Name branches `<name>/<topic>`, and stage named paths, not scratch files.
- Keep each pull request to one reviewable change, with an imperative title
  and Summary, Verification and Scope sections. Stack dependent changes.
- Maintainers merge pull requests. Never merge, enable auto-merge or bypass
  branch protection.
- Enable the Git hooks in each clone with
  `git config core.hooksPath tools/hooks`. Never bypass them with
  `--no-verify`; fix a faulty hook instead.
- Commit messages explain why the change was needed and any rejected
  approach.

Write concise, plain-language explanations. Comments explain non-obvious
reasons. Keep `docs/DEVELOPING.md` procedural: put investigations, rationale
and results in the issue or pull request instead.
