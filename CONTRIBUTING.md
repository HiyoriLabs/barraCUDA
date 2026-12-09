# Contributing to BarraCUDA

Thank you for helping. BarraCUDA makes one promise: the same output files as
SWAN 41.51, byte for byte. Most of the rules below exist to keep it.

## Before you start

- Follow [`docs/DEVELOPING.md`](docs/DEVELOPING.md) to set up and to run the
  checks.
- Open an issue before a large change, so the approach is agreed before the
  code is written.

## Parity rules

These are not negotiable:

- **No fast-math.** Never compile with `-ffast-math`, `--use_fast_math` or
  anything that implies them.
- **No fused multiply-add.** The host compiles with `-ffp-contract=off`, the
  device with `--fmad=false`, its device link with `-Xnvvm=-fma=0`, and
  ported code never calls `fma`.
- **No reordered floating-point reductions.** Sum in Fortran's loop order, on
  one thread, and never with floating-point atomics.
- **One math library.** Every transcendental function goes through the
  correctly rounded math shim, on the host and on the device.
- **A test for every change.**

An output that differs from the reference by a single byte is a bug, even
when the difference is far below SWAN's own floating-point noise. Find the
first divergence and fix the port. Never loosen the comparison instead.

## Pull requests

- Change `main` only through a pull request, which needs the owner's
  approval ([`.github/CODEOWNERS`](.github/CODEOWNERS)) before it merges.
- Keep each pull request to one reviewable change. When a change builds on
  another open pull request, stack it on that branch.
- Write the title in the imperative, like a commit message: "Add the triad
  source term", not "Added the triad source term".
- Describe the change under **Summary**, **Verification** and **Scope**.
- Explain in each commit message why the change is needed.
- Enable the Git hooks with `git config core.hooksPath tools/hooks`, and let
  them run. Never use `--no-verify`; fix a faulty hook instead.
- Keep the coverage floors in
  [`docs/coverage-policy.md`](docs/coverage-policy.md).

## Licence

BarraCUDA is derived from SWAN and is licensed under GPL-3.0-or-later. By
contributing, you agree to license your contribution under GPL-3.0-or-later.
Contribute only work that you have the right to license that way.
