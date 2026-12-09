# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The parity toolchain: the reference SWAN build and the port compile here, so
# both use the same compilers and Fortran runtime. Python tools and the CUDA
# toolkit come from the hash-locked requirements through tools/bootstrap.py.
FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

# Ubuntu drops superseded versions from the archive, so these pins can stop
# resolving. Bump them deliberately, then rebuild and rerun the parity suite.
ARG GCC_VERSION=13.3.0-6ubuntu2~24.04.1
# The reference build formats its output files with this runtime.
ARG LIBGFORTRAN_VERSION=14.2.0-4ubuntu2~24.04.1
ARG CMAKE_VERSION=3.28.3-1build7
ARG NINJA_VERSION=1.11.1-2
ARG VALGRIND_VERSION=1:3.22.0-0ubuntu3
# NetCDF output (BARRACUDA_NETCDF): the C library for the port, and the
# Fortran library for the reference.
ARG NETCDF_VERSION=1:4.9.2-5ubuntu4
ARG NETCDF_FORTRAN_VERSION=4.6.0+really4.5.4+ds-3build2

ENV PIP_NO_CACHE_DIR=1
COPY .python-version .gcc-version /opt/barracuda/
RUN gcc="$(cat /opt/barracuda/.gcc-version)" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3 python3-venv \
        "gcc-${gcc}=${GCC_VERSION}" "g++-${gcc}=${GCC_VERSION}" "gfortran-${gcc}=${GCC_VERSION}" \
        "libgfortran5=${LIBGFORTRAN_VERSION}" "cmake=${CMAKE_VERSION}" \
        "ninja-build=${NINJA_VERSION}" "valgrind=${VALGRIND_VERSION}" \
        "libnetcdf-dev=${NETCDF_VERSION}" "libnetcdff-dev=${NETCDF_FORTRAN_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && for tool in gcc g++ gcov gfortran; do ln -s "/usr/bin/${tool}-${gcc}" "/usr/local/bin/${tool}"; done \
    && test "$(python3 -c 'import platform; print(platform.python_version())')" = "$(cat /opt/barracuda/.python-version)" \
    && mkdir -p /workspaces/barraCUDA/.venv /workspaces/barraCUDA/build \
    && chown -R 1000:1000 /workspaces/barraCUDA

WORKDIR /workspaces/barraCUDA
USER 1000:1000
