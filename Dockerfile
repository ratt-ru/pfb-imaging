# uv is a named stage, not `COPY --from=<image>`, because Dependabot only reads
# FROM lines; .github/dependabot.yml bumps it. Keep it no older than the uv that
# writes uv.lock, since `uv export --locked` below re-checks the lock with it.
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

# One base per architecture, picked by buildx's TARGETARCH ("amd64" or
# "arm64"), each on a Python ci.yml tests on that architecture: arm64 on 3.14
# (the aarch64 leg), amd64 on 3.11. Needs BuildKit (buildx, or docker >= 23):
# the legacy builder rejects `FROM base-${TARGETARCH}`.
FROM python:3.11-slim AS base-amd64
FROM python:3.14-slim AS base-arm64
FROM base-${TARGETARCH}

# Set automatically by buildx; redeclared to use it inside this stage.
ARG TARGETARCH

# Which extras to install, as `uv export` flags. Empty picks the default for
# the architecture: `full` plus `casacore` on amd64, `full` only on arm64, as
# ci.yml's legs do. python-casacore has no aarch64 wheel, and its source build
# links the distro's libcasa_python3, which Debian builds for its own Python
# (3.13): in this image's Python 3.14, `import casacore.tables` segfaults.
# Override to build a lean amd64 image without casacore:
#   --build-arg PFB_EXTRAS="--extra full"
ARG PFB_EXTRAS=""

WORKDIR /app

COPY --from=uv /uv /uvx /usr/local/bin/

# Any `git+` line in the `uv export` below would need git here; there are none
# since meerkat-beams came from PyPI, so the image has no git.
#
# On arm64 some dependencies have no manylinux aarch64 wheel and are compiled
# from sdist during the install below:
#   ducc0            scikit-build-core + nanobind/pybind11 -> cmake, C++17
#   python-lzf       tiny C extension -> C compiler         (via xarray-kat)
# amd64 gets ducc0 as a wheel and needs only gcc, so cmake is arm64-only.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc build-essential curl \
    && if [ "$TARGETARCH" = "arm64" ]; then \
         apt-get install -y --no-install-recommends cmake ninja-build pkg-config ; \
       fi \
    && rm -rf /var/lib/apt/lists/*

# ducc0's CMakeLists defaults DUCC0_ARCH_FLAGS to -march=native for every
# non-MSVC target, which in a container bakes the *builder's* microarchitecture
# into the image. On GB10 (Cortex-X925 + Cortex-A725 big.LITTLE) `native` also
# resolves against whichever core the compiler happens to land on. Pin a
# portable baseline -- ducc0 keeps its NEON paths at armv8.2-a. Override with
# --build-arg DUCC0_ARCH_FLAGS=-mcpu=cortex-x925 for a machine-specific image.
ARG DUCC0_ARCH_FLAGS=-march=armv8.2-a
ENV CMAKE_ARGS="-DDUCC0_ARCH_FLAGS=${DUCC0_ARCH_FLAGS}"

# Install the locked dependencies first, so both architectures get the versions
# CI tested rather than resolving independently (with prerelease="allow" and the
# xarray-ms/arcae alpha lines, two fresh resolves can differ), and this layer
# stays cached until uv.lock changes. Then the package itself, without
# re-resolving. --locked fails the build if uv.lock is stale. The lock is
# universal, so one export serves both base Pythons; it pins Python packages
# only, and the arm64 source builds above still use the system toolchain.
COPY pyproject.toml uv.lock ./
RUN extras="${PFB_EXTRAS}" \
    && if [ -z "$extras" ]; then \
         if [ "$TARGETARCH" = "arm64" ]; then extras="--extra full"; \
         else extras="--extra full --extra casacore"; fi ; \
       fi \
    && uv export --locked --no-dev $extras --no-emit-project --no-header -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# LICENSE is required by pyproject's license-files glob.
COPY README.md LICENSE ./
COPY src/ src/
RUN uv pip install --system --no-cache --no-deps .

# CASA measures data. python-casacore needs it at runtime, and the copy bundled
# in its wheel goes stale. Skipped when the image was built without the casacore
# extra, as the arm64 image is. An installed casacore that cannot load
# its tables module fails the build: `import casacore` alone succeeds even
# when the bindings segfault on first use. The rc file is not /root/.casarc:
# hip-cargo runs docker/podman as the calling user (HOME=/) and apptainer as
# the user, and neither can read /root. casacore also reads the files listed in
# CASARCFILES, so point that at a world-readable one.
ENV CASARCFILES=/opt/measures/casarc
# For the same reason matplotlib cannot create its cache under HOME=/ and warns
# on every import; /tmp is writable for any user.
ENV MPLCONFIGDIR=/tmp/matplotlib
RUN if python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('casacore') is None)"; then \
      python -c "import casacore.tables" \
      && mkdir -p /opt/measures \
      && curl -sSL --disable-epsv --max-time 300 \
           ftp://ftp.astron.nl/outgoing/Measures/WSRT_Measures.ztar \
           -o /tmp/WSRT_Measures.ztar \
      && tar xzf /tmp/WSRT_Measures.ztar -C /opt/measures \
      && rm /tmp/WSRT_Measures.ztar \
      && echo "measures.directory: /opt/measures" > /opt/measures/casarc \
      && chmod -R a+rX /opt/measures ; \
    fi

# So that TBB is visible to numba. Only meaningful on amd64 (python 3.11, see
# the base stages): the tbb package is x86_64-only (no aarch64 wheel, no
# sdist), so on arm64 it is not installed and pfb_imaging selects numba's
# OpenMP layer instead. Harmless either way.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages

# Build-time smoke test. Importing pfb_imaging is where the threading-layer
# selection and the TBB ctypes load happen, so a broken arm64 image fails here
# rather than on a user's first run.
RUN pfb --help > /dev/null \
    && python -c "import os, platform, pfb_imaging; \
print(platform.machine(), 'NUMBA_THREADING_LAYER =', os.environ['NUMBA_THREADING_LAYER'])"

# Make CLI available
CMD ["pfb", "--help"]
