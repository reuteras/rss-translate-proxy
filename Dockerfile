FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

# Build stage: install a uv-managed Python (python-build-standalone) and the
# venv. Debian trixie, so the glibc matches the distroless runtime below.
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Distro security updates the base image may lag behind; libgcc-s1 is copied
# from here into the runtime image.
# hadolint ignore=DL3005
RUN apt-get update && \
    apt-get upgrade -y && \
    rm -rf /var/lib/apt/lists/*

# The Python version comes from uv's own download list, so a new uv release
# (Dependabot bumps the image above) is also how Python patch releases arrive.
ENV UV_PYTHON=3.15 \
    UV_PYTHON_INSTALL_DIR=/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock ./
# uv is only needed for this stage: bind-mount it instead of copying it
# into the image (its bundled Rust crates would otherwise ship too).
RUN --mount=type=bind,from=uv,source=/uv,target=/bin/uv \
    uv python install && \
    uv sync --frozen --no-dev && \
    mkdir -p /app/data

# Drop the parts of the interpreter the service never uses: the bundled pip
# (the venv has its own packages), Tcl/Tk, IDLE, ensurepip and C headers.
RUN set -eu; \
    py=$(echo /python/cpython-"$UV_PYTHON"-*-gnu); \
    rm -rf "$py"/include "$py"/share "$py"/lib/libtcl* "$py"/lib/tcl* \
        "$py"/lib/tk* "$py"/lib/itcl* "$py"/lib/thread* "$py"/lib/pkgconfig \
        "$py"/lib/python3.*/site-packages "$py"/lib/python3.*/ensurepip \
        "$py"/lib/python3.*/idlelib "$py"/lib/python3.*/tkinter \
        "$py"/lib/python3.*/turtledemo "$py"/lib/python3.*/lib-dynload/_tkinter.*

# Python and pydantic-core need libgcc_s, which base-nossl lacks. Stage it with
# its dpkg status entry, as distroless does, so image scanners still see it.
RUN set -eu; \
    mkdir -p /rootfs/var/lib/dpkg/status.d; \
    dpkg-query -s libgcc-s1 > /rootfs/var/lib/dpkg/status.d/libgcc-s1; \
    dpkg -L libgcc-s1 | while read -r f; do \
        if [ -f "$f" ]; then cp -a --parents "$f" /rootfs; fi; \
    done

COPY app.py worker.py config.yaml ./

# Runtime: distroless base-nossl, i.e. glibc, CA certificates and tzdata, with
# no shell, apt, coreutils or OpenSSL. python-build-standalone links its own
# OpenSSL, SQLite, zlib, libffi, etc. statically.
FROM gcr.io/distroless/base-nossl-debian13:latest@sha256:f21fdfe4ede467d9ea8a6caaec1f8381ea4502243a3e8bb1c43df80c6fbaaeae

COPY --from=build /rootfs/ /
# The venv's python is a symlink to the interpreter, so it must keep its path.
COPY --from=build /python /python
COPY --from=build --chown=1000:1000 /app /app

WORKDIR /app
ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8086/healthz')"]

# Same uid as before, so existing ./data bind mounts keep working. distroless
# has no passwd entry for it, which Python and uvicorn don't need.
USER 1000:1000

EXPOSE 8086
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8086"]
