FROM ghcr.io/astral-sh/uv:0.13.14@sha256:c27ad011934a5ce853963fef628d402706dac38f6621bf9ccdae416e8fb225e8 AS uv

# Build stage: install a uv-managed Python (python-build-standalone) and the
# venv. python-build-standalone and the manylinux wheels target an old glibc,
# so they run on the newer glibc of the Wolfi runtime below.
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Distro security updates the base image may lag behind (build stage only).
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

COPY app.py worker.py config.yaml ./

# Runtime: Chainguard's Wolfi-based glibc-dynamic, i.e. glibc, libgcc, CA
# certificates and tzdata, with no shell, package manager or coreutils. Wolfi
# ships upstream fixes quickly, so scanners report far fewer CVEs than for the
# Debian-based distroless images. python-build-standalone links its own
# OpenSSL, SQLite, zlib, libffi, etc. statically.
FROM cgr.dev/chainguard/glibc-dynamic:latest@sha256:4f076ea9e26eb05353ab8aa0af7c43f0f6086152a52dc30b212dbdd7147565c3 AS runtime

# The venv's python is a symlink to the interpreter, so it must keep its path.
COPY --from=build /python /python
COPY --from=build --chown=1000:1000 /app /app

WORKDIR /app
ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Same uid as before, so existing ./data bind mounts keep working. The image
# has no passwd entry for it, which Python and uvicorn don't need.
USER 1000:1000

# Worker image (compose builds it with `target: worker`). Its healthcheck lives
# here rather than in docker-compose.yml: podman-compose rewrites a compose
# healthcheck into `/bin/sh -c ...`, and this image has no shell. The exec
# form below is kept as-is by both Docker and podman. See heartbeat_ok in
# worker.py.
FROM runtime AS worker
HEALTHCHECK --interval=60s --timeout=10s --start-period=60s --retries=3 \
  CMD ["python", "worker.py", "--healthcheck"]
CMD ["python", "worker.py"]

# Web app: the last stage, so it is the default build target.
FROM runtime AS app
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8086/healthz')"]

EXPOSE 8086
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8086"]
