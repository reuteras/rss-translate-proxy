# LibreTranslate's image with current Debian security updates. Upstream builds on
# a pinned python:3.11.14-slim-bookworm and does not upgrade packages in its final
# stage, so v1.10.0 shipped openssl 3.0.18-1~deb12u2 while bookworm-security had
# 3.0.22. The nightly server-bin run rebuilds this image without cache.
# Pinned to a release tag, so the version is visible, plus its digest; new
# releases arrive as Dependabot PRs.
FROM docker.io/libretranslate/libretranslate:v1.10.0@sha256:6cf78d417741c979a12ba4f9731284b1e66066dc090c8c810174a442e0926ba2

USER 0
# hadolint ignore=DL3005
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

# Python packages: upstream's venv pins versions with fixed advisories
# (Werkzeug 2.3.8, Flask 2.2.5, waitress 2.1.2, requests 2.31.0), unchanged on
# upstream main. requirements.txt (hashes, from requirements.in) replaces them;
# --no-deps keeps the rest of upstream's venv as it is, and pip check fails the
# build if a replacement breaks another package's requirements (libretranslate's
# own exact pins of these packages are the expected exceptions).
# setuptools (and the jaraco.context it vendors) is only needed to build
# packages, as are wheel and the base image's system pip; the app runs from
# /app/venv. ensurepip's bundled pip wheel only serves venv creation, which
# never happens at runtime.
COPY requirements.txt /tmp/requirements.txt
RUN /app/venv/bin/pip install --no-cache-dir --no-deps --require-hashes \
        -r /tmp/requirements.txt \
    && { /app/venv/bin/pip check > /tmp/pip-check || true; } \
    && cat /tmp/pip-check \
    && ! grep -v -e '^libretranslate ' -e '^No broken requirements' /tmp/pip-check \
    && rm -f /tmp/pip-check \
    && /app/venv/bin/pip uninstall -y setuptools \
    && /usr/local/bin/python3 -m pip uninstall -y --root-user-action=ignore \
        setuptools wheel pip \
    && rm -rf /tmp/requirements.txt /usr/local/lib/python3.11/ensurepip/_bundled

# upstream's libretranslate user
USER 1032

HEALTHCHECK --interval=60s --timeout=60s --start-period=120s --retries=3 \
    CMD ["/app/venv/bin/python", "scripts/healthcheck.py"]
