# ---------------------------------------------------------------------------
# IPR Modal execution image.
#
# This is the gVisor base image that `ipr.modal_app.sandbox` runs untrusted
# candidate patches inside when grading real R2E-Gym / SWE-bench Verified suites.
# It is deliberately minimal: python + git + the pytest toolchain, nothing that
# grants the candidate a network or a way to phone home (the sandbox itself is
# launched with `block_network=True`, a tmpfs /work, and a wall-clock + CPU cap).
#
# The candidate's OWN repo deps are provided by the per-task R2E-Gym docker_image
# at grade time; this base only needs to run the tiny suite driver + pytest.
#
# Build (only needed for the REAL Modal run — the offline localgym path uses the
# local subprocess runner and never touches Docker):
#
#     docker build -t ipr-sandbox:latest .
#
# Or let Modal build it from this file:
#
#     image = modal.Image.from_dockerfile("Dockerfile")
#
# `ipr.modal_app.sandbox._ensure_modal_app()` currently uses a debian-slim image
# by default; point IPR_MODAL_IMAGE / the loader at this tag to grade real
# repo suites (which need pytest) rather than the single-module localgym driver.
# ---------------------------------------------------------------------------
FROM python:3.12-slim

# Pin an unbuffered, quiet, no-.pyc runtime so sandbox logs stream cleanly.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git: R2E-Gym tasks materialise a repo snapshot + apply the gold/test patch.
# ca-certificates: TLS for the (build-time only) HF/pip pulls.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The pytest toolchain used to grade real suites. Kept small and version-pinned
# loosely; the per-task image supplies the repo's own dependencies.
RUN pip install \
        "pytest>=8.0" \
        "pytest-timeout>=2.3" \
        "hypothesis>=6.100"

# gVisor runs the driver here; the sandbox remounts /work as tmpfs at runtime.
WORKDIR /work

# Non-root by default — the candidate code never needs privilege.
RUN useradd --create-home --uid 1000 runner || true
USER runner

# No ENTRYPOINT/CMD: the sandbox drives execution explicitly
# (`python3 /work/driver.py`), so the image stays a passive, read-only base.
