# Dockerfile -- the single image every Nextflow task runs in (Docker by
# default, or Apptainer via `-profile apptainer`). Built from the fisseqmono workspace root,
# which holds the shared fisseq-common package and the one uv.lock:
#
#   docker build -f packages/fisseq-embeddings-pipeline/Dockerfile -t fisseq-embeddings-pipeline .
#
# One CUDA-capable base serves CPU-only stages too (simpler to build/publish
# as one artifact); revisit splitting into a CPU + GPU image later if the
# pull cost matters in practice.
#
# Stages: `base` (CUDA, apt, uv) under everything; `venv` builds the uv
# dependency venv; the final stage copies it in. The builder stage exists to
# split the image into layers of ~1 GB or less (compressed): the Fowler
# cluster's route to ghcr's blob CDN drops long downloads, a layer can't
# resume, and the uv venv was a ~4 GB layer that never came through. It ends
# by moving its largest directories out to /layers/<group>/<same absolute
# path>, and the final stage copies each group back to that path as its own
# layer. If a group grows well past 1 GB, split it again.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base

# ca-certificates/git: needed by the uv project install below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# uv as a standalone static binary (Astral's own published image), not via
# `pip install uv` -- this needs no system Python/pip pre-installed at all,
# since uv provisions its own Python interpreter itself (confirmed
# empirically: `uv sync` pulls a managed CPython even with only an
# incompatible system Python on PATH). ubuntu22.04 (jammy)'s own apt
# archives only carry Python 3.10 by default (3.11 needs a backport/PPA,
# and neither satisfies pyproject.toml's `requires-python = ">=3.13"`
# regardless) -- rather than fight that, let uv manage the interpreter
# version explicitly, which is what actually determines what runs at
# container run time anyway (see the ENV PATH line below).
# Pinned, not :latest: a new uv release would change this layer and so invalidate every cached
# layer below it (the whole image) on the next CI build. Bump it deliberately.
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /uvx /usr/local/bin/
# Put that managed interpreter somewhere every user can read. By default uv
# installs it under /root/.local/share/uv/python/, and .venv/bin/python is
# only a symlink into there -- so every task failed with "python:
# Permission denied" whenever the container ran as a non-root user, which
# Apptainer always does and docker does under nextflow.config's
# `-u $(id -u):$(id -g)`.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python

# ── uv dependency venv ──────────────────────────────────────────────────────
# The Python environment lives in the workspace at /opt/fisseqmono (its .venv).
FROM base AS venv
WORKDIR /opt/fisseqmono

# .python-version (pins 3.13, not just pyproject.toml's open-ended
# `>=3.13`) has to be copied in before the first `uv sync` -- caught by a
# real `docker build`: without it, uv has nothing here to prefer 3.13 over
# any other >=3.13 interpreter, so it silently resolved the newest one it
# could fetch instead (3.14 as of this build) -- which turned out to be
# genuinely incompatible: Hydra 1.3.x's `get_args_parser()` crashes on
# Python 3.14's stricter argparse `_check_help` (`TypeError: argument of
# type 'LazyCompletionHelp' is not a container or iterable`), breaking
# every single stage's `python -m fisseq_embeddings_pipeline.<module>`
# invocation outright, not just `--help`. Confirmed fixed by copying
# .python-version in before either `uv sync` call below, restoring 3.13.
#
# Dependencies-only layer, cached independently of source changes: the workspace definition
# (root pyproject.toml, uv.lock and every member's pyproject.toml) and nothing else.
# --package installs this pipeline's dependencies only; --no-install-workspace leaves out the
# workspace members themselves (hatchling needs their src/ and README.md, not copied yet);
# --no-dev excludes the root dev group (tests, docs, linters) -- every process runs
# `python -m fisseq_embeddings_pipeline.<module>` directly, never `pytest`/`ruff`.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/fisseq-common/pyproject.toml packages/fisseq-common/
COPY packages/fisseq-data-pipeline/pyproject.toml packages/fisseq-data-pipeline/
COPY packages/fisseq-embeddings-pipeline/pyproject.toml packages/fisseq-embeddings-pipeline/
COPY packages/fisseqborn/pyproject.toml packages/fisseqborn/
RUN uv sync --frozen --no-dev --package fisseq-embeddings-pipeline --no-install-workspace

# Split the venv for the final stage's layers (header). Each argument is
# `<group>=<path> ...`: those paths move to /layers/<group><path>; a path a
# wheel no longer installs is skipped, leaving its group smaller. Groups are
# bins packed to ~0.7-1 GB compressed each, not tidy categories (measured:
# `tar -c <paths> | gzip | wc -c` inside the image); repack them when a torch
# change moves the sizes. The uv cache stays behind in this stage.
RUN sp=/opt/fisseqmono/.venv/lib/python3.13/site-packages \
    && for spec in \
        "venv-torch=${sp}/torch" \
        "venv-cudnn=${sp}/nvidia/cudnn ${sp}/nvidia/nvshmem" \
        "venv-nvidia-a=${sp}/nvidia/cublas ${sp}/nvidia/nccl ${sp}/nvidia/cufft" \
        "venv-nvidia-b=${sp}/nvidia/cusparselt ${sp}/nvidia/cusparse ${sp}/nvidia/cusolver ${sp}/triton"; do \
        group="${spec%%=*}"; mkdir -p "/layers/${group}"; \
        for path in ${spec#*=}; do \
            [ -e "${path}" ] || continue; \
            mkdir -p "/layers/${group}$(dirname "${path}")"; \
            mv "${path}" "/layers/${group}${path}"; \
        done; \
    done

# ── Final image ─────────────────────────────────────────────────────────────
# One COPY per group, each its own layer, back at its original path; then
# what's left of the tree.
FROM base
COPY --from=venv /opt/uv-python /opt/uv-python
COPY --from=venv /layers/venv-torch/ /
COPY --from=venv /layers/venv-cudnn/ /
COPY --from=venv /layers/venv-nvidia-a/ /
COPY --from=venv /layers/venv-nvidia-b/ /
COPY --from=venv /opt/fisseqmono /opt/fisseqmono
WORKDIR /opt/fisseqmono

# Now fisseq-common and the pipeline itself -- the deps layer above stays cached across
# source-only changes. dinov2 needs no separate vendoring/installation step
# here: it's vendored as pure-torch source directly under
# src/fisseq_embeddings_pipeline/vendor/dinov2/ (see that directory's
# VENDORED_FROM.md for why and what), so it's part of this package and
# installs with it -- no xformers/cuml/git-dependency wrangling needed.
COPY packages/fisseq-common/README.md packages/fisseq-common/
COPY packages/fisseq-common/src/ packages/fisseq-common/src/
COPY packages/fisseq-embeddings-pipeline/README.md packages/fisseq-embeddings-pipeline/
COPY packages/fisseq-embeddings-pipeline/src/ packages/fisseq-embeddings-pipeline/src/
RUN uv sync --frozen --no-dev --package fisseq-embeddings-pipeline --no-editable

# `uv sync` installs into a project-local .venv/, not any system Python --
# put it on PATH so the bare `python -m fisseq_embeddings_pipeline.<module>`
# every task's script invokes actually resolves there.
ENV PATH="/opt/fisseqmono/.venv/bin:${PATH}"

ENTRYPOINT []
