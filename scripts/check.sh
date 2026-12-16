#!/usr/bin/env bash
set -Eeuo pipefail
export LC_ALL=C UV_LINK_MODE=copy
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
timeout --kill-after=10s 5m uv lock --check
timeout --kill-after=10s 12m uv sync --locked
timeout --kill-after=10s 5m uv run --locked --no-sync ruff check .
timeout --kill-after=10s 5m uv run --locked --no-sync ruff format --check .
timeout --kill-after=10s 5m uv run --locked --no-sync mypy src
timeout --kill-after=10s 10m uv run --locked --no-sync pytest -q --cov=loto_rl
