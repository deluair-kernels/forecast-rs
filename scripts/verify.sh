#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print -quit | grep -q .; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
uv run --no-project --python 3.12 --with scipy python benchmarks/check.py
