#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print -quit | grep -q .; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
junk=$(git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$' || true)
if [[ -n "$junk" ]]; then
    printf 'Tracked runner artifacts\n%s\n' "$junk" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
case "$(uname -m)" in
  arm64|aarch64) native=-mcpu=native ;;
  *) native=-march=native ;;
esac
clang -std=c11 -O3 "$native" -ffp-contract=fast -pthread -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
"$python_bin" benchmarks/check.py "$native"
