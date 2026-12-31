"""Run from the workspace root after building both native binaries."""
import hashlib
import json
import platform
from pathlib import Path
import statistics
import subprocess
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.linalg import solve, toeplitz
from scipy.signal import lfilter


def command(*args):
    return subprocess.check_output(args, text=True).splitlines()[0]


data = Path("benchmarks/air.csv").read_bytes()
assert hashlib.sha256(data).hexdigest() == (
    "8c999fa9d67e1dff475b9d0d82996f06cc5b7a2598ab359814fbb1c2f4644afd"
)
y = np.loadtxt("benchmarks/air.csv")
# Condition a dense stationary Gaussian vector on the differenced history.
# Rust uses Durbin-Levinson and solves Yule-Walker for the autocovariances.
params = subprocess.check_output(["target/release/kernel-bench", "--arima"]).splitlines()
order, seasonal, ar, ma, mean, forecast = map(json.loads, params)
delta = np.array([1.])
for lag, count in [(1, order[1]), (seasonal[3], seasonal[1])]:
    for _ in range(count):
        delta = np.convolve(delta, np.r_[1., np.zeros(lag-1), -1.])
z = np.convolve(y, delta, mode="valid") - mean
n = len(z)
impulse = np.zeros(65536)
impulse[0] = 1.
psi = lfilter(ma, ar, impulse)
assert np.max(np.abs(psi[-256:])) < 1e-12
gamma = [psi[k:] @ psi[:len(psi)-k] for k in range(n+12)]
cov = toeplitz(gamma)
pred = cov[n:, :n] @ solve(cov[:n, :n], z, assume_a="pos")
history = list(y)
for value in pred:
    history.append(value + mean - delta[1:] @ history[: -len(delta) : -1])
np.testing.assert_allclose(history[-12:], forecast, atol=1e-8, rtol=0)
months = np.lib.stride_tricks.sliding_window_view(y, 3)
base = np.ascontiguousarray(np.vstack((months[9:-3].sum(axis=1), months[:-12].T)))
s = np.vstack((np.ones(3), np.eye(3)))
projection = s @ solve(s.T @ s, s.T, assume_a="pos")
out = np.empty_like(base)
runs = {}
outputs = {}
for name, executable in (("rust", "target/release/kernel-bench"), ("clang", "target/reference")):
    lines = subprocess.check_output([executable], input=data).splitlines()
    runs[name] = list(map(int, lines[:9]))
    outputs[name] = np.array(lines[9:], dtype=float).reshape(base.shape)

runs["numpy"] = []
for run in range(10):
    start = perf_counter_ns()
    for _ in range(20_000):
        if not np.isfinite(base).all():
            raise ValueError("invalid forecast")
        np.matmul(projection, base, out=out)
    elapsed = perf_counter_ns() - start
    if run:
        runs["numpy"].append(elapsed)
outputs["numpy"] = out
checksums = {}
for name, values in outputs.items():
    np.testing.assert_allclose(values, out, rtol=0, atol=1e-9)
    np.testing.assert_allclose(values[0], values[1:].sum(axis=0), rtol=0, atol=1e-9)
    # The exact orthogonal projection of integer data lies on a quarter-unit grid.
    quarters = np.rint(values * 4).astype("<i8")
    np.testing.assert_allclose(values, quarters / 4, rtol=0, atol=1e-9)
    checksums[name] = {
        "sum": int(quarters.sum()) / 4,
        "sha256_quarter_units": hashlib.sha256(quarters.tobytes()).hexdigest(),
    }
assert all(v == checksums["rust"] for v in checksums.values())
med = {k: statistics.median(v) for k, v in runs.items()}
report = {
    "kernel": "MinT with identity covariance, 4 nodes x 130 rolling origins",
    "arima_max_abs_error": float(np.max(np.abs(np.array(forecast)-history[-12:]))),
    "calls_per_run": 20_000,
    "warmup_runs": 1,
    "host": platform.platform(),
    "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Darwin" else platform.processor() or platform.machine(),
    "rustc": command("rustc", "--version"),
    "clang": command("clang", "--version"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "runs_ns": runs,
    "median_ns": med,
    "rust_speedup": {k: med[k] / med["rust"] for k in ("numpy", "clang")},
    "checksums": checksums,
}
print(med, report["rust_speedup"], checksums["rust"])
Path("benchmarks/results.json").write_text(json.dumps(report, indent=2) + "\n")
