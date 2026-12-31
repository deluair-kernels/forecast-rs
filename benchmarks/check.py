"""Run from the repository root via scripts/verify.sh."""

import hashlib
import io
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import statsmodels
from scipy.linalg import cholesky, solve, solve_triangular, toeplitz
from scipy.signal import lfilter
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters._exponential_smoothers import (
    HoltWintersArgs,
    holt_add_dam,
)
from statsmodels.tsa.seasonal import STL

TOL = 1e-10
RUST = "target/release/kernel-bench"
CLI = "target/release/forecast-cli"


def command(*args):
    return subprocess.check_output(args, text=True).splitlines()[0]


def compare(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL, equal_nan=False)
    return float(np.max(np.abs(np.asarray(a) - b)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stationary(order, seasonal, ar, ma, series):
    delta = np.array([1.0])
    for lag, count in [(1, order[1]), (seasonal[3], seasonal[1])]:
        for _ in range(count):
            delta = np.convolve(delta, np.r_[1.0, np.zeros(lag - 1), -1.0])
    z = np.convolve(series, delta, mode="valid")
    impulse = np.zeros(65536)
    impulse[0] = 1.0
    psi = lfilter(ma, ar, impulse)
    assert np.max(np.abs(psi[-256:])) < 1e-12
    gamma = [psi[k:] @ psi[: len(psi) - k] for k in range(len(z) + 12)]
    return delta, z, toeplitz(gamma)


def validation(y, agriculture):
    rows = iter(
        map(json.loads, subprocess.check_output([RUST, "--validate"]).splitlines())
    )
    errors = {}
    for name, series in [("air_exact_sarima", y), ("ff49_exact_refit", agriculture)]:
        delta, z, cov = stationary(*(next(rows) for _ in range(4)), series)
        mean, forecast = next(rows), next(rows)
        n = len(z)
        pred = cov[n:, :n] @ solve(cov[:n, :n], z - mean, assume_a="pos")
        history = list(series)
        for value in pred:
            history.append(value + mean - delta[1:] @ history[: -len(delta) : -1])
        errors[name] = compare(history[-12:], forecast)
        lower = cholesky(cov[:n, :n], lower=True)
        errors[name + "_innovations"] = compare(
            next(rows), solve_triangular(lower, z - mean, lower=True)
        )
    for period in (3, 12):
        parts = STL(y, period=period, seasonal=11).fit()
        errors[f"stl_{period}"] = compare(
            next(rows), np.array([parts.trend, parts.seasonal, parts.resid])
        )
    months = np.lib.stride_tricks.sliding_window_view(y, 3)
    base = np.vstack((months[9:-3].sum(axis=1), months[:-12].T))
    s = np.vstack((np.ones(3), np.eye(3)))
    projected = s @ solve(s.T @ s, s.T @ base, assume_a="pos")
    errors["mint_redundant_column"] = compare(next(rows), projected.ravel())
    delta, z, cov = stationary(*(next(rows) for _ in range(4)), y[12:])
    x = np.convolve(y[:-12], delta, mode="valid")[:, None]
    if next(rows):
        x = np.column_stack((x, np.ones(len(x))))
    n = len(x)
    lower = cholesky(cov[:n, :n], lower=True)
    x = solve_triangular(lower, x, lower=True)
    reg = OLS(solve_triangular(lower, z, lower=True), x).fit()
    errors["arimax_aliases"] = compare(next(rows), [reg.params[0], 0.0, 0.0])
    ids = np.arange(n) // 12
    for key, ref in [
        ("Classical", reg.bse),
        ("HC0", reg.HC0_se),
        ("HC1", reg.HC1_se),
        ("HC2", reg.HC2_se),
        ("HC3", reg.HC3_se),
        ("HAC4", reg.get_robustcov_results(cov_type="HAC", maxlags=4).bse),
        ("CRV1", reg.get_robustcov_results(cov_type="cluster", groups=ids).bse),
    ]:
        errors[key] = compare(next(rows), ref)
    pinv = np.linalg.pinv(x)
    for power in (0.5, 1):
        changes = []
        for g in np.unique(ids):
            mask = ids == g
            d, u = np.linalg.eigh(np.eye(mask.sum()) - x[mask] @ pinv[:, mask])
            adj = (u * d ** (-power)) @ u.T
            changes.append(pinv[:, mask] @ adj @ reg.resid[mask])
        factor = 1 if power == 0.5 else (len(changes) - 1) / len(changes)
        errors[f"CRV{2 if power == 0.5 else 3}"] = compare(
            next(rows), np.sqrt(factor * np.sum(np.square(changes), axis=0))
        )
    seed = 42
    indices = []
    for _ in range(512 * n):
        seed = (6364136223846793005 * seed + 1442695040888963407) % (2**64)
        indices.append(seed * n // 2**64)
    boot = reg.resid[indices].reshape(512, n) @ pinv.T
    errors["residual_bootstrap"] = compare(next(rows), boot.std(axis=0, ddof=1))
    q = acorr_ljungbox(reg.resid, lags=[12]).lb_stat.iloc[0]
    errors["ljung_box"] = compare(next(rows), q)
    return errors


def benchmark(panel, grid):
    m, n = panel.shape
    workers = 4
    payload = io.StringIO()
    np.savetxt(payload, panel, fmt="%.17g")
    np.savetxt(payload, grid, fmt="%.17g")
    runs, outputs = {}, {}
    for threads in [workers, 1]:
        header = f"{n} {m} {len(grid)} {threads}\n"
        data = (header + payload.getvalue()).encode()
        for engine, exe in (("rust", RUST), ("clang", "target/reference")):
            name = engine if threads == workers else engine + "_serial"
            lines = subprocess.check_output([exe], input=data).splitlines()
            runs[name] = list(map(int, lines[:9]))
            outputs[name] = np.array(lines[9:], dtype=float).reshape(m, -1)

    # Call statsmodels' compiled fitting objective directly, with fixed initial states.
    args = [
        HoltWintersArgs(
            np.array([1, 1, 0, 0, 0, 1], dtype=np.int64),
            np.array([0.0, 0.0, 0.0, y[0], 0.0, 1.0]),
            np.tile([0.0, 1.0], (3, 1)),
            y,
            0,
            n,
            False,
        )
        for y in panel
    ]
    out = np.empty((m, len(grid)))

    def statsmodels_kernel():
        for i, state in enumerate(args):
            for j, params in enumerate(grid):
                e = holt_add_dam(params, state)
                out[i, j] = e @ e

    # Transfer function from observations to errors with initial level y[0].
    centered = panel - panel[:, :1]
    filters = [
        ([1, -1], [1, a - 1])
        if b == 0
        else ([1, -1 - p, p], [1, a + p * a * b - 1 - p, p * (1 - a)])
        for a, b, p in grid
    ]

    def scipy_kernel():
        for j, (num, den) in enumerate(filters):
            e = lfilter(num, den, centered)
            out[:, j] = np.einsum("ij,ij->i", e, e)

    for name, kernel in (("statsmodels", statsmodels_kernel), ("scipy", scipy_kernel)):
        runs[name] = []
        for run in range(10):
            start = perf_counter_ns()
            kernel()
            elapsed = perf_counter_ns() - start
            if run:
                runs[name].append(elapsed)
        outputs[name] = out.copy()
    med = {k: statistics.median(v) for k, v in runs.items()}
    reference = outputs["rust"]
    checks = {}
    for k, values in outputs.items():
        assert np.isfinite(values).all() and values.shape == (m, len(grid))
        np.testing.assert_array_equal(values.argmin(axis=1), reference.argmin(axis=1))
        checks[k] = {
            "max_abs_error": compare(values, reference),
            "sum": math.fsum(values.flat),
            "sum_abs_diff": compare(math.fsum(values.flat), math.fsum(reference.flat)),
            "sha256_f64_le": digest(values.astype("<f8").tobytes()),
        }
    return reference, {
        "kernel": "damped Holt training SSE on absolute daily FF49 returns",
        "native_threads": workers,
        "python_threads": 1,
        "training_shape": [m, n],
        "grid_alpha_beta_star_phi": grid.tolist(),
        "scores": reference.size,
        "warmups": 1,
        "timed_runs": 9,
        "winning_grid_indices": reference.argmin(axis=1).tolist(),
        "runs_ns": runs,
        "median_ms": {k: v / 1e6 for k, v in med.items()},
        "rust_speedup": {k: v / med["rust"] for k, v in med.items()},
        "serial_rust_speedup": {
            k: med[k] / med["rust_serial"]
            for k in ("rust_serial", "clang_serial", "statsmodels", "scipy")
        },
        "checksums": checks,
    }


def holdout(panel, split, params):
    alpha, beta, phi = params.T
    level = panel[:, 0].copy()
    trend = np.zeros_like(level)
    predictions = []
    for obs in panel[:, 1:].T:
        prior = level + phi * trend
        predictions.append(prior)
        level = alpha * obs + (1 - alpha) * prior
        trend = phi * trend + beta * (level - prior)
    actual = panel[:, split:]
    payload = io.StringIO()
    payload.write(f"{panel.shape[1]} {len(panel)} {len(params)} {split}\n")
    np.savetxt(payload, panel, fmt="%.17g")
    np.savetxt(payload, params, fmt="%.17g")
    lines = subprocess.check_output(
        [RUST, "--rolling"], input=payload.getvalue().encode()
    ).splitlines()
    rolling = np.array(list(map(json.loads, lines)))
    parity = compare(rolling, np.array(predictions[split - 1 :]).T)
    errors = {}
    for key, predicted in [
        ("holt", rolling),
        ("last", panel[:, split - 1 : -1]),
        ("training_mean", panel[:, :split].mean(axis=1, keepdims=True)),
    ]:
        e = (actual - predicted) * 10000
        errors[key] = {
            "mae_bp": float(np.abs(e).mean()),
            "rmse_bp": float(np.mean(e**2) ** 0.5),
        }
    return {
        "observations": actual.size,
        "metrics": errors,
        "max_abs_error": parity,
        "rust_predictions_sha256_f64_le": digest(rolling.astype("<f8").tobytes()),
    }


def air_holdout(air):
    metrics = {}
    for method in ["arima", "ets", "tbats", "prophet", "seasonal_naive"]:
        forecast = air[-24:-12]
        if method != "seasonal_naive":
            raw = subprocess.run(
                [CLI, method, "12", "12"],
                input="\n".join(map(str, air[:-12])),
                text=True,
                capture_output=True,
                check=True,
            )
            forecast = np.fromstring(raw.stdout, sep="\n")
            assert forecast.shape == (12,) and np.isfinite(forecast).all()
            if raw.stderr:
                print(raw.stderr.strip())
        e = air[-12:] - forecast
        metrics[method] = {
            "mae_thousands": float(np.abs(e).mean()),
            "rmse_thousands": float(np.sqrt(np.mean(e**2))),
        }
        if method == "prophet":
            metrics[method]["converged"] = not bool(raw.stderr)
    return metrics


def empirical_tables(result):
    hold = result["holdout"]
    stamps = result["train_dates"] + result["holdout_dates"]
    start, end, first, last = [
        datetime.strptime(str(day), "%Y%m%d").date() for day in stamps
    ]
    m, n = result["training_shape"]
    lines = [
        (
            f"The [French industry panel](data/ff49.csv) contains {m} value-weighted industry portfolios. "
            f"Training used {n:,} sessions from {start} through {end} ({m * n:,} observations). "
            f"The target is the absolute daily decimal return. Each industry used its lowest training squared-error setting from {len(result['grid_alpha_beta_star_phi'])} Holt candidates. "
            "The initial level was the first observation and the initial slope was zero."
        ),
        "",
        (
            f"From {first} through {last}, each one-step prediction preceded the state update. "
            f"Errors pool all {hold['observations']:,} industry-days in basis points, with no clipping or re-estimation."
        ),
        "",
        "| Predictor | MAE (bp) | RMSE (bp) |",
        "|---|---:|---:|",
    ]
    for key, label in [
        ("holt", "Selected Holt"),
        ("training_mean", "Fixed industry training mean"),
        ("last", "Last absolute return"),
    ]:
        loss = hold["metrics"][key]
        lines.append(f"| {label} | {loss['mae_bp']:.3f} | {loss['rmse_bp']:.3f} |")
    lines.extend(
        [
            "",
            "For [AirPassengers](benchmarks/air.csv), each model trained through December 1959 and forecast all of 1960 from one origin. Errors are in thousands of passengers. A single holdout year cannot establish a general model ranking.",
            "",
            "| Method | MAE (thousands) | RMSE (thousands) |",
            "|---|---:|---:|",
        ]
    )
    for key, label in [
        ("arima", "Auto SARIMA"),
        ("ets", "Auto ETS"),
        ("tbats", "TBATS"),
        ("prophet", "Prophet-style linear trend"),
        ("seasonal_naive", "Same month last year"),
    ]:
        loss = result["air_1960"][key]
        if not loss.get("converged", True):
            label += " (iteration limit)"
        lines.append(
            f"| {label} | {loss['mae_thousands']:.3f} | {loss['rmse_thousands']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Same-host kernel comparison",
            "",
            (
                f"{result['cpu']}, {result['machine']}, {result['measured_utc'][:10]} UTC. Each timed pass computes {result['scores']:,} training sums of squared errors. "
                "Medians use nine in-process runs after one warmup. Timings include native worker startup and joins. They exclude input parsing, process launch, grid construction, model selection and holdout evaluation."
            ),
            "",
            "| Engine | Threads | Median ms | Speedup with 4-thread Rust | Speedup with serial Rust | Max absolute score difference | Absolute sum difference |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in [
        ("rust", "Rust"),
        ("clang", "Clang C"),
        ("rust_serial", "Rust"),
        ("clang_serial", "Clang C"),
        ("statsmodels", "Python statsmodels"),
        ("scipy", "Python SciPy"),
    ]:
        check = result["checksums"][key]
        serial = result["serial_rust_speedup"].get(key)
        factor = f"{serial:.2f}×" if serial else "–"
        threads = result["native_threads"] if key in ("rust", "clang") else 1
        lines.append(
            f"| {label} | {threads} | {result['median_ms'][key]:.6f} | {result['rust_speedup'][key]:.2f}× | {factor} | {check['max_abs_error']:.3g} | {check['sum_abs_diff']:.3g} |"
        )
    lines.extend(
        [
            "",
            (
                f"Speedup is row time divided by the indicated Rust median. Errors use four-thread Rust as the reference. Its sum of scores was {result['checksums']['rust']['sum']}. "
                f"Every engine selected the same grid index per industry. The absolute tolerance was {result['absolute_tolerance']:g} with zero relative tolerance."
            ),
            "",
            (
                f"Rust used release LTO and `{result['native_flags'][0]}`. C used `{result['native_flags'][1]}`. "
                "Both native kernels process 16 parameter settings at once. Rust partitions parameter tiles and carries the next forecast and damped slope. C partitions series and carries level and slope. Python uses the compiled statsmodels Holt objective or batched SciPy filtering with NumPy sums of squares. These timings apply only to grid scoring."
            ),
        ]
    )
    if result["Rscript"] is None:
        lines[-1] += " Rscript was absent from PATH. No R timing is available."
    return "\n".join(lines)


def main():
    files = {
        "benchmarks/air.csv": "8c999fa9d67e1dff475b9d0d82996f06cc5b7a2598ab359814fbb1c2f4644afd",
        "data/ff49.csv": "3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3",
    }
    for path, sha in files.items():
        assert digest(Path(path).read_bytes()) == sha
    air = np.loadtxt("benchmarks/air.csv")
    book = np.loadtxt("data/ff49.csv", delimiter=",", skiprows=1)
    assert book.shape == (6748, 50) and np.isfinite(book).all()
    assert np.all(np.diff(book[:, 0]) > 0)
    panel = np.ascontiguousarray(np.abs(book[:, 1:].T))
    split = int(np.searchsorted(book[:, 0], 20260101))
    grid = np.array(
        [
            (a, b, p)
            for a in [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
            for b, p in [(0.0, 1.0), (0.05, 0.8), (0.05, 0.98), (0.15, 0.9)]
        ]
    )
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled for verification")
    errors = validation(air, panel[0, :512])
    scores, result = benchmark(np.ascontiguousarray(panel[:, :split]), grid)
    result.update(
        {
            "measured_utc": datetime.now(UTC).isoformat(),
            "host": platform.platform(),
            "machine": platform.machine(),
            "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
            if platform.system() == "Darwin"
            else platform.processor() or platform.machine(),
            "rustc": command("rustc", "--version"),
            "clang": command("clang", "--version"),
            "native_flags": [
                "-C target-cpu=native",
                f"-O3 {sys.argv[1]} -ffp-contract=fast",
            ],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "Rscript": shutil.which("Rscript"),
            "input_sha256": files,
            "absolute_tolerance": TOL,
            "validation_max_abs_error": errors,
            "train_dates": [int(book[0, 0]), int(book[split - 1, 0])],
            "holdout_dates": [int(book[split, 0]), int(book[-1, 0])],
            "air_1960": air_holdout(air),
            "holdout": holdout(panel, split, grid[scores.argmin(axis=1)]),
        }
    )
    print(result["median_ms"], result["rust_speedup"], result["holdout"])
    Path("benchmarks/results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    readme = Path("README.md")
    start = "<!-- empirical:start -->"
    end = "<!-- empirical:end -->"
    before, block = readme.read_text().split(start)
    _, after = block.split(end)
    receipt = json.loads(Path("benchmarks/results.json").read_text())
    readme.write_text(
        before + start + "\n" + empirical_tables(receipt) + "\n" + end + after
    )


if __name__ == "__main__":
    main()
