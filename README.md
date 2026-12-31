# forecast-rs

Rust forecasting for finite, regularly sampled series. The library and CLI use only the Rust standard library. Models fit in-process without an R, Python or Stan runtime.

## Quick start

From the repository root, forecast the next 12 months of [AirPassengers](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html), in thousands of passengers.

```sh
cargo run --release -p forecast-cli -- arima 12 12 < benchmarks/air.csv
```

The CLI takes a method, an integer period and a positive horizon. Input is a single series separated by whitespace or commas, without a header. Forecast methods are `arima`, `ets`, `tbats` and `prophet`. Use period 1 for nonseasonal data. `stl` and `mstl` emit trend, seasonal components and remainder as CSV for each observation, ignoring the horizon. TBATS, Prophet and MSTL accept comma-separated periods.

Add the library to an existing Cargo project with `cargo add forecast-core --git https://github.com/deluair/forecast-rs`.

```rust
use forecast_core::{arima::auto_arima, Result};

fn monthly(y: &[f64]) -> Result<Vec<(f64, f64)>> {
    let model = auto_arima(y, 12, &[])?;
    model.bootstrap(12, &[], 0.95, 2_000, 42)
}
```

Use the library for external predictors, logistic growth, holiday features, fractional TBATS periods and reconciliation. ARIMAX takes **rows** of regressors per observation. Prophet takes one **column** per holiday type. Supply future values in the training order.

## Methods and limits

- **SARIMA/ARIMAX** uses [Hyndman–Khandakar](https://www.jstatsoft.org/article/view/v027i03) stepwise AICc search. STL seasonal strength and repeated level KPSS tests choose differencing. Regression errors satisfy `φ(B)Φ(Bᵐ)ΔᵈΔₘᴰ e = θ(B)Θ(Bᵐ)ε`. Ordinary orders are capped at 5 and seasonal orders at 2. Like [forecast](https://github.com/robjhyndman/forecast/blob/master/R/newarima2.R), the search screens near-unit AR and MA roots. Gaussian likelihood is exact on differenced data for up to 150 observations and periods up to 12. Larger problems use conditional innovations.
- **ETS** fits 2 error types × 5 trends × 3 seasonal forms. Each step updates the state from the one-step innovation. Concentrated likelihood includes the multiplicative-error Jacobian. `fit_ets` fixes the specification and `auto_ets` compares eligible fits by AICc. Multiplicative models require positive data. Smoothing constraints do not constitute a full admissibility test.
- **TBATS** compares identity and Box–Cox transforms, trend and damping by conditional AIC. Each harmonic rotates a state pair through `2πj/m` per step. ARMA disturbances update the level, slope and seasonal states. Forward selection defaults to 12 harmonics per period. AR and MA orders are each capped at 2. Forecasts are back-transformed medians.
- **STL/MSTL** uses local linear tricube regression, cycle subseries, a low-pass filter and optional bisquare robustness weights. MSTL iterates in ascending period order and returns components in caller order. Each period needs two cycles.
- **Prophet** fits a continuous hinge trend `a + bt + Σ δⱼ(t − τⱼ)₊`, optionally passed through a scaled logistic function. Fourier and holiday terms are additive. Coordinate updates penalize slope changes with L1 and feature weights with L2. Inspect `Fit::converged`. Capacity is fixed and only bounds the trend. There is no posterior sampler.
- **Intervals** condition on fitted parameters. Gaussian innovation variance in linear models is `σ² Σ ψⱼ²` through the requested horizon. ARIMA uses infinite-history weights. Nonlinear ETS states require path simulation. Seeded bootstraps resample centered residuals. Prophet intervals cover observation noise only.
- **[MinT](https://otexts.com/fpp3/reconciliation.html)** applies `S(SᵀW⁻¹S)⁻¹SᵀW⁻¹` using Cholesky solves. Supply a full-column-rank summing matrix and positive definite covariance, or estimate sample, diagonal or shrinkage covariance from residual rows. `Mint::reconcile` writes node-major blocks into a caller-owned buffer. Dense storage limits hierarchy size.

Optimization is local. Model selection can differ from R and Prophet. Missing values and irregular calendars require preprocessing.

## Measured performance

[Raw timings, versions and checksums](benchmarks/results.json) on Apple M5 Max. Each run applies a precomputed identity-covariance MinT projection 20,000 times to 130 rolling origins. Each vector combines the preceding three-month total with seasonal-naive forecasts for three individual months.

| Implementation | Median for 20,000 calls | Rust speedup |
|---|---:|---:|
| Rust release | 6.131 ms | 1.00× |
| Clang -O3 | 8.115 ms | 1.32× |
| NumPy with SciPy projection | 23.036 ms | 3.76× |

Medians use nine in-process runs after one warmup. Timing includes input finiteness checks and excludes startup, matrix construction and I/O. The result measures only this reconciliation kernel. All 520 values agree within `1e-9`. The exact quarter-unit checksums match, with output sum 218,825.

Run `scripts/verify.sh` with Rust (rustfmt and Clippy), Clang and uv. It runs release tests, checks the selected SARIMA forecast against SciPy, verifies C and NumPy parity, regenerates the JSON and rejects hosted workflows. The [input values](benchmarks/air.csv) come from the [R datasets source](https://github.com/wch/r-source/blob/trunk/src/library/datasets/data/AirPassengers.R).

[MIT license](LICENSE)
