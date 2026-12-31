# forecast-rs

Rust library and CLI for regularly sampled time series. Fit SARIMA with regression errors, exponential smoothing, TBATS and piecewise trends. Decompose multiple seasons with MSTL and reconcile forecasts across a hierarchy with MinT.

## Run locally

Use a recent stable Rust toolchain with edition 2024 support. From the repository root, forecast the next five trading sessions for the Agriculture portfolio, then the next twelve months of AirPassengers.

```sh
cargo run --release --locked -p forecast-cli -- arima 1 5 data/ff49.csv Agric
cargo run --release --locked -p forecast-cli -- ets 12 12 < benchmarks/air.csv
```

The arguments are `METHOD PERIOD[,PERIOD...] HORIZON [FILE COLUMN [--linear]]`. Forecasts print one value per line in input units. Use period 1 for nonseasonal forecasts. The CLI takes integer periods. `arima`, `ets` and `stl` take one period. `tbats`, `prophet` and `mstl` accept several. Decompositions emit CSV rows containing trend, one seasonal column per requested period and remainder. They require a positive horizon but use the entire input.

- Standard input takes numbers separated by whitespace or commas, without a header. For files, use a named header CSV column or a field in a JSON array of objects, such as `forecast-cli ets 12 12 monthly.json passengers`.
- File readers reject missing values by default. `--linear` interpolates interior gaps marked by empty fields, `NA`, `NaN`, `null`, `N/A` or `.`. Leading and trailing gaps, infinities and absent JSON keys are errors. Split training data before interpolating to prevent leakage. Rows define the time axis. Readers do not infer dates or insert missing sessions.
- Use `forecast_core::input::{csv_column, json_column, Missing}` to load series in Rust. The library also supports fractional TBATS periods, exogenous predictors, holiday columns, fixed logistic bounds and grouped summing matrices.

```rust
use forecast_core::{arima::auto_arima, inference::{Method, ljung_box}, Result};

fn monthly(y: &[f64], x: &[Vec<f64>], future: &[Vec<f64>]) -> Result<Vec<(f64, f64)>> {
    let fit = auto_arima(y, 12, x)?;
    if !fit.retained.is_empty() {
        let se = fit.coefficient_se(Method::HAC(4))?;
        println!("Retained columns {:?}, conditional SEs {:?}", fit.retained, se);
    }
    let [p, _, q] = fit.order;
    let [sp, _, sq, _] = fit.seasonal;
    let diagnostic = ljung_box(&fit.residuals, 24, p + q + sp + sq)?;
    println!("Ljung-Box Q and degrees of freedom {diagnostic:?}");
    fit.bootstrap(12, future, 0.95, 2_000, 42)
}
```

Supply one regressor row per observation, without an intercept, and the same columns for each future date. Use empty slices without predictors. The example needs more than 24 residuals. Prophet instead takes one column per holiday type.

## Empirical results

[Input provenance and SHA-256](data/MANIFEST.md) · [Measurements and validation errors](benchmarks/results.json)

<!-- empirical:start -->
The [French industry panel](data/ff49.csv) contains 49 value-weighted industry portfolios. Training used 6,539 sessions from 2000-01-03 through 2025-12-31 (320,411 observations). The target is the absolute daily decimal return. Each industry used its lowest training squared-error setting from 32 Holt candidates. The initial level was the first observation and the initial slope was zero.

From 2026-01-02 through 2026-10-30, each one-step prediction preceded the state update. Errors pool all 10,241 industry-days in basis points, with no clipping or re-estimation.

| Predictor | MAE (bp) | RMSE (bp) |
|---|---:|---:|
| Selected Holt | 80.695 | 111.340 |
| Fixed industry training mean | 80.739 | 114.598 |
| Last absolute return | 107.701 | 151.595 |

For [AirPassengers](benchmarks/air.csv), each model trained through December 1959 and forecast all of 1960 from one origin. Errors are in thousands of passengers. A single holdout year cannot establish a general model ranking.

| Method | MAE (thousands) | RMSE (thousands) |
|---|---:|---:|
| Auto SARIMA | 11.876 | 16.116 |
| Auto ETS | 22.740 | 27.520 |
| TBATS | 12.104 | 16.519 |
| Prophet-style linear trend | 33.737 | 43.169 |
| Same month last year | 47.833 | 50.708 |

## Same-host kernel comparison

Apple M5 Max, arm64, 2026-12-31 UTC. Each timed pass computes 1,568 training sums of squared errors. Medians use nine in-process runs after one warmup. Timings include native worker startup and joins. They exclude input parsing, process launch, grid construction, model selection and holdout evaluation.

| Engine | Threads | Median ms | Speedup with 4-thread Rust | Speedup with serial Rust | Max absolute score difference | Absolute sum difference |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 4 | 0.565875 | 1.00× | – | 0 | 0 |
| Clang C | 4 | 0.596000 | 1.05× | – | 1.33e-15 | 0 |
| Rust | 1 | 1.886834 | 3.33× | 1.00× | 0 | 0 |
| Clang C | 1 | 1.968000 | 3.48× | 1.04× | 1.33e-15 | 0 |
| Python statsmodels | 1 | 43.059667 | 76.09× | 22.82× | 2.93e-14 | 0 |
| Python SciPy | 1 | 60.149208 | 106.29× | 31.88× | 3.55e-14 | 2.27e-13 |

Speedup is row time divided by the indicated Rust median. Errors use four-thread Rust as the reference. Its sum of scores was 1410.769992950489. Every engine selected the same grid index per industry. The absolute tolerance was 1e-10 with zero relative tolerance.

Rust used release LTO and `-C target-cpu=native`. C used `-O3 -mcpu=native -ffp-contract=fast`. Both native kernels process 16 parameter settings at once. Rust partitions parameter tiles and carries the next forecast and damped slope. C partitions series and carries level and slope. Python uses the compiled statsmodels Holt objective or batched SciPy filtering with NumPy sums of squares. These timings apply only to grid scoring. Rscript was absent from PATH. No R timing is available.
<!-- empirical:end -->

## Estimation and limitations

- **SARIMA and ARIMAX** use [Hyndman–Khandakar](https://www.jstatsoft.org/article/view/v027i03) stepwise AICc search, STL seasonal strength and repeated level KPSS tests. Ordinary orders are capped at 5 and seasonal orders at 2. A Schur recursion screens roots within radius 1.01 during optimization. For up to 150 samples with period at most 12, the search uses exact Gaussian innovations on differenced data. Longer histories or periods use conditional scores, then attempt exact optimization on the selected structure for maximum AR and MA lags through 64. Check `Arima::exact`. A failed refit or higher lag leaves the conditional fit in place. A constant series has zero innovation variance and AICc of negative infinity.
- **Regression inference** uses pivoted, twice-orthogonalized QR for basis selection. Constant and dependent columns have zero coefficients. Extrapolation requires the same dependencies in future rows. `coefficient_se` returns retained slopes in `retained` order, then the fitted mean if `has_constant`. Classical, HC0–HC3, Bartlett HAC, one-way CRV1–CRV3 and seeded residual bootstrap estimates condition on the selected ARMA filter. Pass cluster IDs for the surviving differenced rows. CRV2 uses the inverse square root of the cluster residual maker. CRV3 uses its inverse with the (G−1)/G multiplier. Singular leverage adjustments return an error. These are coefficient uncertainties. Forecast intervals condition on the coefficients.
- **ETS** compares 2 errors × 5 trends × 3 seasonal forms by AICc. `fit_ets` fixes the specification. Multiplicative forms require positive data. Initial seasonal states are normalized. Smoothing constraints do not establish full admissibility. `holt_grid` is a separate fixed-initial-state panel scorer. Its slope parameter is the conventional Holt β*, so the innovation gain is αβ*.
- **TBATS** compares identity and Box–Cox transformations, trend and damping using conditional AIC. Forward selection defaults to 12 harmonics per period. All nine ARMA order pairs through (2,2) are considered for the selected structure. Forecasts are back-transformed medians.
- **STL and MSTL** use local linear tricube smoothers, cycle subseries and optional bisquare robustness weights. Each distinct period needs at least two cycles. MSTL iterates in ascending period order and returns components in input order.
- **Prophet-style regression** uses a continuous linear or logistic hinge trend with L1 slope changes, Fourier terms and L2-regularized holiday effects. A fixed capacity bounds only the trend. Check `Fit::converged`. There is no posterior sampler or future changepoint simulation.
- **Prediction intervals** use conditional Gaussian limits or seeded centered-residual resampling. ARIMA analytical errors use infinite-history impulse weights. Nonlinear ETS paths need simulation. Prophet intervals cover observation noise only. IID resampling does not preserve residual autocorrelation.
- **[MinT](https://otexts.com/fpp3/reconciliation.html)** whitens the summing matrix with the Cholesky factor of the error covariance and projects onto its SVD basis. Redundant columns are allowed. Supply a positive definite covariance or estimate sample, diagonal or shrinkage weights from residual rows. `Mint::reconcile` takes node-major forecast blocks and caller-owned output. Dense storage limits hierarchy size.

Model search and optimization are local. The numerical checks compare fixed computations. They do not establish agreement with the model choices of R forecast, fable, Prophet or SAS.

## Local verification

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python 3.12 with NumPy, SciPy and statsmodels. Set `PYTHON` to an interpreter path to override the staged environment. The benchmark calls a private compiled statsmodels objective, so use the versions in the receipt for reproducibility. Verification runs release tests, checks tracked artifacts and hosted workflows, validates the input hashes and regenerates the measurements and tables. No hosted CI is configured.

The independent checks cover exact SARIMA innovations and forecasts against dense Gaussian conditioning, ARIMAX inference against whitened OLS and explicit cluster adjustments, STL against statsmodels, and a redundant-column MinT projection against SciPy. The Rust integration suite covers all 30 ETS specifications, seeded intervals, TBATS holdout loss, holiday effects, MSTL reconstruction and weighted reconciliation.

[MIT license for code](LICENSE)
