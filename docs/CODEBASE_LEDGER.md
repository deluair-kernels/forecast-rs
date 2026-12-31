# Codebase ledger

## Module map

- `crates/forecast-core/src/lib.rs` contains the Nelder–Mead optimizer and seeded linear residual bootstrap. All periods and horizons count samples.
- `arima.rs` selects differences and orders, whitens observations and regressors, and reverses differencing. The likelihood reuses scratch buffers. Sparse lag indices avoid scanning seasonal gaps in the conditional filter.
- `ets.rs` fits innovations models with normalized initial seasons. Multiplicative residuals are relative. `tbats.rs` propagates paired harmonics and ARMA disturbances on the transformed scale.
- `stl.rs` handles LOESS decomposition. `prophet.rs` handles regularized piecewise trends with feature columns. `mint.rs` solves for a reusable dense projection.
- `crates/forecast-cli/src/main.rs` reads one series. `src/bin/kernel-bench.rs` times the panel Holt grid and exports forecasts, innovations, inference and reconciliation values for independent validation.

## Verified 2026-12-31

- [Source manifest](../data/MANIFEST.md) records the 202610 CRSP vintage. Compared the 6,748 staged dates, ordered headers and all 330,652 returns with the French archive's daily value-weighted block using decimal arithmetic. `data/ff49.csv` holds decimal returns. One step is one trading session. The data contain no missing codes in this slice.
- `input.rs` and the CLI read named CSV and JSON columns. With 45 real Agriculture observations, checked quoted headers, strict missing rejection, two adjacent missing values, bounded interpolation against NumPy and rejection of edge gaps. Interpolation uses both neighbors. Split before filling gaps.
- `arima.rs` selects independent regressors by pivoted QR, checks joint rank after differencing and screens near-unit roots inside the objective. Forecast state stores only required lags. Conditional search now attempts an exact refit through lag 64. A banded Cholesky filter handles long histories. Applying it to short AirPassengers data lost precision near the root boundary, so the direct Durbin–Levinson recursion remains for short histories. Checked forecasts and innovations on AirPassengers and the first 512 absolute Agriculture returns against independent dense conditioning.
- `inference.rs` computes conditional regression SEs from the whitened design. Verified classical, HC0–HC3, Bartlett HAC and CRV1 against statsmodels OLS. Compared CRV2 and CRV3 with direct cluster residual-maker eigensystems and the seeded bootstrap with a NumPy pseudoinverse. Checked Ljung-Box Q against statsmodels. Cluster IDs align with differenced rows. This validation does not cover parameter-selection uncertainty.
- Fixed the odd-period STL low-pass width, local regression threshold and oversized windows. Reused moving-average buffers. Compared nonrobust STL at periods 3 and 12 with statsmodels. MinT now uses a whitened SVD and a tiled projection. Checked a duplicated summing column against SciPy in addition to the existing weighted coherence checks.
- ETS model search partitions independent fits across scoped threads. TBATS refines every ARMA pair through order two on its selected structure. Prophet supports a Nyquist cosine and rejects nonfinite coordinate steps before backtracking. Shared bootstrap skips trailing zero impulses and selects empirical tails without a full sort.
- [Benchmark receipt](../benchmarks/results.json) supersedes the small projection timing. A 32-setting Holt grid scores 49 industries over 6,539 sessions through 2025. Rust and C run with one and four threads. Statsmodels and SciPy run single-threaded. Each engine uses one warmup and nine measured passes. Verified all 1,568 scores, global sums and winning indices. The remaining 10,241 observations are rolling out-of-sample evaluations. The README tables regenerate from the receipt.
- `./scripts/verify.sh` exited 0 on macOS arm64. Rust formatting, Clippy, six release integration tests, native builds, data digests, numerical gates at absolute tolerance 1e-10, runner artifact and workflow checks passed. Rscript was absent from PATH. R, SAS and end-to-end incumbent selection parity remain unverified.

## Verified 2026-12-30

- `scripts/verify.sh` exited 0 on macOS arm64. Formatting, warning-free Clippy, six release integration tests, reference parity and the local-only workflow check passed.
- [AirPassengers source](https://github.com/wch/r-source/blob/trunk/src/library/datasets/data/AirPassengers.R) transcribed as one value per line. 144 monthly counts in thousands, sum 40,363. The Python gate checks the file digest.
- `tests/validation.rs` fits all 30 ETS models, compares the AICc minimum, checks intervals and seeded sampling, validates ARIMAX regressor effects, TBATS holdout loss versus seasonal naive, holiday effects under both trends, MSTL reconstruction and weighted MinT coherence and idempotence.
- Resolved a near-unit root found by the SciPy impulse-tail check. Schur step-down now screens ordinary and seasonal factors at radius 1.01 using the [forecast selection rule](https://github.com/robjhyndman/forecast/blob/master/R/newarima2.R). A dense Gaussian conditional solve using the selected coefficients matched all 12 forecasts within `1e-8`.
- The original receipts at commit `a595696` covered projection only. All three outputs match on the exact quarter-unit grid. Full model-selection parity with incumbent packages and fleet-scale throughput remain unverified.
