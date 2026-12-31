# Codebase ledger

## Module map

- `crates/forecast-core/src/lib.rs` contains the Nelder–Mead optimizer and seeded linear residual bootstrap. All periods and horizons count samples.
- `arima.rs` selects differences and orders, whitens observations and regressors, and reverses differencing. The likelihood reuses scratch buffers. Sparse lag indices avoid scanning seasonal gaps in the conditional filter.
- `ets.rs` fits innovations models with normalized initial seasons. Multiplicative residuals are relative. `tbats.rs` propagates paired harmonics and ARMA disturbances on the transformed scale.
- `stl.rs` handles LOESS decomposition. `prophet.rs` handles regularized piecewise trends with feature columns. `mint.rs` solves for a reusable dense projection.
- `crates/forecast-cli/src/main.rs` reads one series. `src/bin/kernel-bench.rs` times reconciliation and exports the selected SARIMA model for independent validation.

## Verified 2026-12-30

- `scripts/verify.sh` exited 0 on macOS arm64. Formatting, warning-free Clippy, six release integration tests, reference parity and the local-only workflow check passed.
- [AirPassengers source](https://github.com/wch/r-source/blob/trunk/src/library/datasets/data/AirPassengers.R) transcribed as one value per line. 144 monthly counts in thousands, sum 40,363. The Python gate checks the file digest.
- `tests/validation.rs` fits all 30 ETS models, compares the AICc minimum, checks intervals and seeded sampling, validates ARIMAX regressor effects, TBATS holdout loss versus seasonal naive, holiday effects under both trends, MSTL reconstruction and weighted MinT coherence and idempotence.
- Resolved a near-unit root found by the SciPy impulse-tail check. Schur step-down now screens ordinary and seasonal factors at radius 1.01 using the [forecast selection rule](https://github.com/robjhyndman/forecast/blob/master/R/newarima2.R). A dense Gaussian conditional solve using the selected coefficients matched all 12 forecasts within `1e-8`.
- [Benchmark receipts](../benchmarks/results.json) cover projection only. All three outputs match on the exact quarter-unit grid. Full model-selection parity with incumbent packages and fleet-scale throughput remain unverified.
