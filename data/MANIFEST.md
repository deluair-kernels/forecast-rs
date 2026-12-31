# Empirical input

VERIFIED 2026-12-31 against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), member `49_Industry_Portfolios_Daily.csv`, **202610 CRSP database**, first block (Average Value Weighted Returns, Daily). The download rolls forward. The hashes identify this vintage.

| File | SHA-256 |
|---|---|
| Source ZIP | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `/tmp/sota-data/ff49_daily_2000_2026.csv` | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed [ff49.csv](ff49.csv) | `3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3` |

Both extracts contain 6,748 observations (2000-01-03 through 2026-10-30 inclusive), 50 columns including the YYYYMMDD date, and 330,652 portfolio returns. Each row is one trading session. Compared dates and all 49 ordered industry labels and verified every staged decimal return × 100 against the source percentage using decimal arithmetic. Neither missing code (-99.99 or -999 in source units) occurs in this slice. Wrote four decimal places instead of eight, preserving all values. UTF-8, LF, one header row. The source data retain their authors' rights.

[AirPassengers](../benchmarks/air.csv) is the pre-existing [R datasets series](https://github.com/wch/r-source/blob/trunk/src/library/datasets/data/AirPassengers.R), 144 rows × 1 column without a header, 1949-01 through 1960-12, monthly passengers in thousands. SHA-256 `8c999fa9d67e1dff475b9d0d82996f06cc5b7a2598ab359814fbb1c2f4644afd`.
