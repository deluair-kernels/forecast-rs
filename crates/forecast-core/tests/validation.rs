use forecast_core::{arima::auto_arima, ets::*, mint::*, prophet::*, stl::mstl, tbats::tbats};

fn air() -> Vec<f64> {
    include_str!("../../../benchmarks/air.csv")
        .lines()
        .map(|s| s.parse().unwrap())
        .collect()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} vs {b}")
}
fn coverage(bounds: &[(f64, f64)], n: usize) {
    assert_eq!(bounds.len(), n);
    assert!(
        bounds
            .iter()
            .all(|(a, b)| a.is_finite() && b.is_finite() && a <= b)
    );
}

#[test]
fn ets_family() {
    let y = air();
    let mut best = f64::INFINITY;
    for error in [Error::Additive, Error::Multiplicative] {
        for trend in [
            Trend::None,
            Trend::Additive,
            Trend::DampedAdditive,
            Trend::Multiplicative,
            Trend::DampedMultiplicative,
        ] {
            for season in [Season::None, Season::Additive, Season::Multiplicative] {
                let m = fit_ets(
                    &y,
                    12,
                    Spec {
                        error,
                        trend,
                        season,
                    },
                )
                .unwrap();
                best = best.min(m.aicc);
                let f = m.forecast(12).unwrap();
                assert_eq!(f.len(), 12);
                coverage(&m.bootstrap(12, 0.95, 256, 7).unwrap(), 12);
                if let Ok(b) = m.analytical(12, 1.) {
                    coverage(&b, 12);
                    let scale = if error == Error::Additive { 1. } else { f[0] };
                    close(b[0].1 - f[0], m.sigma2.sqrt() * scale);
                }
            }
        }
    }
    close(auto_ets(&y, 12).unwrap().aicc, best);
}

#[test]
fn seasonal_regression() {
    let y = air();
    let model = auto_arima(&y, 12, &[]).unwrap();
    assert!(model.exact);
    assert_eq!(model.seasonal[3], 12);
    close(model.standard_errors(1)[0], model.sigma2.sqrt());
    coverage(&model.intervals(12, &[], 1.96).unwrap(), 12);
    let paths = model.bootstrap(12, &[], 0.95, 500, 1).unwrap();
    coverage(&paths, 12);
    assert_eq!(paths, model.bootstrap(12, &[], 0.95, 500, 1).unwrap());
    // Prior-year observations as external predictors.
    let x: Vec<_> = y.iter().map(|v| vec![*v]).collect();
    let reg = auto_arima(&y[12..132], 12, &x[..120]).unwrap();
    assert!(reg.forecast(12, &[]).is_err());
    let base = reg.forecast(12, &x[120..132]).unwrap();
    let other = reg.forecast(12, &x[108..120]).unwrap();
    for i in 0..12 {
        close(
            base[i] - other[i],
            reg.coefficients[0] * (y[120 + i] - y[108 + i]),
        );
    }
}

#[test]
fn trigonometric() {
    let y = air();
    let fit = tbats(&y[..132], &[6., 12.]).unwrap();
    assert!(fit.aic.is_finite());
    coverage(&fit.intervals(12, 1.96).unwrap(), 12);
    coverage(&fit.bootstrap(12, 0.9, 512, 7).unwrap(), 12);
    let f = fit.forecast(12).unwrap();
    let loss = |pred: &[f64]| {
        pred.iter()
            .zip(&y[132..])
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
    };
    assert!(loss(&f) < loss(&y[120..132]));
}

#[test]
fn robust_reconstruction() {
    let y = air();
    let d = mstl(&y, &[12, 6], 2, true).unwrap();
    for (i, &v) in y.iter().enumerate() {
        close(
            v,
            d.trend[i] + d.seasonal[0][i] + d.seasonal[1][i] + d.remainder[i],
        );
    }
    assert!(mstl(&y, &[12, 12], 2, false).is_err());
}

#[test]
fn calendar_and_growth() {
    let y = air();
    let christmas: Vec<_> = (0..y.len()).map(|i| f64::from(i % 12 == 11)).collect();
    for growth in [
        Growth::Linear,
        Growth::Logistic {
            floor: 0.,
            cap: y.iter().copied().fold(0., f64::max),
        },
    ] {
        let model = Prophet {
            growth,
            seasons: vec![(12., 3)],
            changepoints: vec![60, 90],
            ..Default::default()
        };
        let fit = model.fit(&y[..132], &[christmas[..132].to_vec()]).unwrap();
        assert!(fit.forecast(12, &[]).is_err());
        let f = fit.forecast(12, &[christmas[132..].to_vec()]).unwrap();
        let no = fit.forecast(12, &[vec![0.; 12]]).unwrap();
        assert!(f.iter().all(|v| v.is_finite()));
        assert_eq!(f[..11], no[..11]);
        assert_ne!(f[11], no[11]);
    }
}
#[test]
fn weighted_projection() {
    let y = air();
    let s = vec![vec![1., 1.], vec![1., 0.], vec![0., 1.]];
    let errors: Vec<_> = (12..y.len() - 1)
        .map(|t| {
            vec![
                y[t] + y[t + 1] - y[t - 1] - y[t - 2],
                y[t] - y[t - 12],
                y[t + 1] - y[t - 11],
            ]
        })
        .collect();
    let base = [y[130] + y[131], y[120], y[121]];
    for method in [Covariance::Sample, Covariance::Diagonal, Covariance::Shrink] {
        let w = covariance(&errors, method).unwrap();
        let op = Mint::new(&s, &w).unwrap();
        let mut out = [0.; 3];
        op.reconcile(&base, &mut out).unwrap();
        close(out[0], out[1] + out[2]);
        let wc: Vec<_> = w.iter().map(|r| r[0] - r[1] - r[2]).collect();
        let delta = (base[0] - base[1] - base[2]) / (wc[0] - wc[1] - wc[2]);
        for i in 0..3 {
            close(out[i], base[i] - delta * wc[i]);
        }
        let mut again = [0.; 3];
        op.reconcile(&out, &mut again).unwrap();
        for i in 0..3 {
            close(out[i], again[i]);
        }
    }
}
