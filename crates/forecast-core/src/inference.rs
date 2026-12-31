//! Regression coefficient uncertainty conditional on the fitted ARMA filter.
use crate::Result;
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum Method<'a> {
    Classical,
    HC0,
    HC1,
    HC2,
    HC3,
    /// Bartlett kernel, no small-sample multiplier.
    HAC(usize),
    CRV1(&'a [usize]),
    CRV2(&'a [usize]),
    CRV3(&'a [usize]),
    ResidualBootstrap {
        draws: usize,
        seed: u64,
    },
}

pub(crate) fn standard_errors(columns: &[Vec<f64>], e: &[f64], method: Method) -> Result<Vec<f64>> {
    let (n, k) = (e.len(), columns.len());
    if k == 0 || n <= k {
        return Err("no estimable regression coefficients");
    }
    let mut x = DMatrix::from_fn(n, k, |i, j| columns[j][i]);
    let scales: Vec<_> = x.column_iter().map(|c| c.amax()).collect();
    for (mut col, &scale) in x.column_iter_mut().zip(&scales) {
        if scale == 0. || !scale.is_finite() {
            return Err("invalid design scale");
        }
        col /= scale;
    }
    let svd = x.svd(true, true);
    let s = svd.singular_values;
    if s.min() <= f64::EPSILON * n as f64 * s.max() {
        return Err("singular whitened design");
    }
    let q = svd.u.unwrap();
    let mut transform = svd.v_t.unwrap().transpose();
    for i in 0..k {
        for j in 0..k {
            transform[(i, j)] /= s[j] * scales[i];
        }
    }
    let influence = &transform * q.transpose();
    let df = (n - k) as f64;
    let mut variance = DVector::<f64>::zeros(k);
    use Method::*;
    match method {
        Classical => {
            let sigma2 = e.iter().map(|v| v * v).sum::<f64>() / df;
            for j in 0..k {
                variance[j] = transform.row(j).norm_squared() * sigma2;
            }
        }
        HC0 | HC1 | HC2 | HC3 | HAC(_) => {
            let lags = if let HAC(l) = method { l } else { 0 };
            if lags >= n {
                return Err("HAC bandwidth must be smaller than the sample");
            }
            for i in 0..n {
                let adj = match method {
                    HC1 => n as f64 / df,
                    HC2 | HC3 => {
                        let d = 1. - q.row(i).norm_squared();
                        if d <= f64::EPSILON * n as f64 {
                            return Err("unit leverage");
                        }
                        if matches!(method, HC2) {
                            1. / d
                        } else {
                            1. / (d * d)
                        }
                    }
                    _ => 1.,
                };
                for j in 0..k {
                    let score = influence[(j, i)] * e[i];
                    variance[j] += adj * score * score;
                    for h in 1..=lags.min(i) {
                        let weight = 1. - h as f64 / (lags + 1) as f64;
                        variance[j] += 2. * weight * score * influence[(j, i - h)] * e[i - h];
                    }
                }
            }
        }
        CRV1(ids) | CRV2(ids) | CRV3(ids) => {
            if ids.len() != n {
                return Err("one cluster ID per differenced observation required");
            }
            let mut groups = BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_insert_with(Vec::new).push(i);
            }
            let g = groups.len() as f64;
            if g < 2. {
                return Err("at least two clusters required");
            }
            for rows in groups.values() {
                let mut score = DVector::zeros(k);
                let mut gram = DMatrix::identity(k, k);
                for &i in rows {
                    let r = q.row(i).transpose();
                    score.axpy(e[i], &r, 1.);
                    if !matches!(method, CRV1(_)) {
                        gram -= &r * r.transpose();
                    }
                }
                // Q_g' f(I - Q_g Q_g') = f(I - Q_g' Q_g) Q_g'.
                // Diagonalize a k x k matrix even for large clusters.
                if !matches!(method, CRV1(_)) {
                    let eig = gram.symmetric_eigen();
                    if eig.eigenvalues.min() <= f64::EPSILON * n as f64 {
                        return Err("singular cluster leverage");
                    }
                    let mut v = eig.eigenvectors.transpose() * score;
                    for (z, &d) in v.iter_mut().zip(eig.eigenvalues.iter()) {
                        *z /= if matches!(method, CRV2(_)) {
                            d.sqrt()
                        } else {
                            d
                        };
                    }
                    score = eig.eigenvectors * v;
                }
                let change = &transform * score;
                variance += change.component_mul(&change);
            }
            variance *= match method {
                CRV1(_) => g / (g - 1.) * (n - 1) as f64 / df,
                CRV3(_) => (g - 1.) / g,
                _ => 1.,
            };
        }
        ResidualBootstrap { draws, mut seed } => {
            if draws < 2 {
                return Err("at least two bootstrap draws required");
            }
            let center = e.iter().sum::<f64>() / n as f64;
            let mut means = DVector::<f64>::zeros(k);
            let mut change = DVector::zeros(k);
            for d in 1..=draws {
                change.fill(0.);
                for i in 0..n {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let sample = e[((seed as u128 * n as u128) >> 64) as usize] - center;
                    change.axpy(sample, &influence.column(i), 1.);
                }
                for j in 0..k {
                    let delta = change[j] - means[j];
                    means[j] += delta / d as f64;
                    variance[j] += delta * (change[j] - means[j]);
                }
            }
            variance /= (draws - 1) as f64;
        }
    }
    variance
        .iter()
        .map(|v| v.sqrt())
        .map(|v| {
            v.is_finite()
                .then_some(v)
                .ok_or("invalid coefficient variance")
        })
        .collect()
}

/// Ljung-Box statistic and residual degrees of freedom. Excludes lag zero.
pub fn ljung_box(e: &[f64], lags: usize, fitted_orders: usize) -> Result<(f64, usize)> {
    let n = e.len();
    if lags <= fitted_orders || lags >= n || e.iter().any(|v| !v.is_finite()) {
        return Err("invalid Ljung-Box inputs");
    }
    let mean = e.iter().sum::<f64>() / n as f64;
    let ss = e.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    if !ss.is_finite() || ss <= 0. {
        return Err("no finite residual variance");
    }
    let mut q = 0.;
    for h in 1..=lags {
        let rho = e[h..]
            .iter()
            .zip(e)
            .map(|(a, b)| (a - mean) * (b - mean))
            .sum::<f64>()
            / ss;
        q += rho * rho / (n - h) as f64;
    }
    Ok((q * n as f64 * (n as f64 + 2.), lags - fitted_orders))
}
