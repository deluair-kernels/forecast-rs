use crate::Result;
#[derive(Clone, Copy)]
pub enum Growth {
    Linear,
    Logistic { floor: f64, cap: f64 },
}
#[derive(Clone)]
pub struct Prophet {
    pub growth: Growth,
    /// Zero-based observation indices.
    pub changepoints: Vec<usize>,
    /// Period (in samples), Fourier order.
    pub seasons: Vec<(f64, usize)>,
    /// L1 penalty on slope changes and L2 penalty on feature coefficients.
    pub lasso: f64,
    pub ridge: f64,
}
impl Default for Prophet {
    fn default() -> Self {
        Self {
            growth: Growth::Linear,
            changepoints: vec![],
            seasons: vec![],
            lasso: 0.05,
            ridge: 0.01,
        }
    }
}
pub struct Fit {
    spec: Prophet,
    n: usize,
    scale: f64,
    offset: f64,
    holidays: usize,
    pub converged: bool,
    pub coefficients: Vec<f64>,
    pub residuals: Vec<f64>,
}
fn design(
    spec: &Prophet,
    start: usize,
    len: usize,
    n: usize,
    holiday: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    if holiday
        .iter()
        .any(|r| r.len() != len || r.iter().any(|x| !x.is_finite()))
    {
        return Err("expected one finite column per holiday type");
    }
    let time: Vec<_> = (start..start + len)
        .map(|t| t as f64 / (n - 1) as f64)
        .collect();
    let mut columns = vec![vec![1.; len], time];
    for &c in &spec.changepoints {
        columns.push(
            (start..start + len)
                .map(|t| t.saturating_sub(c) as f64 / (n - 1) as f64)
                .collect(),
        );
    }
    for &(period, order) in &spec.seasons {
        if !period.is_finite() || order == 0 || order > n / 2 || period < 2. * order as f64 {
            return Err("invalid Fourier period or order beyond Nyquist");
        }
        for j in 1..=order {
            if period == 2. * j as f64 {
                columns.push(
                    (start..start + len)
                        .map(|t| if t % 2 == 0 { 1. } else { -1. })
                        .collect(),
                );
                continue;
            }
            let omega = std::f64::consts::TAU * j as f64 / period;
            columns.push(
                (start..start + len)
                    .map(|t| (omega * t as f64).cos())
                    .collect(),
            );
            columns.push(
                (start..start + len)
                    .map(|t| (omega * t as f64).sin())
                    .collect(),
            );
        }
    }
    columns.extend_from_slice(holiday);
    Ok(columns)
}
fn trend(growth: Growth, x: f64) -> (f64, f64) {
    match growth {
        Growth::Linear => (x, 1.),
        Growth::Logistic { .. } => {
            let p = 1. / (1. + (-x).exp());
            (p, p * (1. - p))
        }
    }
}
impl Prophet {
    pub fn automatic(n: usize) -> Self {
        let end = n.saturating_mul(4) / 5;
        let count = end.saturating_sub(1).min(25);
        Self {
            changepoints: (1..=count).map(|j| j * (end - 1) / count).collect(),
            ..Self::default()
        }
    }
    pub fn fit(&self, y: &[f64], holidays: &[Vec<f64>]) -> Result<Fit> {
        let n = y.len();
        if n < 3
            || y.iter().any(|v| !v.is_finite())
            || self.changepoints.iter().any(|&c| c == 0 || c >= n - 1)
            || self.changepoints.windows(2).any(|w| w[0] >= w[1])
            || ![self.lasso, self.ridge]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("invalid observations, changepoints or penalties");
        }
        let (offset, scale) = match self.growth {
            Growth::Linear => (
                0.,
                y.iter()
                    .map(|v| v.abs())
                    .fold(0., f64::max)
                    .max(f64::EPSILON),
            ),
            Growth::Logistic { floor, cap } if cap > floor && (cap - floor).is_finite() => {
                (floor, cap - floor)
            }
            _ => return Err("invalid logistic range"),
        };
        let x = design(self, 0, n, n, holidays)?;
        let target: Vec<_> = y.iter().map(|v| (v - offset) / scale).collect();
        if target.iter().any(|x| !x.is_finite()) {
            return Err("scaled target overflow");
        }
        let mut b = vec![0.; x.len()];
        let k = 2 + self.changepoints.len();
        let logit = |p: f64| match self.growth {
            Growth::Linear => p,
            _ => {
                let v = p.clamp(0.01, 0.99);
                (v / (1. - v)).ln()
            }
        };
        b[0] = logit(target[0]);
        b[1] = logit(target[n - 1]) - b[0];
        let mut eta: Vec<_> = x[1].iter().map(|v| b[0] + b[1] * v).collect();
        let mut err: Vec<_> = target
            .iter()
            .zip(&eta)
            .map(|(y, t)| y - trend(self.growth, *t).0)
            .collect();
        // Coordinate Gauss-Newton with soft thresholding and monotone backtracking.
        let mut converged = false;
        for _ in 0..3000 {
            let mut largest = 0_f64;
            for (j, col) in x.iter().enumerate() {
                let l1 = if (2..k).contains(&j) { self.lasso } else { 0. };
                let l2 = if j >= k { self.ridge } else { 0. };
                let mut dot = 0.;
                let mut norm = 0.;
                for i in 0..n {
                    let v = if j < k {
                        col[i] * trend(self.growth, eta[i]).1
                    } else {
                        col[i]
                    };
                    dot += v * err[i];
                    norm += v * v;
                }
                if !dot.is_finite() || !(norm + l2).is_finite() {
                    return Err("feature overflow");
                }
                if norm + l2 <= f64::EPSILON {
                    continue;
                }
                let z = dot + norm * b[j];
                let mut delta = z.signum() * (z.abs() - l1).max(0.) / (norm + l2) - b[j];
                if !delta.is_finite() {
                    return Err("nonfinite coordinate step");
                }
                if j < k && matches!(self.growth, Growth::Logistic { .. }) {
                    while delta.abs() > 1e-12 {
                        let mut change = l1 * ((b[j] + delta).abs() - b[j].abs());
                        for i in 0..n {
                            let diff = trend(self.growth, eta[i] + delta * col[i]).0
                                - trend(self.growth, eta[i]).0;
                            change += diff * (0.5 * diff - err[i]);
                        }
                        if change <= 0. {
                            break;
                        }
                        delta *= 0.5;
                    }
                }
                if delta == 0. {
                    continue;
                }
                largest = largest.max(delta.abs());
                b[j] += delta;
                for i in 0..n {
                    let v = delta * col[i];
                    if j < k {
                        let old = trend(self.growth, eta[i]).0;
                        eta[i] += v;
                        err[i] -= trend(self.growth, eta[i]).0 - old;
                    } else {
                        err[i] -= v;
                    }
                }
            }
            if largest < 1e-8 {
                converged = true;
                break;
            }
        }
        if b.iter().any(|v| !v.is_finite()) || err.iter().any(|v| !(v * scale).is_finite()) {
            return Err("fit diverged");
        }
        Ok(Fit {
            spec: self.clone(),
            n,
            scale,
            offset,
            holidays: holidays.len(),
            converged,
            coefficients: b,
            residuals: err.iter().map(|v| v * scale).collect(),
        })
    }
}
impl Fit {
    /// Independent observation noise only. Future trend breaks are excluded.
    pub fn intervals(&self, h: usize, holidays: &[Vec<f64>], z: f64) -> Result<Vec<(f64, f64)>> {
        if !z.is_finite() || z <= 0. {
            return Err("invalid critical value");
        }
        let half = z * (self.residuals.iter().map(|v| v * v).sum::<f64>() / self.n as f64).sqrt();
        Ok(self
            .forecast(h, holidays)?
            .into_iter()
            .map(|v| (v - half, v + half))
            .collect())
    }
    pub fn bootstrap(
        &self,
        h: usize,
        holidays: &[Vec<f64>],
        level: f64,
        draws: usize,
        seed: u64,
    ) -> Result<Vec<(f64, f64)>> {
        if h == 0 {
            return Err("empty horizon");
        }
        let mut impulse = vec![0.; h];
        impulse[0] = 1.;
        crate::bootstrap(
            &self.forecast(h, holidays)?,
            &impulse,
            &self.residuals,
            level,
            draws,
            seed,
        )
    }
    pub fn forecast(&self, h: usize, holidays: &[Vec<f64>]) -> Result<Vec<f64>> {
        if h == 0 || self.holidays != holidays.len() || self.n.checked_add(h).is_none() {
            return Err("invalid horizon or holiday count");
        }
        let x = design(&self.spec, self.n, h, self.n, holidays)?;
        let k = self.spec.changepoints.len() + 2;
        (0..h)
            .map(|i| {
                let dot = |r: std::ops::Range<usize>| {
                    r.map(|j| self.coefficients[j] * x[j][i]).sum::<f64>()
                };
                let value = self.offset
                    + self.scale * (trend(self.spec.growth, dot(0..k)).0 + dot(k..x.len()));
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or("nonfinite Prophet forecast")
            })
            .collect()
    }
}
