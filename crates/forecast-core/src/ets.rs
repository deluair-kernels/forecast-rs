//! Innovations state-space exponential smoothing. Parameters and normalized
//! initial states are fitted jointly by concentrated Gaussian likelihood.
use crate::{Result, minimize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Additive,
    Multiplicative,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trend {
    None,
    Additive,
    DampedAdditive,
    Multiplicative,
    DampedMultiplicative,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    None,
    Additive,
    Multiplicative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub error: Error,
    pub trend: Trend,
    pub season: Season,
}
impl Spec {
    fn damped(self) -> bool {
        matches!(
            self.trend,
            Trend::DampedAdditive | Trend::DampedMultiplicative
        )
    }
    fn growth(self) -> bool {
        matches!(
            self.trend,
            Trend::Multiplicative | Trend::DampedMultiplicative
        )
    }
    fn positive(self) -> bool {
        self.growth()
            || self.season == Season::Multiplicative
            || self.error == Error::Multiplicative
    }
}

#[derive(Clone, Debug)]
pub struct Ets {
    pub spec: Spec,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub phi: f64,
    pub aicc: f64,
    /// Innovations on the model's error scale (relative for multiplicative error).
    pub residuals: Vec<f64>,
    pub sigma2: f64,
    level: f64,
    slope: f64,
    seasonal: Vec<f64>,
    phase: usize,
}

impl Ets {
    // Initial seasonal factors sum to m (multiplicative) or 0 (additive).
    fn reset(&mut self, p: &[f64]) -> bool {
        let spec = self.spec;
        let mut params = p.iter().copied();
        self.alpha = params.next().unwrap();
        self.beta = if spec.trend != Trend::None {
            self.alpha * params.next().unwrap()
        } else {
            0.
        };
        self.gamma = if spec.season != Season::None {
            (1. - self.alpha) * params.next().unwrap()
        } else {
            0.
        };
        self.phi = if spec.damped() {
            params.next().unwrap()
        } else {
            1.
        };
        self.level = params.next().unwrap();
        self.slope = if spec.trend != Trend::None {
            params.next().unwrap()
        } else {
            0.
        };
        self.phase = 0;
        let m = self.seasonal.len();
        let mut remaining = if spec.season == Season::Multiplicative {
            m as f64
        } else {
            0.
        };
        for (s, x) in self.seasonal.iter_mut().zip(params) {
            *s = x;
            remaining -= x;
        }
        self.seasonal[m - 1] = remaining;
        (0.0001..=0.9999).contains(&self.alpha)
            && (0.0..=self.alpha).contains(&self.beta)
            && (0.0..=1. - self.alpha).contains(&self.gamma)
            && (!spec.damped() || (0.8..=0.98).contains(&self.phi))
            && (!spec.growth() || (self.level > 0. && self.slope > 0.))
            && (spec.season != Season::Multiplicative || self.seasonal.iter().all(|&v| v > 0.))
    }

    #[inline]
    fn prior(&self) -> (f64, f64, f64) {
        let (q, b) = match self.spec.trend {
            Trend::None => (self.level, 0.),
            Trend::Additive | Trend::DampedAdditive => {
                let b = self.phi * self.slope;
                (self.level + b, b)
            }
            Trend::Multiplicative => (self.level * self.slope, self.slope),
            Trend::DampedMultiplicative => {
                let b = self.slope.powf(self.phi);
                (self.level * b, b)
            }
        };
        let s = self.seasonal[self.phase];
        let f = match self.spec.season {
            Season::None => q,
            Season::Additive => q + s,
            Season::Multiplicative => q * s,
        };
        (q, b, f)
    }

    #[inline]
    fn advance(&mut self, q: f64, b: f64, delta: f64) -> bool {
        let s = &mut self.seasonal[self.phase];
        let correction = match self.spec.season {
            Season::None => delta,
            Season::Additive => {
                *s += self.gamma * delta;
                delta
            }
            Season::Multiplicative => {
                if q <= 0. {
                    return false;
                }
                let d = delta / *s;
                *s += self.gamma * delta / q;
                if *s <= 0. {
                    return false;
                }
                d
            }
        };
        self.slope = b + self.beta
            * (if self.spec.growth() {
                correction / self.level
            } else {
                correction
            });
        self.level = q + self.alpha * correction;
        self.phase += 1;
        if self.phase == self.seasonal.len() {
            self.phase = 0
        }
        self.level.is_finite()
            && self.slope.is_finite()
            && (!self.spec.growth() || (self.level > 0. && self.slope > 0.))
    }

    fn objective<const RECORD: bool>(&mut self, y: &[f64], params: &[f64]) -> f64 {
        if !self.reset(params) {
            return f64::INFINITY;
        }
        let mut ss = 0.;
        let mut jac = 0.;
        for (i, &v) in y.iter().enumerate() {
            let (q, b, f) = self.prior();
            let delta = v - f;
            let e = if self.spec.error == Error::Multiplicative {
                if f <= 0. {
                    return f64::INFINITY;
                }
                jac += f.ln();
                delta / f
            } else {
                delta
            };
            if RECORD {
                self.residuals[i] = e;
            }
            ss += e * e;
            if !self.advance(q, b, delta) {
                return f64::INFINITY;
            }
        }
        self.sigma2 = ss / y.len() as f64;
        if !self.sigma2.is_finite() {
            return f64::INFINITY;
        }
        y.len() as f64 * self.sigma2.max(f64::MIN_POSITIVE).ln() + 2. * jac
    }

    fn projection_state(&self) -> Self {
        Self {
            residuals: Vec::new(),
            seasonal: self.seasonal.clone(),
            ..*self
        }
    }

    pub fn forecast(&self, h: usize) -> Result<Vec<f64>> {
        if h == 0 {
            return Err("empty horizon");
        }
        let mut model = self.projection_state();
        let mut out = Vec::with_capacity(h);
        for _ in 0..h {
            let (q, b, f) = model.prior();
            if !f.is_finite() || (self.spec.positive() && f <= 0.) || !model.advance(q, b, 0.) {
                return Err("ETS projection left the model domain");
            }
            out.push(f);
        }
        Ok(out)
    }

    /// Symmetric bounds at z standard deviations. Exact second moments for
    /// additive state dynamics. Multiplicative errors give approximate coverage.
    pub fn analytical(&self, h: usize, z: f64) -> Result<Vec<(f64, f64)>> {
        if self.spec.growth() || self.spec.season == Season::Multiplicative {
            return Err("use bootstrap for nonlinear ETS states");
        }
        if !z.is_finite() || z <= 0. {
            return Err("expected positive finite z");
        }
        let means = self.forecast(h)?;
        let mut impulses = vec![0.; h];
        let mut trend = 0.;
        let mut increment = self.beta;
        for (lag, v) in impulses.iter_mut().enumerate().skip(1) {
            increment *= self.phi;
            trend += increment;
            let season = if lag % self.seasonal.len() == 0 {
                self.gamma
            } else {
                0.
            };
            *v = (self.alpha + trend + season).powi(2);
        }
        let mut innovations: Vec<f64> = Vec::new();
        let mut state_var = 0.;
        let mut bounds = Vec::with_capacity(h);
        for (t, mean) in means.into_iter().enumerate() {
            let variance = if self.spec.error == Error::Additive {
                state_var += impulses[t] * self.sigma2;
                self.sigma2
            } else {
                state_var = innovations
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| impulses[t - j] * v)
                    .sum();
                let variance = self.sigma2 * (mean * mean + state_var);
                innovations.push(variance);
                variance
            };
            let width = z * (state_var + variance).sqrt();
            if !width.is_finite() {
                return Err("ETS interval overflow");
            }
            bounds.push((mean - width, mean + width));
        }
        Ok(bounds)
    }
    /// Equal-tailed empirical intervals using centered, resampled innovations.
    /// Invalid nonlinear paths are rejected, with a bounded number of retries.
    pub fn bootstrap(
        &self,
        h: usize,
        coverage: f64,
        paths: usize,
        mut seed: u64,
    ) -> Result<Vec<(f64, f64)>> {
        if paths < 2 || !(coverage > 0. && coverage < 1.) {
            return Err("expected at least two paths and coverage in (0,1)");
        }
        if self.residuals.is_empty() {
            return Err("no ETS residuals to sample");
        }
        let center = self.residuals.iter().sum::<f64>() / self.residuals.len() as f64;
        let mut samples = vec![0.; h.checked_mul(paths).ok_or("interval size overflow")?];
        if h == 0 {
            return Err("empty horizon");
        }
        let mut model = self.projection_state();
        let mut accepted = 0;
        'trial: for _ in 0..paths.saturating_mul(10) {
            model.level = self.level;
            model.slope = self.slope;
            model.phase = self.phase;
            model.seasonal.copy_from_slice(&self.seasonal);
            for row in samples.chunks_exact_mut(paths) {
                let (q, b, f) = model.prior();
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let i = ((seed as u128 * self.residuals.len() as u128) >> 64) as usize;
                let e = self.residuals[i] - center;
                let delta = if self.spec.error == Error::Additive {
                    e
                } else {
                    f * e
                };
                let y = f + delta;
                if !y.is_finite()
                    || (self.spec.positive() && (f <= 0. || y <= 0.))
                    || !model.advance(q, b, delta)
                {
                    continue 'trial;
                }
                row[accepted] = y;
            }
            accepted += 1;
            if accepted == paths {
                break;
            }
        }
        if accepted < paths {
            return Err("too few valid ETS bootstrap paths");
        }
        let tail = (1. - coverage) * 0.5;
        Ok(samples
            .chunks_exact_mut(paths)
            .map(|row| {
                row.sort_unstable_by(f64::total_cmp);
                let quantile = |p: f64| {
                    let x = p * (paths - 1) as f64;
                    let a = row[x.floor() as usize];
                    let b = row[x.ceil() as usize];
                    a + (b - a) * x.fract()
                };
                (quantile(tail), quantile(1. - tail))
            })
            .collect())
    }
}

fn initial(y: &[f64], m: usize, spec: Spec) -> (Vec<f64>, Vec<f64>) {
    let mut p = vec![0.2];
    let mut step = vec![0.08];
    if spec.trend != Trend::None {
        p.push(0.2);
        step.push(0.1)
    }
    if spec.season != Season::None {
        p.push(0.1);
        step.push(0.05)
    }
    if spec.damped() {
        p.push(0.94);
        step.push(0.02)
    }
    let n = if spec.season == Season::None {
        y.len().min(10)
    } else {
        m * 2
    };
    let mean = y[..n].iter().sum::<f64>() / n as f64;
    let scale = y[..n]
        .iter()
        .map(|v| v.abs())
        .fold(0., f64::max)
        .max(f64::MIN_POSITIVE);
    let mid = (n as f64 + 1.) * 0.5;
    let mut slope = if spec.trend == Trend::None {
        0.
    } else if m > 1 {
        y[m..n].iter().zip(y).map(|(a, b)| a - b).sum::<f64>() / (m as f64).powi(2)
    } else {
        y[..n]
            .iter()
            .enumerate()
            .map(|(i, v)| (i as f64 + 1. - mid) * (v - mean))
            .sum::<f64>()
            * 12.
            / (n as f64 * ((n as f64).powi(2) - 1.))
    };
    if spec.positive() && mid * slope.abs() >= mean {
        slope = 0.
    }
    p.push(mean - mid * slope);
    step.push(0.05 * scale);
    if spec.growth() {
        p.push((slope / mean).exp());
        step.push(0.005)
    } else if spec.trend != Trend::None {
        p.push(slope);
        step.push(0.01 * scale)
    }
    if m > 1 {
        let mut seasonal = vec![0.; m];
        for (i, &v) in y[..n].iter().enumerate() {
            let base = mean + (i as f64 + 1. - mid) * slope;
            seasonal[i % m] += 0.5
                * if spec.season == Season::Additive {
                    v - base
                } else {
                    v / base
                };
        }
        let factor = if spec.season == Season::Multiplicative {
            m as f64 / seasonal.iter().sum::<f64>()
        } else {
            1.
        };
        for &s in &seasonal[..m - 1] {
            p.push(factor * s);
            step.push(if spec.season == Season::Additive {
                0.025 * scale
            } else {
                0.025
            });
        }
    }
    (p, step)
}

/// Fit a specified model. Seasonality requires at least two complete periods.
pub fn fit_ets(y: &[f64], period: usize, spec: Spec) -> Result<Ets> {
    if period == 0 {
        return Err("expected positive period");
    }
    if y.len() < 5 || !y.iter().all(|v| v.is_finite()) {
        return Err("ETS needs at least five finite observations");
    }
    if spec.positive() && y.iter().any(|&v| v <= 0.) {
        return Err("multiplicative ETS requires positive observations");
    }
    let m = if spec.season == Season::None {
        1
    } else {
        period
    };
    if m == 0 || (spec.season != Season::None && (m < 2 || m > y.len() / 2)) {
        return Err("seasonal ETS needs two complete cycles and period >= 2");
    }
    let (mut p, steps) = initial(y, m, spec);
    let k = (p.len() + 1) as f64;
    let n = y.len() as f64;
    if n <= k + 1. {
        return Err("insufficient observations for ETS AICc");
    }
    let mut model = Ets {
        spec,
        alpha: 0.,
        beta: 0.,
        gamma: 0.,
        phi: 1.,
        aicc: 0.,
        residuals: vec![0.; y.len()],
        sigma2: 0.,
        level: 0.,
        slope: 0.,
        seasonal: vec![0.; m],
        phase: 0,
    };
    // Keep simplex storage bounded for long seasonal periods.
    let block = 32;
    for _ in 0..if p.len() > block { 2 } else { 1 } {
        for lo in (0..p.len()).step_by(block) {
            let hi = (lo + block).min(p.len());
            let start = p[lo..hi].to_vec();
            let best = minimize(&start, &steps[lo..hi], 200 * (hi - lo), |x| {
                p[lo..hi].copy_from_slice(x);
                model.objective::<false>(y, &p)
            });
            p[lo..hi].copy_from_slice(&best);
        }
    }
    let deviance = model.objective::<true>(y, &p);
    model.aicc = deviance + n * (1. + (2. * std::f64::consts::PI).ln()) + 2. * k * n / (n - k - 1.);
    if !model.aicc.is_finite() {
        return Err("ETS optimization failed");
    }
    model.forecast(1)?;
    Ok(model)
}

/// Compare all applicable error, trend, damping and seasonal combinations by AICc.
pub fn auto_ets(y: &[f64], period: usize) -> Result<Ets> {
    let mut specs = Vec::new();
    for error in [Error::Additive, Error::Multiplicative] {
        for trend in [
            Trend::None,
            Trend::Additive,
            Trend::DampedAdditive,
            Trend::Multiplicative,
            Trend::DampedMultiplicative,
        ] {
            for season in [Season::None, Season::Additive, Season::Multiplicative] {
                specs.push(Spec {
                    error,
                    trend,
                    season,
                });
            }
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(6);
    let best = std::thread::scope(|scope| {
        let jobs: Vec<_> = specs
            .chunks(specs.len().div_ceil(workers))
            .map(|batch| {
                scope.spawn(move || {
                    batch
                        .iter()
                        .filter_map(|&spec| fit_ets(y, period, spec).ok())
                        .min_by(|a, b| a.aicc.total_cmp(&b.aicc))
                })
            })
            .collect();
        jobs.into_iter()
            .filter_map(|job| job.join().unwrap())
            .min_by(|a, b| a.aicc.total_cmp(&b.aicc))
    });
    best.ok_or("no estimable ETS model")
}

/// Score a grid of damped Holt models by one-step squared error. A panel
/// contains contiguous series of equal length. Parameters are (alpha,
/// beta_star, phi), so the innovation coefficient on slope is alpha*beta_star.
/// Each series starts at its first observation with a zero slope.
pub fn holt_grid(
    panel: &[f64],
    n: usize,
    grid: &[[f64; 3]],
    scores: &mut [f64],
    workers: usize,
) -> Result<()> {
    if n < 2
        || panel.is_empty()
        || !panel.len().is_multiple_of(n)
        || grid.is_empty()
        || (panel.len() / n).checked_mul(grid.len()) != Some(scores.len())
        || workers == 0
        || grid.iter().flatten().any(|v| !(0.0..=1.).contains(v))
    {
        return Err("invalid Holt grid or panel dimensions");
    }
    // Split at parameter tiles so that a worker can take part of a
    // series when the panel width isn't divisible by the thread count.
    const LANES: usize = 16;
    let tiles = grid.len().div_ceil(LANES);
    let tasks = tiles * (panel.len() / n);
    let chunk = tasks.div_ceil(workers.min(tasks));
    let offset = |task: usize| (task / tiles) * grid.len() + (task % tiles) * LANES;
    let score = |first: usize, mut dst: &mut [f64]| {
        for task in first..(first + chunk).min(tasks) {
            let start = (task / tiles) * n;
            let y = &panel[start..start + n];
            let k = (task % tiles) * LANES;
            let params = &grid[k..(k + LANES).min(grid.len())];
            let mut gain = [0.; LANES];
            let mut beta = [0.; LANES];
            let mut phi = [0.; LANES];
            for (j, &[a, b, p]) in params.iter().enumerate() {
                beta[j] = p * a * b;
                gain[j] = a + beta[j];
                phi[j] = p;
            }
            // Carry the next forecast and damped slope instead of
            // rebuilding the prior from the level on every iteration.
            let mut pred = [y[0]; LANES];
            let mut trend = [0.; LANES];
            let mut ss = [0.; LANES];
            for &value in &y[1..] {
                for j in 0..LANES {
                    let e = value - pred[j];
                    let drift = phi[j] * trend[j];
                    pred[j] = gain[j].mul_add(e, pred[j] + drift);
                    trend[j] = beta[j].mul_add(e, drift);
                    ss[j] = e.mul_add(e, ss[j]);
                }
            }
            let (loss, rest) = dst.split_at_mut(params.len());
            loss.copy_from_slice(&ss[..params.len()]);
            dst = rest;
        }
    };
    std::thread::scope(|scope| {
        let mut rest = &mut *scores;
        for first in (0..tasks).step_by(chunk) {
            if first + chunk >= tasks {
                score(first, rest);
                break;
            }
            let (dst, tail) = rest.split_at_mut(offset(first + chunk) - offset(first));
            scope.spawn(move || score(first, dst));
            rest = tail;
        }
    });
    // Every input contributes to an SSE, so NaN/Inf propagate to this check.
    if !scores.iter().all(|x| x.is_finite()) {
        return Err("Holt score overflow");
    }
    Ok(())
}

/// Rolling one-step predictions for the selected grid parameter triple.
/// The first output predicts y[1] using y[0].
pub fn holt_rolling(y: &[f64], [alpha, beta_star, phi]: [f64; 3]) -> Result<Vec<f64>> {
    if y.len() < 2
        || y.iter().any(|v| !v.is_finite())
        || [alpha, beta_star, phi]
            .iter()
            .any(|v| !(0.0..=1.).contains(v))
    {
        return Err("invalid Holt observations or parameters");
    }
    let (mut level, mut slope) = (y[0], 0.);
    let mut predictions = Vec::with_capacity(y.len() - 1);
    for &value in &y[1..] {
        let trend = phi * slope;
        let pred = level + trend;
        if !pred.is_finite() {
            return Err("Holt prediction overflow");
        }
        predictions.push(pred);
        let e = value - pred;
        level = pred + alpha * e;
        slope = trend + alpha * beta_star * e;
    }
    Ok(predictions)
}
