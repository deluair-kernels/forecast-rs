//! Trigonometric innovations state space models (De Livera, Hyndman & Snyder, 2011).
use crate::{minimize, Result};
use std::f64::consts::TAU;

#[derive(Clone, Debug)]
struct Wave {
    c: f64,
    s: f64,
    x: f64,
    y: f64,
    group: usize,
}

#[derive(Clone, Debug, Default)]
struct State {
    level: f64,
    slope: f64,
    waves: Vec<Wave>,
    d: [f64; 2],
    e: [f64; 2],
}

#[derive(Clone, Debug, Default)]
struct Params {
    alpha: f64,
    beta: f64,
    phi: f64,
    gamma: Vec<[f64; 2]>,
    ar: [f64; 2],
    ma: [f64; 2],
}

/// Residuals and innovation variance are on the transformed scale.
#[derive(Clone, Debug)]
pub struct Tbats {
    pub residuals: Vec<f64>,
    pub variance: f64,
    pub aic: f64,
    pub lambda: Option<f64>,
    pub arma: (usize, usize),
    /// Periods paired with their selected maximum harmonic indices.
    pub harmonics: Vec<(f64, usize)>,
    state: State,
    params: Params,
}

impl State {
    // The ARMA disturbance d drives level, slope and both seasonal coordinates.
    // Only e, its unpredictable part, contributes to the innovation likelihood.
    #[inline]
    fn step(&mut self, p: &Params, observation: Option<f64>, shock: f64) -> (f64, f64) {
        let predictable =
            p.ar[0] * self.d[0] + p.ar[1] * self.d[1] + p.ma[0] * self.e[0] + p.ma[1] * self.e[1];
        self.slope *= p.phi;
        self.level += self.slope;
        let mut prediction = self.level + predictable;
        for w in &mut self.waves {
            (w.x, w.y) = (w.c * w.x + w.s * w.y, w.c * w.y - w.s * w.x);
            prediction += w.x;
        }
        let e = observation.map_or(shock, |z| z - prediction);
        let d = predictable + e;
        self.level += p.alpha * d;
        self.slope += p.beta * d;
        for w in &mut self.waves {
            let [g1, g2] = p.gamma[w.group];
            w.x += g1 * d;
            w.y += g2 * d;
        }
        self.d = [d, self.d[0]];
        self.e = [e, self.e[0]];
        (prediction + shock, e)
    }
}

impl Tbats {
    fn inverse(&self, z: f64) -> Result<f64> {
        let x = match self.lambda {
            None => z,
            Some(0.) => z.exp(),
            Some(l) if 1. + l * z >= 0. => ((l * z).ln_1p() / l).exp(),
            _ => return Err("TBATS forecast outside Box-Cox domain"),
        };
        x.is_finite()
            .then_some(x)
            .ok_or("non-finite TBATS forecast")
    }
    /// Back-transformed conditional medians.
    pub fn forecast(&self, h: usize) -> Result<Vec<f64>> {
        let mut state = self.state.clone();
        (0..h)
            .map(|_| self.inverse(state.step(&self.params, None, 0.).0))
            .collect()
    }
    fn impulse(&self, h: usize) -> Vec<f64> {
        let mut state = State {
            waves: self
                .state
                .waves
                .iter()
                .map(|w| Wave { x: 0., y: 0., ..*w })
                .collect(),
            ..State::default()
        };
        (0..h)
            .map(|i| {
                state
                    .step(&self.params, None, if i == 0 { 1. } else { 0. })
                    .0
            })
            .collect()
    }
    /// Conditional Gaussian limits for a positive standard-normal critical value.
    pub fn intervals(&self, h: usize, z: f64) -> Result<Vec<(f64, f64)>> {
        if !z.is_finite() || z <= 0. {
            return Err("invalid critical value");
        }
        let mut state = self.state.clone();
        let mut ss = 0.;
        self.impulse(h)
            .into_iter()
            .map(|response| {
                ss += response * response;
                let center = state.step(&self.params, None, 0.).0;
                let half = z * (self.variance * ss).sqrt();
                Ok((self.inverse(center - half)?, self.inverse(center + half)?))
            })
            .collect()
    }
    /// Resample transformed innovations and invert the resulting quantiles.
    pub fn bootstrap(
        &self,
        h: usize,
        level: f64,
        draws: usize,
        seed: u64,
    ) -> Result<Vec<(f64, f64)>> {
        let mut state = self.state.clone();
        let point: Vec<_> = (0..h)
            .map(|_| state.step(&self.params, None, 0.).0)
            .collect();
        crate::bootstrap(
            &point,
            &self.impulse(h),
            &self.residuals,
            level,
            draws,
            seed,
        )?
        .into_iter()
        .map(|(lo, hi)| Ok((self.inverse(lo)?, self.inverse(hi)?)))
        .collect()
    }
    pub fn damping(&self) -> f64 {
        self.params.phi
    }
    pub fn ar(&self) -> &[f64] {
        &self.params.ar[..self.arma.0]
    }
    pub fn ma(&self) -> &[f64] {
        &self.params.ma[..self.arma.1]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Trend {
    None,
    Linear,
    Damped,
}

#[inline]
fn transform_log(log_y: f64, l: f64) -> f64 {
    if l == 0. {
        log_y
    } else {
        (l * log_y).exp_m1() / l
    }
}

fn transform(y: &[f64], logs: &[f64], lambda: Option<f64>, out: &mut [f64]) {
    match lambda {
        None => out.copy_from_slice(y),
        Some(0.) => out.copy_from_slice(logs),
        Some(l) => {
            for (z, v) in out.iter_mut().zip(logs) {
                *z = (l * v).exp_m1() / l
            }
        }
    }
}

// Projection on a line followed by Fourier projection of the detrended series.
// State time zero is one step before the first observation.
fn initialize(z: &[f64], trend: Trend, groups: &[(f64, usize)]) -> State {
    let n = z.len() as f64;
    let mean = z.iter().sum::<f64>() / n;
    let middle = (n + 1.) / 2.;
    let slope = z
        .iter()
        .enumerate()
        .map(|(i, v)| (i as f64 + 1. - middle) * (v - mean))
        .sum::<f64>()
        * 12.
        / (n * (n * n - 1.));
    let intercept = mean - middle * slope;
    let mut state = State {
        level: intercept,
        slope: if trend == Trend::None { 0. } else { slope },
        ..State::default()
    };
    let mut frequencies: Vec<f64> = Vec::new();
    for (group, &(period, k)) in groups.iter().enumerate() {
        for j in 1..=k {
            let frequency = j as f64 / period;
            if frequencies.iter().any(|f| (f - frequency).abs() < 1e-12) {
                continue;
            }
            frequencies.push(frequency);
            let (s, c) = if frequency == 0.5 {
                (0., -1.)
            } else {
                (TAU * frequency).sin_cos()
            };
            let (mut a, mut b) = (c, s);
            let (mut x, mut y) = (0., 0.);
            for (i, v) in z.iter().enumerate() {
                let r = v - intercept - (i + 1) as f64 * slope;
                x += r * a;
                y += r * b;
                (a, b) = (a * c - b * s, b * c + a * s);
            }
            state.waves.push(Wave {
                c,
                s,
                x: x * (if s == 0. { 1. } else { 2. }) / n,
                y: 2. * y / n,
                group,
            });
        }
    }
    state
}

// Convert first- and second-order reflection coefficients into stationary AR
// coefficients. Negate these for the plus-sign MA convention.
fn coefficients(values: &[f64]) -> [f64; 2] {
    match values {
        [a] => [*a, 0.],
        [a, b] => [a * (1. - b), *b],
        _ => [0.; 2],
    }
}

struct Data<'a> {
    y: &'a [f64],
    logs: Vec<f64>,
    log_sum: f64,
}

impl Data<'_> {
    fn fit(
        &self,
        groups: &[(f64, usize)],
        trend: Trend,
        lambda: Option<f64>,
        arma: (usize, usize),
        refine: bool,
    ) -> Option<Tbats> {
        let n = self.y.len() as f64;
        let mut z = vec![0.; self.y.len()];
        transform(self.y, &self.logs, lambda, &mut z);
        let mut state = initialize(&z, trend, groups);
        let mut p = Params {
            gamma: vec![[0.; 2]; groups.len()],
            ..Params::default()
        };
        let mut start = vec![0.25];
        let mut steps = vec![0.12];
        let mut ranges = vec![(0., 1.)];
        let mut add = |x: f64, step: f64, lo: f64, hi: f64| {
            start.push(x);
            steps.push(step);
            ranges.push((lo, hi));
        };
        if trend != Trend::None {
            add(0.02, 0.03, 0., 1.)
        }
        if trend == Trend::Damped {
            add(0.96, 0.025, 0.8, 1.)
        }
        for &(period, k) in groups {
            let scale = 1. / k as f64;
            add(0.04 * scale, 0.05 * scale, -scale, scale);
            if period != 2. {
                add(0., 0.03 * scale, -scale, scale)
            }
        }
        for _ in 0..arma.0 + arma.1 {
            add(0., 0.2, -0.995, 0.995)
        }
        if let Some(l) = lambda {
            add(l, 0.1, 0., 1.)
        }
        let count = start.len();
        let mean = z.iter().sum::<f64>() / n;
        let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        let mut initial = vec![state.level];
        let mut scales = vec![sd * 0.1];
        if trend != Trend::None {
            initial.push(state.slope);
            scales.push(sd / n)
        }
        for w in &state.waves {
            initial.push(w.x);
            scales.push(sd * 0.05);
            if w.s != 0. {
                initial.push(w.y);
                scales.push(sd * 0.05)
            }
        }
        let k = count + initial.len() + 1;
        if k as f64 >= n {
            return None;
        }
        start.extend(initial);
        steps.extend(scales);
        let mut residuals = vec![0.; z.len()];
        let mut transformed_at = lambda;
        let mut evaluate = |v: &[f64], save: bool| {
            if v.iter()
                .zip(&ranges)
                .any(|(&x, &(lo, hi))| x < lo || x > hi || !x.is_finite())
            {
                return f64::INFINITY;
            }
            let mut q = v.iter().copied();
            p.alpha = q.next().unwrap();
            p.beta = if trend != Trend::None {
                q.next().unwrap()
            } else {
                0.
            };
            if p.beta > p.alpha {
                return f64::INFINITY;
            }
            p.phi = match trend {
                Trend::None => 0.,
                Trend::Linear => 1.,
                Trend::Damped => q.next().unwrap(),
            };
            for (g, &(period, _)) in p.gamma.iter_mut().zip(groups) {
                *g = [
                    q.next().unwrap(),
                    if period != 2. { q.next().unwrap() } else { 0. },
                ];
            }
            let r = &v[v.len() - q.len()..];
            p.ar = coefficients(&r[..arma.0]);
            p.ma = coefficients(&r[arma.0..arma.0 + arma.1]).map(|v| -v);
            let mut jac = 0.;
            let (mut scale, mut shift) = (1., 0.);
            if let Some(seed) = lambda {
                let l = v[count - 1];
                if transformed_at != Some(l) {
                    transform(self.y, &self.logs, Some(l), &mut z);
                    transformed_at = Some(l);
                }
                jac = 2. * (1. - l) * self.log_sum;
                // Change the origin and units of the initial state at the geometric
                // mean. Otherwise changing lambda alone can dwarf every other step.
                let center = self.log_sum / n;
                scale = ((l - seed) * center).exp();
                shift = transform_log(center, l) - scale * transform_log(center, seed);
            }
            let mut init = v[count..].iter().map(|v| v * scale);
            state.level = init.next().unwrap() + shift;
            state.slope = if trend != Trend::None {
                init.next().unwrap()
            } else {
                0.
            };
            state.d = [0.; 2];
            state.e = [0.; 2];
            for w in &mut state.waves {
                w.x = init.next().unwrap();
                w.y = if w.s != 0. { init.next().unwrap() } else { 0. };
            }
            let mut ss = 0.;
            for (&obs, r) in z.iter().zip(&mut residuals) {
                let error = state.step(&p, Some(obs), 0.).1;
                if save {
                    *r = error;
                }
                ss += error * error;
            }
            if !ss.is_finite() {
                return f64::INFINITY;
            }
            n * ((ss / n).max(f64::MIN_POSITIVE).ln() + 1. + TAU.ln()) + jac + 2. * k as f64
        };
        let mut trial = start.clone();
        let dynamic = minimize(&start[..count], &steps[..count], 100 + count * 15, |d| {
            trial[..count].copy_from_slice(d);
            evaluate(&trial, false)
        });
        start[..count].copy_from_slice(&dynamic);
        let best = if refine {
            minimize(&start, &steps, 100 * k, |v| evaluate(v, false))
        } else {
            start
        };
        let aic = evaluate(&best, true);
        if !aic.is_finite() {
            return None;
        }
        let variance = residuals.iter().map(|r| r * r).sum::<f64>() / n;
        Some(Tbats {
            params: p,
            state,
            residuals,
            variance,
            aic,
            lambda: lambda.map(|_| best[count - 1]),
            arma,
            harmonics: groups.to_vec(),
        })
    }
}

/// Select a TBATS model by conditional Gaussian AIC. Periods may be fractional.
/// The default search considers up to twelve harmonics per seasonal component.
pub fn tbats(y: &[f64], periods: &[f64]) -> Result<Tbats> {
    tbats_with_limit(y, periods, 12)
}

/// Raise or lower the harmonic limit to trade search time against seasonal detail.
pub fn tbats_with_limit(y: &[f64], periods: &[f64], limit: usize) -> Result<Tbats> {
    if y.len() < 8 || y.iter().any(|v| !v.is_finite()) {
        return Err("TBATS needs at least eight finite values");
    }
    if limit == 0
        || periods
            .iter()
            .any(|p| !p.is_finite() || *p < 2. || *p > y.len() as f64)
    {
        return Err("invalid TBATS period or harmonic limit");
    }
    if y.iter().all(|v| *v == y[0]) {
        return Ok(Tbats {
            residuals: vec![0.; y.len()],
            variance: 0.,
            aic: f64::NEG_INFINITY,
            lambda: None,
            arma: (0, 0),
            harmonics: vec![],
            state: State {
                level: y[0],
                ..State::default()
            },
            params: Params::default(),
        });
    }
    let logs: Vec<_> = if y.iter().all(|v| *v > 0.) {
        y.iter().map(|v| v.ln()).collect()
    } else {
        vec![]
    };
    let data = Data {
        y,
        log_sum: logs.iter().sum(),
        logs,
    };
    let mut periods = periods.to_vec();
    periods.sort_unstable_by(f64::total_cmp);
    periods.dedup();
    let mut best = None;
    for lambda in [None, Some(0.)] {
        if lambda.is_some() && data.logs.is_empty() {
            continue;
        }
        let mut groups = vec![];
        let mut score = data
            .fit(&groups, Trend::Linear, lambda, (0, 0), false)
            .map_or(f64::INFINITY, |m| m.aic);
        for &period in &periods {
            let mut chosen = 0;
            let max = limit.min((period * 0.5) as usize);
            for k in 1..=max {
                groups.push((period, k));
                let model = data.fit(&groups, Trend::Linear, lambda, (0, 0), false);
                groups.pop();
                if let Some(m) = model {
                    if m.aic < score {
                        chosen = k;
                        score = m.aic
                    }
                }
            }
            if chosen != 0 {
                groups.push((period, chosen))
            }
        }
        let mut structures = vec![vec![]];
        if !groups.is_empty() {
            structures.push(groups)
        }
        for structure in structures {
            for trend in [Trend::None, Trend::Linear, Trend::Damped] {
                if let Some(m) = data.fit(&structure, trend, lambda, (0, 0), true) {
                    if best
                        .as_ref()
                        .is_none_or(|(b, _): &(Tbats, Trend)| m.aic < b.aic)
                    {
                        best = Some((m, trend))
                    }
                }
            }
        }
    }
    let (mut best, trend) = best.ok_or("TBATS optimization failed")?;
    let mut candidates = vec![];
    for a in 0..=2 {
        for b in 0..=2 {
            if a + b > 0 {
                if let Some(m) = data.fit(&best.harmonics, trend, best.lambda, (a, b), false) {
                    candidates.push((m.aic, (a, b)));
                }
            }
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let lambda = best.lambda;
    for (_, order) in candidates.into_iter().take(3) {
        if let Some(m) = data.fit(&best.harmonics, trend, lambda, order, true) {
            if m.aic < best.aic {
                best = m
            }
        }
    }
    Ok(best)
}
