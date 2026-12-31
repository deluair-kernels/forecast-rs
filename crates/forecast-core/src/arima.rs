//! Regression with multiplicative seasonal ARIMA errors.
use crate::{Result, minimize};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct Arima {
    /// (p,d,q) and (P,D,Q,period).
    pub order: [usize; 3],
    pub seasonal: [usize; 4],
    pub aicc: f64,
    pub sigma2: f64,
    /// Standardized to unit innovation gain, in observation units.
    pub residuals: Vec<f64>,
    pub coefficients: Vec<f64>,
    /// Mean of the differenced regression errors.
    pub mean: f64,
    /// Lag polynomials including the unit constant.
    pub ar: Vec<f64>,
    pub ma: Vec<f64>,
    pub exact: bool,
    history: Vec<f64>,
    delta: Vec<f64>,
    errors: Vec<f64>,
    initial: Vec<f64>,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn lag(a: &[f64], y: &[f64]) -> f64 {
    a.iter()
        .skip(1)
        .zip(y.iter().rev())
        .map(|(x, y)| x * y)
        .sum()
}
fn convolution(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.; a.len() + b.len() - 1];
    for (i, v) in a.iter().enumerate() {
        for (j, w) in b.iter().enumerate() {
            c[i + j] += v * w;
        }
    }
    c
}
fn response(ar: &[f64], ma: &[f64], h: usize) -> Vec<f64> {
    let mut psi = Vec::with_capacity(h);
    for i in 0..h {
        psi.push(ma.get(i).copied().unwrap_or_default() - lag(ar, &psi));
    }
    psi
}
impl Arima {
    pub fn impulse_response(&self, h: usize) -> Vec<f64> {
        response(&convolution(&self.ar, &self.delta), &self.ma, h)
    }
    /// Innovation-only uncertainty with fitted parameters held fixed.
    pub fn standard_errors(&self, h: usize) -> Vec<f64> {
        let mut v = 0.;
        self.impulse_response(h)
            .into_iter()
            .map(|p| {
                v += self.sigma2 * p * p;
                v.sqrt()
            })
            .collect()
    }
    /// Gaussian limits conditional on fitted coefficients, using an infinite past.
    pub fn intervals(&self, h: usize, future: &[Vec<f64>], z: f64) -> Result<Vec<(f64, f64)>> {
        if !z.is_finite() || z <= 0. {
            return Err("invalid critical value");
        }
        Ok(self
            .forecast(h, future)?
            .into_iter()
            .zip(self.standard_errors(h))
            .map(|(v, s)| (v - z * s, v + z * s))
            .collect())
    }
    pub fn bootstrap(
        &self,
        h: usize,
        future: &[Vec<f64>],
        level: f64,
        draws: usize,
        seed: u64,
    ) -> Result<Vec<(f64, f64)>> {
        crate::bootstrap(
            &self.forecast(h, future)?,
            &self.impulse_response(h),
            &self.residuals,
            level,
            draws,
            seed,
        )
    }
    pub fn forecast(&self, h: usize, future: &[Vec<f64>]) -> Result<Vec<f64>> {
        validate_x(future, h, self.coefficients.len())?;
        let mut y = self.history.clone();
        let mut z = self.errors.clone();
        let mut out = Vec::with_capacity(h);
        for i in 0..h {
            let w = if let Some(&v) = self.initial.get(i) {
                v
            } else {
                let ma = if self.exact {
                    0.
                } else {
                    self.ma
                        .iter()
                        .skip(i + 1)
                        .zip(self.residuals.iter().rev())
                        .map(|(a, b)| a * b)
                        .sum()
                };
                ma - lag(&self.ar, &z)
            };
            let value = w + self.mean - lag(&self.delta, &y);
            y.push(value);
            z.push(w);
            let reg = future.get(i).map_or(0., |x| dot(&self.coefficients, x));
            if !(value + reg).is_finite() {
                return Err("nonfinite ARIMA prediction");
            }
            out.push(value + reg);
        }
        Ok(out)
    }
}
fn validate_x(x: &[Vec<f64>], n: usize, k: usize) -> Result<()> {
    if (x.len() != n && !(k == 0 && x.is_empty()))
        || x.iter()
            .any(|r| r.len() != k || !r.iter().all(|v| v.is_finite()))
    {
        return Err("expected one finite row per time point and matching regressor count");
    }
    Ok(())
}
fn variance_sum(x: &[f64]) -> f64 {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    x.iter().map(|v| (v - m).powi(2)).sum()
}
// Level KPSS, Bartlett long-run variance, short bandwidth, 5% critical value.
fn difference_needed(y: &[f64]) -> bool {
    if y.iter().all(|&v| v == y[0]) {
        return false;
    }
    let n = y.len() as f64;
    let mut sum = 0.;
    let mean = y.iter().sum::<f64>() / n;
    let e: Vec<_> = y.iter().map(|v| v - mean).collect();
    let eta = e
        .iter()
        .map(|v| {
            sum += v;
            sum * sum
        })
        .sum::<f64>()
        / n;
    let l = (4. * (n / 100.).powf(0.25)) as usize;
    let mut v = dot(&e, &e);
    for j in 1..=l {
        v += 2. * (1. - j as f64 / (l + 1) as f64) * dot(&e, &e[j..]);
    }
    v > 0. && eta > 0.463 * v
}
fn difference(x: &[f64], m: usize) -> Vec<f64> {
    x[m..].iter().zip(x).map(|(a, b)| a - b).collect()
}
// Modified Gram-Schmidt on whitened columns, response last.
fn regress(data: &mut [Vec<f64>], r: &mut [f64], beta: &mut [f64]) -> Option<()> {
    let k = beta.len();
    for j in 0..k {
        let (left, right) = data.split_at_mut(j + 1);
        let q = &mut left[j];
        let norm = dot(q, q).sqrt();
        if !(norm.is_finite() && norm > 0.) {
            return None;
        }
        r[j * (k + 1) + j] = norm;
        for v in &mut *q {
            *v /= norm;
        }
        for (i, x) in right.iter_mut().enumerate() {
            let scale = dot(x, x);
            let proj = dot(q, x);
            r[j * (k + 1) + j + 1 + i] = proj;
            for (v, u) in x.iter_mut().zip(q.iter()) {
                *v -= proj * u;
            }
            if j + 1 + i < k && dot(x, x) < 1e-24 * scale {
                return None;
            }
        }
    }
    for j in (0..k).rev() {
        let row = &r[j * (k + 1)..];
        beta[j] = (row[k] - dot(&row[j + 1..], &beta[j + 1..])) / row[j];
    }
    Some(())
}

// Reflection coefficients parameterize stable AR and invertible MA factors.
fn factor(x: &[f64]) -> [f64; 6] {
    // The search caps ordinary orders at five and seasonal orders at two.
    let mut p = [0.; 6];
    p[0] = 1.;
    for (j, v) in x.iter().enumerate() {
        let rho = v.tanh() * 0.999;
        let n = j + 1;
        for i in 1..=j.div_ceil(2) {
            let (a, b) = (p[i], p[n - i]);
            p[i] = a - rho * b;
            p[n - i] = b - rho * a;
        }
        p[n] = -rho;
    }
    p
}
// Schur step-down on P(1.01 B) checks the root margin without a dense
// companion matrix. Seasonal factors are polynomials in B^period.
fn root_margin(x: &[f64], period: usize) -> bool {
    let mut a = factor(x);
    for (i, v) in a.iter_mut().enumerate().take(x.len() + 1).skip(1) {
        if *v != 0. {
            *v *= 1.01_f64.powf((period * i) as f64);
        }
    }
    for k in (1..=x.len()).rev() {
        let reflection = a[k];
        if !reflection.is_finite() || reflection.abs() >= 1. {
            return false;
        }
        let old = a;
        for i in 1..k {
            a[i] = (old[i] - reflection * old[k - i]) / (1. - reflection * reflection);
        }
    }
    true
}
fn product(ordinary: &[f64], seasonal: &[f64], m: usize, out: &mut [f64]) {
    let a = factor(ordinary);
    let b = factor(seasonal);
    // Ordinary order is smaller than m whenever seasonal terms are present.
    for (j, &v) in b[..=seasonal.len()].iter().enumerate() {
        for (i, &u) in a[..=ordinary.len()].iter().enumerate() {
            out[j * m + i] = v * u;
        }
    }
}
fn lags(p: usize, b: usize, m: usize) -> Vec<usize> {
    (0..=b)
        .flat_map(|j| (0..=p).map(move |i| j * m + i))
        .skip(1)
        .collect()
}

struct Workspace {
    matrix: Vec<Vec<f64>>,
    psi: Vec<f64>,
    gamma: Vec<f64>,
    a: Vec<f64>,
}
impl Workspace {
    fn new(k: usize, q: usize, n: usize) -> Self {
        Self {
            matrix: vec![vec![0.; k + 1]; k],
            psi: Vec::with_capacity(q),
            gamma: Vec::with_capacity(n),
            a: vec![1.; n],
        }
    }
}
// Solve the inhomogeneous Yule-Walker system for stationary ARMA covariance.
fn covariance(ar: &[f64], ma: &[f64], n: usize, work: &mut Workspace) -> Option<()> {
    let k = ar.len();
    let psi = &mut work.psi;
    psi.clear();
    for &v in ma {
        psi.push(v - lag(ar, psi));
    }
    let matrix = &mut work.matrix;
    for (i, row) in matrix.iter_mut().enumerate() {
        row.fill(0.);
        for (j, v) in ar.iter().enumerate() {
            row[i.abs_diff(j)] += v;
        }
        row[k] = dot(ma.get(i..).unwrap_or_default(), psi);
    }
    for i in 0..k {
        let pivot = (i..k).max_by(|&a, &b| matrix[a][i].abs().total_cmp(&matrix[b][i].abs()))?;
        matrix.swap(i, pivot);
        let diag = matrix[i][i];
        if diag.abs() < 1e-13 {
            return None;
        }
        for v in &mut matrix[i][i..] {
            *v /= diag;
        }
        let (before, rest) = matrix.split_at_mut(i);
        let (pivot, after) = rest.split_first_mut()?;
        for row in before.iter_mut().chain(after) {
            let a = row[i];
            for (v, p) in row[i..].iter_mut().zip(&pivot[i..]) {
                *v -= a * p;
            }
        }
    }
    let gamma = &mut work.gamma;
    gamma.clear();
    gamma.extend(matrix.iter().map(|row| row[k]));
    for i in k..n {
        gamma.push(dot(ma.get(i..).unwrap_or_default(), psi) - lag(ar, gamma));
    }
    Some(())
}

// Durbin-Levinson innovations with optional continuation at conditional means.
fn whiten(
    src: &[Vec<f64>],
    out: &mut [Vec<f64>],
    ar: &[f64],
    ma: &[f64],
    initial: &mut [f64],
    work: &mut Workspace,
) -> Option<f64> {
    let n = src[0].len();
    let end = n + initial.len();
    covariance(ar, ma, end, work)?;
    let gamma = &work.gamma;
    let a = &mut work.a;
    let mut v = gamma[0];
    let mut logdet = 0.;
    for t in 0..end {
        if t > 0 {
            let rho = (gamma[t] + lag(&a[..t], &gamma[1..t])) / v;
            for j in 1..=t / 2 {
                let (l, r) = (a[j], a[t - j]);
                a[j] = l - rho * r;
                a[t - j] = r - rho * l;
            }
            a[t] = -rho;
            v *= 1. - rho * rho;
        }
        if v <= 0. || !v.is_finite() {
            return None;
        }
        if t < n {
            logdet += v.ln();
            for (y, z) in src.iter().zip(out.iter_mut()) {
                z[t] = (y[t] + lag(&a[..=t], &y[..t])) / v.sqrt();
            }
        } else {
            let i = t - n;
            initial[i] = -lag(&a[..=i], &initial[..i]) - lag(&a[i..=t], &src[0]);
        }
    }
    Some(logdet)
}

struct Fit {
    aicc: f64,
    order: [usize; 4],
    constant: bool,
    ar: Vec<f64>,
    ma: Vec<f64>,
    beta: Vec<f64>,
    residuals: Vec<f64>,
    sigma2: f64,
}
fn fit(data: &[Vec<f64>], m: usize, order: [usize; 4], constant: bool, exact: bool) -> Option<Fit> {
    let dim = order.iter().sum::<usize>();
    let n = data[0].len();
    let cols = data.len() - 1 + usize::from(constant);
    let k = dim + cols + 1;
    if n <= k + 1 {
        return None;
    }
    let mut src = data.to_vec();
    if constant {
        src.insert(cols - 1, vec![1.; n]);
    }
    let mut z = src.clone();
    let mut beta = vec![0.; cols];
    let mut r = vec![0.; cols * (cols + 1)];
    let [p, q, b, c] = order;
    let mut ar = vec![0.; 1 + p + b * m];
    let mut ma = vec![0.; 1 + q + c * m];
    let ar_lags = lags(p, b, m);
    let ma_lags = lags(q, c, m);
    let mut work = exact.then(|| Workspace::new(ar.len(), ma.len(), n));
    let mut eval = |x: &[f64]| {
        product(&x[..p], &x[p + q..p + q + b], m, &mut ar);
        product(&x[p..p + q], &x[p + q + b..], m, &mut ma);
        let det = if let Some(work) = work.as_mut() {
            let Some(value) = whiten(&src, &mut z, &ar, &ma, &mut [], work) else {
                return f64::INFINITY;
            };
            value
        } else {
            for (y, w) in src.iter().zip(&mut z) {
                for t in 0..n {
                    let mut e = y[t];
                    for &i in &ar_lags {
                        if i > t {
                            break;
                        }
                        e += ar[i] * y[t - i];
                    }
                    for &i in &ma_lags {
                        if i > t {
                            break;
                        }
                        e -= ma[i] * w[t - i];
                    }
                    w[t] = e;
                }
            }
            0.
        };
        if regress(&mut z, &mut r, &mut beta).is_none() {
            return f64::INFINITY;
        }
        let variance = dot(&z[cols], &z[cols]) / n as f64;
        if !variance.is_finite() {
            return f64::INFINITY;
        }
        let nf = n as f64;
        let k = k as f64;
        nf * ((std::f64::consts::TAU).ln() + 1. + variance.max(f64::MIN_POSITIVE).ln())
            + det
            + 2. * k * nf / (nf - k - 1.)
    };
    let params = if dim == 0 {
        vec![]
    } else {
        minimize(&vec![0.; dim], &vec![0.18; dim], 100 * dim, &mut eval)
    };
    let aicc = eval(&params);
    if !aicc.is_finite()
        || !root_margin(&params[..p], 1)
        || !root_margin(&params[p..p + q], 1)
        || !root_margin(&params[p + q..p + q + b], m)
        || !root_margin(&params[p + q + b..], m)
    {
        return None;
    }

    let residuals = z.pop()?;
    let sigma2 = dot(&residuals, &residuals) / (n - k + 1) as f64;
    Some(Fit {
        aicc,
        order,
        constant,
        ar,
        ma,
        beta,
        residuals,
        sigma2,
    })
}

/// Hyndman-Khandakar stepwise search. Pass period 1 for nonseasonal data
/// and an empty slice for no exogenous regressors. Omit the intercept column.
pub fn auto_arima(y: &[f64], period: usize, x: &[Vec<f64>]) -> Result<Arima> {
    let n = y.len();
    let k = x.first().map_or(0, Vec::len);
    if n < 6 || k > n - 4 || period == 0 || !y.iter().all(|v| v.is_finite()) {
        return Err(
            "ARIMA needs a positive period, six finite observations and residual degrees of freedom",
        );
    }
    validate_x(x, n, k)?;
    let mut data: Vec<Vec<f64>> = (0..k).map(|j| x.iter().map(|r| r[j]).collect()).collect();
    data.push(y.to_vec());
    let mut probe = y.to_vec();
    if k > 0 {
        let mut raw = data.clone();
        raw.insert(0, vec![1.; n]);
        regress(
            &mut raw,
            &mut vec![0.; (k + 1) * (k + 2)],
            &mut vec![0.; k + 1],
        )
        .ok_or("dependent or constant regressors")?;
        probe = raw.pop().unwrap();
    }
    let seasonal = period > 1 && period <= n / 3;
    let mut delta = vec![1.];
    let mut d = 0;
    let mut big_d = 0;
    let usable = |columns: &[Vec<f64>], lag: usize| {
        columns[..k]
            .iter()
            .all(|c| variance_sum(&difference(c, lag)) > 0.)
    };
    if seasonal && variance_sum(&probe) > 0. && n - period > k + 3 && usable(&data, period) {
        let parts = crate::stl::stl(&probe, period, false)?;
        let combined: Vec<_> = parts
            .remainder
            .iter()
            .zip(&parts.seasonal[0])
            .map(|(r, s)| r + s)
            .collect();
        if variance_sum(&parts.remainder) < 0.36 * variance_sum(&combined) {
            big_d = 1;
            delta.resize(period + 1, 0.);
            delta[period] = -1.;
            probe = difference(&probe, period);
            for c in &mut data {
                *c = difference(c, period);
            }
        }
    }
    while d < 2 && probe.len() > k + 4 && difference_needed(&probe) && usable(&data, 1) {
        d += 1;
        delta = convolution(&delta, &[1., -1.]);
        probe = difference(&probe, 1);
        for c in &mut data {
            *c = difference(c, 1);
        }
    }
    let allow = d + big_d < 2;
    let exact = n <= 150 && period <= 12;
    let pmax = if seasonal { 5.min(period - 1) } else { 5 }.min(probe.len() / 3);
    let smax = if seasonal {
        2.min(probe.len() / period / 3)
    } else {
        0
    };
    let caps = [pmax, pmax, smax, smax];
    let mut best: Option<Fit> = None;
    let mut seen = HashSet::new();
    let mut candidates = vec![
        ([0; 4], allow),
        ([0; 4], false),
        ([2, 2, 1, 1], allow),
        ([1, 0, 1, 0], allow),
        ([0, 1, 0, 1], allow),
    ];
    loop {
        let mut improved = false;
        for (mut order, constant) in candidates.drain(..) {
            for j in 0..4 {
                order[j] = order[j].min(caps[j]);
            }
            if !seen.insert((order, constant)) {
                continue;
            }
            if let Some(model) = fit(&data, period, order, constant, exact)
                && best.as_ref().is_none_or(|b| model.aicc < b.aicc)
            {
                best = Some(model);
                improved = true;
            }
        }
        if !improved {
            break;
        }
        let model = best.as_ref().unwrap();
        if allow {
            candidates.push((model.order, !model.constant));
        }
        for pair in [0, 2] {
            for i in -1..=1 {
                for j in -1..=1 {
                    let mut order = model.order;
                    order[pair] = order[pair].saturating_add_signed(i);
                    order[pair + 1] = order[pair + 1].saturating_add_signed(j);
                    candidates.push((order, model.constant));
                }
            }
        }
    }
    let mut model = best.ok_or("no identifiable ARIMA candidate")?;
    let [p, q, sp, sq] = model.order;
    let mean = if model.constant {
        model.beta.pop().unwrap()
    } else {
        0.
    };
    let history: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, v)| v - x.get(i).map_or(0., |r| dot(r, &model.beta)))
        .collect();
    let errors: Vec<_> = history
        .windows(delta.len())
        .map(|w| w[w.len() - 1] + lag(&delta, &w[..w.len() - 1]) - mean)
        .collect();
    let mut initial = vec![];
    if exact {
        initial.resize(model.ma.len().max(model.ar.len()) - 1, 0.);
        let mut tmp = vec![vec![0.; errors.len()]];
        whiten(
            std::slice::from_ref(&errors),
            &mut tmp,
            &model.ar,
            &model.ma,
            &mut initial,
            &mut Workspace::new(
                model.ar.len(),
                model.ma.len(),
                errors.len() + model.ma.len().max(model.ar.len()),
            ),
        )
        .ok_or("singular innovation covariance")?;
    }
    Ok(Arima {
        order: [p, d, q],
        seasonal: [sp, big_d, sq, period],
        aicc: model.aicc,
        sigma2: model.sigma2,
        residuals: model.residuals,
        coefficients: model.beta,
        mean,
        ar: model.ar,
        ma: model.ma,
        exact,
        history,
        delta,
        errors,
        initial,
    })
}
