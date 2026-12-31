use crate::Result;
pub struct Decomposition {
    pub trend: Vec<f64>,
    /// One component per input period, in input order.
    pub seasonal: Vec<Vec<f64>>,
    pub remainder: Vec<f64>,
}
fn local(y: &[f64], weights: &[f64], at: isize, width: usize) -> f64 {
    let k = width.min(y.len());
    let start = (at - k as isize / 2).max(0) as usize;
    let start = start.min(y.len() - k);
    let radius = (at
        .abs_diff(start as isize)
        .max(at.abs_diff((start + k - 1) as isize)) as f64
        + ((width - k) / 2) as f64)
        .max(1.);
    let mut a = 0.;
    let mut b = 0.;
    let mut c = 0.;
    let mut d = 0.;
    let mut e = 0.;
    for (j, &value) in y.iter().enumerate().skip(start).take(k) {
        let x = (j as isize - at) as f64 / radius;
        let w = if x.abs() > 0.999 {
            0.
        } else if x.abs() <= 0.001 {
            1.
        } else {
            (1. - x.abs().powi(3)).powi(3)
        } * weights.get(j).copied().unwrap_or(1.);
        a += w;
        b += w * x;
        c += w * x * x;
        d += w * value;
        e += w * x * value;
    }
    if a == 0. {
        return if weights.is_empty() {
            y[at.clamp(0, y.len() as isize - 1) as usize]
        } else {
            local(y, &[], at, width)
        };
    }
    let det = a * c - b * b;
    if det > (0.001 * (y.len() - 1) as f64 * a / radius).powi(2) {
        (c * d - b * e) / det
    } else {
        d / a
    }
}
fn moving(y: &[f64], k: usize, out: &mut [f64]) {
    let mut s = y[..k - 1].iter().sum::<f64>();
    for (j, v) in out.iter_mut().enumerate() {
        s += y[j + k - 1];
        *v = s / k as f64;
        s -= y[j];
    }
}
fn split(y: &[f64], m: usize, width: usize, robust: bool) -> (Vec<f64>, Vec<f64>) {
    let n = y.len();
    let tw = ((1.5 * m as f64 / (1. - 1.5 / width as f64)).ceil() as usize) | 1;
    let mut trend = vec![0.; n];
    let mut season = trend.clone();
    let mut weights = vec![1.; n];
    let mut ext = vec![0.; n + 2 * m];
    let mut phase = Vec::with_capacity(n / m + 1);
    let mut w = Vec::with_capacity(phase.capacity());
    let mut first = vec![0.; n + m + 1];
    let mut second = vec![0.; n + 2];
    let mut low = vec![0.; n];
    let mut adjusted = trend.clone();
    let rounds = if robust { 15 } else { 0 };
    for outer in 0..=rounds {
        for _ in 0..if robust { 2 } else { 5 } {
            for i in 0..m {
                phase.clear();
                w.clear();
                for j in (i..n).step_by(m) {
                    phase.push(y[j] - trend[j]);
                    w.push(weights[j]);
                }
                for j in 0..phase.len() + 2 {
                    ext[i + j * m] = local(&phase, &w, j as isize - 1, width);
                }
            }
            moving(&ext, m, &mut first);
            moving(&first, m, &mut second);
            moving(&second, 3, &mut low);
            for i in 0..n {
                season[i] = ext[m + i] - local(&low, &[], i as isize, (m + 1) | 1);
                adjusted[i] = y[i] - season[i];
            }
            for (i, v) in trend.iter_mut().enumerate() {
                *v = local(&adjusted, &weights, i as isize, tw);
            }
        }
        if outer == rounds {
            break;
        }
        for i in 0..n {
            weights[i] = (adjusted[i] - trend[i]).abs();
        }
        low.copy_from_slice(&weights);
        let (left, mid, _) = low.select_nth_unstable_by(n / 2, f64::total_cmp);
        let scale = 3.
            * (*mid
                + if n.is_multiple_of(2) {
                    left.iter().copied().fold(0., f64::max)
                } else {
                    *mid
                });
        for v in &mut weights {
            *v = if *v <= 0.001 * scale || scale == 0. {
                1.
            } else if *v > 0.999 * scale {
                0.
            } else {
                (1. - (*v / scale).powi(2)).powi(2)
            };
        }
    }
    (season, trend)
}
pub fn stl(y: &[f64], period: usize, robust: bool) -> Result<Decomposition> {
    mstl(y, &[period], 1, robust)
}
pub fn mstl(
    y: &[f64],
    periods: &[usize],
    iterations: usize,
    robust: bool,
) -> Result<Decomposition> {
    let mut order: Vec<_> = (0..periods.len()).collect();
    order.sort_by_key(|&i| periods[i]);
    if iterations == 0
        || order.is_empty()
        || periods.iter().any(|&p| p < 2 || p > y.len() / 2)
        || order.windows(2).any(|w| periods[w[0]] == periods[w[1]])
        || y.iter().any(|x| !x.is_finite())
    {
        return Err("need distinct periods, two complete cycles and finite data");
    }
    let mut seasonal = vec![vec![0.; y.len()]; periods.len()];
    let mut remainder = y.to_vec();
    let mut trend = Vec::new();
    for _ in 0..iterations {
        for (j, &i) in order.iter().enumerate() {
            for (v, s) in remainder.iter_mut().zip(&seasonal[i]) {
                *v += s;
            }
            (seasonal[i], trend) = split(&remainder, periods[i], 11 + 4 * j, robust);
            for (v, s) in remainder.iter_mut().zip(&seasonal[i]) {
                *v -= s;
            }
        }
    }
    for (v, t) in remainder.iter_mut().zip(&trend) {
        *v -= t;
    }
    Ok(Decomposition {
        trend,
        seasonal,
        remainder,
    })
}
