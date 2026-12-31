//! Forecasting kernels for regularly sampled, finite observations.
pub type Result<T> = std::result::Result<T, &'static str>;

fn minimize(
    start: &[f64],
    steps: &[f64],
    iterations: usize,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Vec<f64> {
    let n = start.len();
    let mut score = |x: &[f64]| {
        let v = f(x);
        if v.is_finite() { v } else { f64::INFINITY }
    };
    let mut simplex = vec![(score(start), start.to_vec()); n + 1];
    for (j, p) in simplex.iter_mut().take(n).enumerate() {
        p.1[j] += steps[j];
        p.0 = score(&p.1);
    }
    let mut center = vec![0.; n];
    let mut trial = center.clone();
    let mut alt = center.clone();
    for _ in 0..iterations {
        simplex.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if n == 0
            || (simplex[n].0 - simplex[0].0 < 1e-10 * (1. + simplex[0].0.abs())
                && simplex[1..].iter().all(|p| {
                    p.1.iter()
                        .zip(&simplex[0].1)
                        .all(|(x, y)| (x - y).abs() < 1e-6)
                }))
        {
            break;
        }
        center.fill(0.);
        for (_, x) in &simplex[..n] {
            for (c, v) in center.iter_mut().zip(x) {
                *c += v / n as f64;
            }
        }
        for i in 0..n {
            trial[i] = 2. * center[i] - simplex[n].1[i];
        }
        let mut value = score(&trial);
        if value < simplex[0].0 {
            for i in 0..n {
                alt[i] = 2. * trial[i] - center[i];
            }
            let expanded = score(&alt);
            if expanded < value {
                value = expanded;
                std::mem::swap(&mut trial, &mut alt);
            }
        } else if value >= simplex[n - 1].0 {
            let target = if value < simplex[n].0 {
                &trial
            } else {
                &simplex[n].1
            };
            for i in 0..n {
                alt[i] = (center[i] + target[i]) * 0.5;
            }
            let contracted = score(&alt);
            if contracted >= value.min(simplex[n].0) {
                let (best, others) = simplex.split_first_mut().unwrap();
                for (v, x) in others {
                    for (a, b) in x.iter_mut().zip(&best.1) {
                        *a = (*a + b) * 0.5;
                    }
                    *v = score(x);
                }
                continue;
            }
            value = contracted;
            std::mem::swap(&mut trial, &mut alt);
        }
        simplex[n].0 = value;
        std::mem::swap(&mut simplex[n].1, &mut trial);
    }
    simplex
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
        .1
}

/// Equal-tail residual bootstrap for a linear innovations model.
pub fn bootstrap(
    point: &[f64],
    impulse: &[f64],
    residuals: &[f64],
    level: f64,
    draws: usize,
    mut seed: u64,
) -> Result<Vec<(f64, f64)>> {
    let h = point.len();
    if h == 0
        || impulse.len() < h
        || residuals.is_empty()
        || draws < 2
        || !(level > 0. && level < 1.)
        || point
            .iter()
            .chain(impulse)
            .chain(residuals)
            .any(|x| !x.is_finite())
    {
        return Err("invalid bootstrap inputs");
    }
    h.checked_mul(draws)
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or("bootstrap size overflow")?;
    let end = impulse[..h]
        .iter()
        .rposition(|&v| v != 0.)
        .map_or(0, |i| i + 1);
    let impulse = &impulse[..end];
    let mean = residuals.iter().sum::<f64>() / residuals.len() as f64;
    let mut e = vec![0.; h];
    let mut samples = vec![vec![0.; draws]; h];
    for d in (0..draws).rev() {
        for t in 0..h {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            e[t] = residuals[((seed as u128 * residuals.len() as u128) >> 64) as usize] - mean;
            samples[t][d] = point[t]
                + e[..=t]
                    .iter()
                    .rev()
                    .zip(impulse)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
        }
    }
    if samples.iter().flatten().any(|v| !v.is_finite()) {
        return Err("bootstrap overflow");
    }
    let k = (((1. - level) * 0.5 * draws as f64) as usize).min((draws - 1) / 2);
    Ok(samples
        .iter_mut()
        .map(|s| {
            let (_, &mut lo, right) = s.select_nth_unstable_by(k, f64::total_cmp);
            let hi = if 2 * k + 1 == draws {
                lo
            } else {
                *right
                    .select_nth_unstable_by(draws - 2 * k - 2, f64::total_cmp)
                    .1
            };
            (lo, hi)
        })
        .collect())
}
pub mod arima;
pub mod ets;
pub mod inference;
pub mod input;
pub mod mint;
pub mod prophet;
pub mod stl;
pub mod tbats;
