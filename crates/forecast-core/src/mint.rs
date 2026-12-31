use crate::Result;

#[derive(Clone, Copy)]
pub enum Covariance {
    Sample,
    Diagonal,
    Shrink,
}

fn rectangular(rows: &[Vec<f64>], n: usize) -> bool {
    n > 0
        && !rows.is_empty()
        && rows
            .iter()
            .all(|r| r.len() == n && r.iter().all(|x| x.is_finite()))
}
/// Estimate W from one-step errors, one row per observation.
pub fn covariance(errors: &[Vec<f64>], method: Covariance) -> Result<Vec<Vec<f64>>> {
    let n = errors.len();
    let m = errors.first().map_or(0, Vec::len);
    if n < 2 || !rectangular(errors, m) {
        return Err("invalid residual matrix");
    }
    let mut means = vec![0.; m];
    for r in errors {
        for (v, x) in means.iter_mut().zip(r) {
            *v += x / n as f64;
        }
    }
    let mut w = vec![vec![0.; m]; m];
    let mut variance = 0.;
    let mut norm = 0.;
    for i in 0..m {
        for j in 0..=i {
            if i != j && matches!(method, Covariance::Diagonal) {
                continue;
            }
            let mut sum = 0.;
            for r in errors {
                let z = (r[i] - means[i]) * (r[j] - means[j]);
                sum += z;
            }
            w[i][j] = sum / (n - 1) as f64;
            w[j][i] = w[i][j];
            if i == j && sum <= 0. {
                return Err("zero residual variance");
            }
        }
    }
    if matches!(method, Covariance::Shrink) {
        for i in 0..m {
            for j in 0..i {
                let mean = w[i][j] * (n - 1) as f64 / n as f64;
                let ss = errors
                    .iter()
                    .map(|r| ((r[i] - means[i]) * (r[j] - means[j]) - mean).powi(2))
                    .sum::<f64>();
                let scale = w[i][i] * w[j][j];
                variance += ss * n as f64 / ((n - 1) as f64).powi(3) / scale;
                norm += w[i][j].powi(2) / scale;
            }
        }
        let keep = if norm > 0. {
            1. - (variance / norm).clamp(0., 1.)
        } else {
            0.
        };
        for (i, row) in w.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                if i != j {
                    *x *= keep;
                }
            }
        }
    }
    Ok(w)
}
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    for i in 0..n {
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
            if i == j && (!s.is_finite() || s <= a[i][i].abs() * f64::EPSILON * n as f64) {
                return Err("singular or indefinite matrix");
            }
            a[i][j] = if i == j { s.sqrt() } else { s / a[j][j] };
        }
    }
    for col in 0..b[0].len() {
        for i in 0..n {
            b[i][col] = (b[i][col] - (0..i).map(|j| a[i][j] * b[j][col]).sum::<f64>()) / a[i][i];
        }
        for i in (0..n).rev() {
            b[i][col] =
                (b[i][col] - (i + 1..n).map(|j| a[j][i] * b[j][col]).sum::<f64>()) / a[i][i];
        }
    }
    Ok(b)
}
pub struct Mint {
    matrix: Vec<Vec<f64>>,
}
impl Mint {
    /// S has one row per node and one column per bottom series.
    pub fn new(s: &[Vec<f64>], w: &[Vec<f64>]) -> Result<Self> {
        let m = s.len();
        let k = s.first().map_or(0, Vec::len);
        if k > m || !rectangular(s, k) || w.len() != m || !rectangular(w, m) {
            return Err("invalid S or W");
        }
        for (i, row) in w.iter().enumerate() {
            for (j, other) in w[..i].iter().enumerate() {
                if (row[j] - other[i]).abs() > 1e-12 * row[j].abs().max(other[i].abs()) {
                    return Err("asymmetric W");
                }
            }
        }
        let ws = solve(w.to_vec(), s.to_vec())?;
        let rhs: Vec<Vec<_>> = (0..k).map(|i| ws.iter().map(|r| r[i]).collect()).collect();
        let normal = rhs
            .iter()
            .map(|r| {
                (0..k)
                    .map(|j| r.iter().zip(s).map(|(a, b)| a * b[j]).sum())
                    .collect()
            })
            .collect();
        let g = solve(normal, rhs)?;
        let matrix = s
            .iter()
            .map(|r| {
                (0..m)
                    .map(|j| r.iter().zip(&g).map(|(a, b)| a * b[j]).sum())
                    .collect()
            })
            .collect();
        Ok(Self { matrix })
    }
    pub fn matrix(&self) -> &[Vec<f64>] {
        &self.matrix
    }
    /// Node-major contiguous blocks, equal horizon per node.
    pub fn reconcile(&self, base: &[f64], out: &mut [f64]) -> Result<()> {
        let m = self.matrix.len();
        if base.is_empty()
            || base.len() != out.len()
            || !base.len().is_multiple_of(m)
            || !base.iter().fold(true, |ok, x| ok & x.is_finite())
        {
            return Err("invalid forecast batch");
        }
        let h = base.len() / m;
        for (row, dst) in self.matrix.iter().zip(out.chunks_exact_mut(h)) {
            dst.fill(0.);
            for (&a, src) in row.iter().zip(base.chunks_exact(h)) {
                for (y, x) in dst.iter_mut().zip(src) {
                    *y += a * x;
                }
            }
        }
        Ok(())
    }
}
