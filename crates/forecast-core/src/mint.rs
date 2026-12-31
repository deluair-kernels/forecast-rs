use crate::Result;
use nalgebra::DMatrix;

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
        // Whiten once, then project in a thin orthonormal basis. This
        // avoids squaring the condition number and handles aliased columns.
        let w = DMatrix::from_fn(m, m, |i, j| w[i][j]);
        let l = w.cholesky().ok_or("W must be positive definite")?.l();
        let mut a = l
            .solve_lower_triangular(&DMatrix::from_fn(m, k, |i, j| s[i][j]))
            .ok_or("singular whitening transform")?;
        for mut col in a.column_iter_mut() {
            let scale = col.amax();
            if !scale.is_finite() {
                return Err("whitening overflow");
            }
            if scale > 0. {
                col /= scale;
            }
        }
        let svd = a.svd(true, false);
        let rank = svd.rank(f64::EPSILON * m as f64 * svd.singular_values.max());
        if rank == 0 {
            return Err("zero rank summing matrix");
        }
        let u = svd.u.unwrap();
        let q = u.columns(0, rank);
        let dual = l
            .transpose()
            .solve_upper_triangular(&q)
            .ok_or("singular whitening transform")?;
        let projection = (&l * q) * dual.transpose();
        if !projection.iter().all(|v| v.is_finite()) {
            return Err("projection overflow");
        }
        let matrix = projection
            .row_iter()
            .map(|row| row.iter().copied().collect())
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
            for (block, tile) in dst.chunks_mut(1024).enumerate() {
                let start = block * 1024;
                tile.fill(0.);
                for (&a, src) in row.iter().zip(base.chunks_exact(h)) {
                    for (y, x) in tile.iter_mut().zip(&src[start..]) {
                        *y += a * x;
                    }
                }
            }
        }
        Ok(())
    }
}
