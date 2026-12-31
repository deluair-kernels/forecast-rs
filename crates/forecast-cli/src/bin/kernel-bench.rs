use forecast_core::mint::Mint;
use std::{hint::black_box, time::Instant};
fn main() {
    let y: Vec<f64> = include_str!("../../../../benchmarks/air.csv")
        .lines()
        .map(|s| s.parse().unwrap())
        .collect();
    if std::env::args().nth(1).as_deref() == Some("--arima") {
        let model = forecast_core::arima::auto_arima(&y, 12, &[]).unwrap();
        assert!(model.exact);
        println!("{:?}", model.order);
        println!("{:?}", model.seasonal);
        println!("{:?}", model.ar);
        println!("{:?}", model.ma);
        println!("{}", model.mean);
        println!("{:?}", model.forecast(12, &[]).unwrap());
        return;
    }
    let s = vec![
        vec![1., 1., 1.],
        vec![1., 0., 0.],
        vec![0., 1., 0.],
        vec![0., 0., 1.],
    ];
    let mut w = vec![vec![0.; 4]; 4];
    for (i, r) in w.iter_mut().enumerate() {
        r[i] = 1.;
    }
    let op = Mint::new(&s, &w).unwrap();
    let mut base: Vec<_> = (12..=y.len() - 3)
        .map(|t| y[t - 3..t].iter().sum::<f64>())
        .collect();
    let h = base.len();
    for j in 0..3 {
        base.extend_from_slice(&y[j..j + h]);
    }
    let mut out = vec![0.; base.len()];
    for run in 0..10 {
        let start = Instant::now();
        for _ in 0..20000 {
            black_box(&op)
                .reconcile(black_box(&base), black_box(&mut out))
                .unwrap();
        }
        if run > 0 {
            println!("{}", start.elapsed().as_nanos());
        }
    }
    for v in out {
        println!("{v}");
    }
}
