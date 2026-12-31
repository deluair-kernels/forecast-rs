use forecast_core::{
    arima::auto_arima,
    ets::{holt_grid, holt_rolling},
    inference::{Method::*, ljung_box},
    mint::Mint,
    stl,
};
use std::{hint::black_box, io::Read, time::Instant};

fn validation() {
    let y: Vec<f64> = include_str!("../../../../benchmarks/air.csv")
        .lines()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut returns = forecast_core::input::csv_column(
        std::fs::File::open("data/ff49.csv").unwrap(),
        "Agric",
        forecast_core::input::Missing::Reject,
    )
    .unwrap();
    returns.truncate(512);
    for v in &mut returns {
        *v = v.abs();
    }
    for (series, period) in [(&y, 12), (&returns, 5)] {
        let model = auto_arima(series, period, &[]).unwrap();
        assert!(model.exact);
        println!("{:?}", model.order);
        println!("{:?}", model.seasonal);
        println!("{:?}", model.ar);
        println!("{:?}", model.ma);
        println!("{}", model.mean);
        println!("{:?}", model.forecast(12, &[]).unwrap());
        println!("{:?}", model.residuals);
    }
    for p in [3, 12] {
        let parts = stl::stl(&y, p, false).unwrap();
        println!("{:?}", [&parts.trend, &parts.seasonal[0], &parts.remainder]);
    }
    let s = vec![
        vec![1., 1., 1., 1.],
        vec![1., 0., 0., 1.],
        vec![0., 1., 0., 0.],
        vec![0., 0., 1., 0.],
    ];
    let mut w = vec![vec![0.; 4]; 4];
    for (j, row) in w.iter_mut().enumerate() {
        row[j] = 1.;
    }
    let mint = Mint::new(&s, &w).unwrap();
    let mut base: Vec<_> = (12..=y.len() - 3)
        .map(|t| y[t - 3..t].iter().sum::<f64>())
        .collect();
    let h = base.len();
    for j in 0..3 {
        base.extend_from_slice(&y[j..j + h]);
    }
    let mut out = vec![0.; base.len()];
    mint.reconcile(&base, &mut out).unwrap();
    println!("{out:?}");
    let x: Vec<_> = y[..132].iter().map(|&v| vec![v, 2. * v, 1.]).collect();
    let reg = auto_arima(&y[12..], 12, &x).unwrap();
    assert_eq!(reg.retained, [0]);
    println!("{:?}", reg.order);
    println!("{:?}", reg.seasonal);
    println!("{:?}", reg.ar);
    println!("{:?}", reg.ma);
    println!("{}", reg.has_constant);
    println!("{:?}", reg.coefficients);
    let n = reg.residuals.len();
    let groups: Vec<_> = (0..n).map(|t| t / 12).collect();
    for method in [
        Classical,
        HC0,
        HC1,
        HC2,
        HC3,
        HAC(4),
        CRV1(&groups),
        CRV2(&groups),
        CRV3(&groups),
        ResidualBootstrap {
            draws: 512,
            seed: 42,
        },
    ] {
        println!("{:?}", reg.coefficient_se(method).unwrap());
    }
    println!("{}", ljung_box(&reg.residuals, 12, 0).unwrap().0);
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--validate") {
        return validation();
    }
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let mut tokens = buf.split_whitespace();
    let [n, m, count, option]: [usize; 4] =
        std::array::from_fn(|_| tokens.next().unwrap().parse().unwrap());
    let mut values = tokens.map(|v| v.parse::<f64>().unwrap());
    let panel: Vec<_> = values.by_ref().take(n * m).collect();
    let grid: Vec<_> = (0..count)
        .map(|_| std::array::from_fn(|_| values.next().unwrap()))
        .collect();
    if std::env::args().nth(1).as_deref() == Some("--rolling") {
        for (y, &params) in panel.chunks_exact(n).zip(&grid) {
            println!("{:?}", &holt_rolling(y, params).unwrap()[option - 1..]);
        }
        return;
    }
    let workers = option;
    let mut scores = vec![0.; count * m];
    let mut runs = [0; 10];
    for run in &mut runs {
        let start = Instant::now();
        holt_grid(black_box(&panel), n, &grid, black_box(&mut scores), workers).unwrap();
        *run = start.elapsed().as_nanos();
    }
    for t in &runs[1..] {
        println!("{t}");
    }
    for v in scores {
        println!("{v}");
    }
}
