use forecast_core::input::{Missing, csv_column, json_column};
use forecast_core::{arima, ets, prophet::Prophet, stl, tbats};
use std::{fs::File, io::Read};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.len(), 3 | 5 | 6) {
        return Err("usage: forecast-cli arima|ets|tbats|prophet|stl|mstl PERIOD[,PERIOD...] HORIZON [FILE.csv|FILE.json COLUMN [--linear]]".into());
    }
    let p: Vec<usize> = args[1]
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let h: usize = args[2].parse()?;
    if h == 0 || p.contains(&0) {
        return Err("positive periods and horizon required".into());
    }
    let y = if args.len() >= 5 {
        let missing = match args.get(5).map(String::as_str) {
            None => Missing::Reject,
            Some("--linear") => Missing::Linear,
            _ => return Err("expected --linear".into()),
        };
        let f = File::open(&args[3])?;
        if args[3].ends_with(".json") {
            json_column(f, &args[4], missing)?
        } else {
            csv_column(f, &args[4], missing)?
        }
    } else {
        let mut input = String::new();
        std::io::stdin().read_to_string(&mut input)?;
        input
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?
    };
    let m = p[0];
    if p.len() > 1 && matches!(args[0].as_str(), "arima" | "ets" | "stl") {
        return Err("expected one period".into());
    }
    let forecast = match args[0].as_str() {
        "arima" => arima::auto_arima(&y, m, &[])?.forecast(h, &[])?,
        "ets" => ets::auto_ets(&y, m)?.forecast(h)?,
        "tbats" => tbats::tbats(
            &y,
            &p.iter()
                .filter(|&&v| v > 1)
                .map(|&v| v as f64)
                .collect::<Vec<_>>(),
        )?
        .forecast(h)?,
        "prophet" => {
            let mut model = Prophet::automatic(y.len());
            model.seasons = p
                .iter()
                .filter(|&&v| v > 1)
                .map(|&v| (v as f64, (v / 2).min(10)))
                .collect();
            let fit = model.fit(&y, &[])?;
            if !fit.converged {
                eprintln!("warning: Prophet reached its iteration limit");
            }
            fit.forecast(h, &[])?
        }
        "stl" | "mstl" => {
            let d = stl::mstl(&y, &p, if p.len() > 1 { 2 } else { 1 }, true)?;
            for i in 0..y.len() {
                print!("{}", d.trend[i]);
                for s in &d.seasonal {
                    print!(",{}", s[i]);
                }
                println!(",{}", d.remainder[i]);
            }
            return Ok(());
        }
        _ => return Err("unknown method".into()),
    };
    for v in forecast {
        println!("{v}");
    }
    Ok(())
}
