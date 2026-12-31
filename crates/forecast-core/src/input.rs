//! Named numeric columns in header CSV and arrays of JSON records.
use serde_json::Value;
use std::io::Read;

#[derive(Clone, Copy, PartialEq)]
pub enum Missing {
    Reject,
    Linear,
}

fn number(s: &str) -> Result<Option<f64>, String> {
    let s = s.trim();
    if ["", "na", "nan", "null", "n/a", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid finite number {s:?}"))
}

fn finish(values: Vec<Option<f64>>, policy: Missing) -> Result<Vec<f64>, String> {
    if values.is_empty() {
        return Err("empty series".into());
    }
    if values.last() == Some(&None) {
        return Err("trailing gap".into());
    }
    let mut y: Vec<f64> = Vec::with_capacity(values.len());
    for (i, value) in values.into_iter().enumerate() {
        if let Some(v) = value {
            if i > y.len() {
                let &prev = y.last().ok_or("leading gap")?;
                let steps = i + 1 - y.len();
                for j in 1..steps {
                    let w = j as f64 / steps as f64;
                    y.push((1. - w) * prev + w * v);
                }
            }
            y.push(v);
        } else if policy == Missing::Reject {
            return Err(format!("missing value at observation {}", i + 1));
        }
    }
    Ok(y)
}

pub fn csv_column(reader: impl Read, name: &str, policy: Missing) -> Result<Vec<f64>, String> {
    let mut csv = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(reader);
    let mut matches = csv
        .headers()
        .map_err(|e| e.to_string())?
        .iter()
        .enumerate()
        .filter(|(_, header)| *header == name);
    let (col, _) = matches.next().ok_or("unknown CSV column")?;
    if matches.next().is_some() {
        return Err("ambiguous CSV column".into());
    }
    let mut values = Vec::new();
    for record in csv.records() {
        let record = record.map_err(|e| e.to_string())?;
        values.push(number(&record[col])?);
    }
    finish(values, policy)
}

pub fn json_column(reader: impl Read, name: &str, policy: Missing) -> Result<Vec<f64>, String> {
    let rows: Vec<Value> = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        values.push(match row.get(name).ok_or("missing JSON key")? {
            Value::Null => None,
            Value::Number(n) => Some(n.as_f64().ok_or("invalid JSON number")?),
            Value::String(s) => number(s)?,
            _ => return Err("expected a numeric JSON field".into()),
        });
    }
    finish(values, policy)
}
