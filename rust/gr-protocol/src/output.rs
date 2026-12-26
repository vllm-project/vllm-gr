// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! A single session per EngineCoreOutputs. The v2 result is nested inside
//! EngineCoreOutput.kv_transfer_params, including for admission failures.
use crate::{codec::unpack, request::Request};
use anyhow::{bail, ensure, Context, Result};
use rmpv::Value;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Sequence(
    pub Vec<i64>,
    pub f64,
    pub Vec<i64>,
    pub String,
    pub Option<i64>,
);
#[derive(Debug, Serialize)]
pub struct Member(pub usize, pub String, pub Vec<Sequence>);
#[derive(Debug, Serialize)]
pub struct Failure(pub String, pub String, pub Option<usize>);
#[derive(Debug, Serialize)]
pub struct Terminal(
    pub u8,
    pub String,
    pub Option<(Vec<Member>,)>,
    pub Option<Failure>,
);

fn array(value: &Value, n: usize) -> Result<&[Value]> {
    let a = value.as_array().context("expected array")?;
    ensure!(a.len() == n, "expected {n} fields, got {}", a.len());
    Ok(a)
}
fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    let mut matched = value
        .as_map()
        .context("expected map")?
        .iter()
        .filter(|(k, _)| k.as_str() == Some(key));
    let (_, v) = matched.next().with_context(|| format!("missing {key}"))?;
    ensure!(matched.next().is_none(), "duplicate {key}");
    Ok(v)
}
fn numbers(value: &Value, n: usize) -> Result<Vec<i64>> {
    array(value, n)?
        .iter()
        .map(|x| x.as_i64().context("expected integer"))
        .collect()
}
fn column<'a>(map: &'a Value, key: &str, n: usize) -> Result<&'a [u8]> {
    let Value::Binary(data) = field(map, key)? else {
        bail!("expected binary {key}")
    };
    ensure!(n.checked_mul(4) == Some(data.len()), "invalid {key} length");
    Ok(data)
}
fn ints(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()) as i64)
        .collect()
}

fn sequences(value: &Value, request: &Request) -> Result<Vec<Sequence>> {
    let steps = request.max_tokens as usize;
    let width = request.beam_width as usize;
    let mut rows = Vec::new();
    if let Some(items) = value.as_array() {
        ensure!(
            !items.is_empty() && items.len() <= width,
            "invalid sequence count"
        );
        for item in items {
            let row = array(item, 5)?;
            ensure!(
                row[3].as_str() == Some("length") && row[4].is_nil(),
                "unexpected stop"
            );
            rows.push(Sequence(
                numbers(&row[0], steps)?,
                row[1].as_f64().context("missing score")?,
                numbers(&row[2], steps)?,
                "length".into(),
                None,
            ));
        }
    } else {
        ensure!(
            field(value, "type")?.as_str() == Some("complete_beams_v1"),
            "unknown column type"
        );
        let count = usize::try_from(field(value, "count")?.as_u64().context("missing count")?)?;
        ensure!(
            count > 0 && count <= width && field(value, "steps")?.as_u64() == Some(steps as u64),
            "invalid column shape"
        );
        let size = count.checked_mul(steps).context("shape overflow")?;
        let tokens = column(value, "token_ids", size)?;
        let parents = column(value, "parent_beam_indices", size)?;
        let scores = column(value, "cumulative_logprobs", count)?;
        for ((t, p), s) in tokens
            .chunks_exact(steps * 4)
            .zip(parents.chunks_exact(steps * 4))
            .zip(scores.chunks_exact(4))
        {
            rows.push(Sequence(
                ints(t),
                f32::from_le_bytes(s.try_into()?) as f64,
                ints(p),
                "length".into(),
                None,
            ));
        }
    }
    for row in &rows {
        ensure!(
            row.0.iter().all(|t| *t >= 0)
                && row.1.is_finite()
                && row.2.iter().all(|p| (0..width as i64).contains(p)),
            "invalid token, score or parent"
        );
    }
    Ok(rows)
}

pub fn decode(data: &[u8], request: &Request) -> Result<Terminal> {
    request.validate()?;
    let id = request.items[0].id.as_str();
    let envelope = unpack(data)?;
    let outputs = array(&envelope, 9).context("EngineCoreOutputs")?;
    let output = array(&array(&outputs[1], 1)?[0], 20).context("EngineCoreOutput")?;
    ensure!(
        output[0].as_str() == Some(id) && array(&outputs[5], 1)?[0].as_str() == Some(id),
        "wrong terminal request"
    );
    let result = array(field(&output[8], "gr_batch_result")?, 4)?;
    ensure!(
        result[0].as_u64() == Some(2) && result[1].as_str() == Some(id),
        "wrong version or batch"
    );
    if result[2].is_nil() {
        ensure!(output[5].as_u64() == Some(3), "expected ERROR");
        let failure = array(&result[3], 3)?;
        let code = failure[0].as_str().context("missing failure code")?;
        let message = failure[1].as_str().context("missing failure message")?;
        ensure!(
            !code.trim().is_empty() && !message.trim().is_empty(),
            "empty failure"
        );
        let index = if failure[2].is_nil() {
            None
        } else {
            let i = usize::try_from(failure[2].as_u64().context("invalid index")?)?;
            ensure!(i < request.items.len(), "unknown failed member");
            Some(i)
        };
        return Ok(Terminal(
            2,
            id.into(),
            None,
            Some(Failure(code.into(), message.into(), index)),
        ));
    }
    ensure!(
        result[3].is_nil() && output[5].as_u64() == Some(1),
        "expected LENGTH without failure"
    );
    let items = array(&array(&result[2], 1)?[0], request.items.len())?;
    let mut members = Vec::new();
    for (i, (item, source)) in items.iter().zip(&request.items).enumerate() {
        let fields = array(item, 3)?;
        ensure!(
            fields[0].as_u64() == Some(i as u64) && fields[1].as_str() == Some(source.id.as_str()),
            "wrong member at {i}"
        );
        members.push(Member(
            i,
            source.id.clone(),
            sequences(&fields[2], request).with_context(|| format!("member {i}"))?,
        ));
    }
    Ok(Terminal(2, id.into(), Some((members,)), None))
}
