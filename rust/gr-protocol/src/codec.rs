// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use anyhow::{ensure, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use rmpv::Value;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
pub struct Frame {
    length: usize,
    base64: String,
}

impl Frame {
    pub fn new(bytes: &[u8]) -> Self {
        Self {
            length: bytes.len(),
            base64: STANDARD.encode(bytes),
        }
    }
    pub fn bytes(&self) -> Result<Vec<u8>> {
        let bytes = STANDARD.decode(&self.base64)?;
        ensure!(bytes.len() == self.length, "invalid frame length");
        Ok(bytes)
    }
}

pub fn unpack(mut data: &[u8]) -> Result<Value> {
    let value = rmpv::decode::read_value(&mut data)?;
    ensure!(data.is_empty(), "trailing MessagePack bytes");
    Ok(value)
}

pub(crate) fn tokens(ids: &[i64], threshold: usize, aux: &mut Vec<Vec<u8>>) -> Value {
    let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    let data = if bytes.len() < threshold {
        Value::Ext(3, bytes)
    } else {
        // vLLM numbers buffers from the payload, excluding the request type.
        aux.push(bytes);
        Value::from(aux.len() as u64)
    };
    Value::Array(vec![
        "<i8".into(),
        Value::Array(vec![(ids.len() as u64).into()]),
        data,
    ])
}
