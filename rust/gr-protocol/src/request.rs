// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::codec::tokens;
use anyhow::{ensure, Result};
use rmpv::Value::{self, Array, Map, Nil};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Item {
    pub id: String,
    pub tokens: Vec<i64>,
    pub trie_id: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub items: Vec<Item>,
    pub client_index: u32,
    pub current_wave: u32,
    pub threshold: usize,
    pub beam_width: u32,
    pub max_tokens: u32,
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.items.is_empty() && self.beam_width > 0 && self.max_tokens > 0,
            "invalid batch dimensions"
        );
        let mut seen = HashSet::new();
        for item in &self.items {
            ensure!(
                !item.id.trim().is_empty() && seen.insert(&item.id),
                "missing or duplicate request id"
            );
            ensure!(
                item.trie_id >= 0 && !item.tokens.is_empty() && item.tokens.iter().all(|t| *t >= 0),
                "invalid trie or tokens for {}",
                item.id
            );
        }
        Ok(())
    }

    // EngineCoreRequest, pinned to the 23 positional fields of v0.34.0.
    fn core(&self, item: &Item, aux: &mut Vec<Vec<u8>>) -> Value {
        let id = Value::from(item.id.as_str());
        let sampling = Map(vec![
            ("temperature".into(), 0.0.into()),
            ("stop".into(), Array(vec![])),
            ("stop_token_ids".into(), Array(vec![])),
            ("ignore_eos".into(), true.into()),
            ("max_tokens".into(), self.max_tokens.into()),
            ("bad_words".into(), Array(vec![])),
            ("skip_reading_prefix_cache".into(), false.into()),
        ]);
        Array(vec![
            id.clone(),
            tokens(&item.tokens, self.threshold, aux),
            Nil,
            sampling,
            Nil,
            1.0.into(),
            Nil,
            Nil,
            Nil,
            Nil,
            Nil,
            self.client_index.into(),
            self.current_wave.into(),
            0.into(),
            Nil,
            false.into(),
            id,
            Nil,
            Nil,
            false.into(),
            Nil,
            Nil,
            Nil,
        ])
    }

    /// Fixed-width, greedy, ignore-EOS profile used by the Python reference builders.
    pub fn encode(&self) -> Result<Vec<Vec<u8>>> {
        self.validate()?;
        let mut aux = vec![];
        let items = self
            .items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                Array(vec![
                    (i as u64).into(),
                    self.core(item, &mut aux),
                    item.trie_id.into(),
                ])
            })
            .collect();
        let params = Array(vec![
            self.beam_width.into(),
            self.max_tokens.into(),
            0.0.into(),
            Array(vec![2.into()]),
            true.into(),
            "default".into(),
            1.0.into(),
            Nil,
            Nil,
            Nil,
            Nil,
        ]);
        let options = Array(vec![
            self.beam_width.into(),
            true.into(),
            true.into(),
            true.into(),
        ]);
        let batch = Array(vec![
            2.into(),
            self.items[0].id.as_str().into(),
            Array(items),
            params,
            options,
        ]);
        let mut payload = vec![];
        rmpv::encode::write_value(&mut payload, &batch)?;
        let mut frames = vec![vec![0x0a], payload];
        frames.extend(aux);
        Ok(frames)
    }
}
