// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use gr_protocol::{codec::Frame, request::Request};
use std::{fs, path::Path};

pub const CASES: [&str; 5] = [
    "01-single",
    "02-batch",
    "03-aux",
    "06-columns",
    "07-rejected",
];

pub fn read<T: serde::de::DeserializeOwned>(case: &str, file: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gr_wire/v0.34.0/v2")
        .join(case)
        .join(file);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
pub fn input(case: &str) -> Request {
    read(case, "input.json")
}
pub fn frames(case: &str, file: &str) -> Vec<Vec<u8>> {
    read::<Vec<Frame>>(case, file)
        .iter()
        .map(|f| f.bytes().unwrap())
        .collect()
}
