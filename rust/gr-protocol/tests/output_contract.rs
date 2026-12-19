// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

mod common;
use common::*;
use gr_protocol::{codec::unpack, output::decode};
use rmpv::Value;

#[test]
fn complete_envelopes_match_python_materialization() {
    for case in CASES {
        let data = frames(case, "response.frames.json");
        assert_eq!(data.len(), 1);
        let terminal = decode(&data[0], &input(case)).unwrap();
        assert_eq!(
            serde_json::to_value(terminal).unwrap(),
            read::<serde_json::Value>(case, "expected.json"),
            "{case}"
        );
    }
}

fn malformed(case: &str, change: impl FnOnce(&mut Value)) {
    let mut msg = unpack(&frames(case, "response.frames.json")[0]).unwrap();
    let Value::Array(fields) = &mut msg else {
        panic!()
    };
    let Value::Array(outputs) = &mut fields[1] else {
        panic!()
    };
    let Value::Array(output) = &mut outputs[0] else {
        panic!()
    };
    let Value::Map(kv) = &mut output[8] else {
        panic!()
    };
    change(&mut kv[0].1);
    let mut data = vec![];
    rmpv::encode::write_value(&mut data, &msg).unwrap();
    assert!(decode(&data, &input(case)).is_err());
}

#[test]
fn rejects_missing_wrong_or_reordered_result() {
    malformed("01-single", |v| *v = Value::Nil);
    malformed("02-batch", |v| {
        let Value::Array(batch) = v else { panic!() };
        batch[1] = "other".into();
    });
    malformed("02-batch", |v| {
        let Value::Array(batch) = v else { panic!() };
        let Value::Array(output) = &mut batch[2] else {
            panic!()
        };
        let Value::Array(items) = &mut output[0] else {
            panic!()
        };
        items.swap(0, 1);
    });
}

#[test]
fn rejects_truncated_columns() {
    let mut data = frames("06-columns", "response.frames.json").remove(0);
    // bin8, 48 bytes: change the length and remove one byte, keeping MessagePack valid.
    let pos = data.windows(2).position(|w| w == [0xc4, 48]).unwrap();
    data[pos + 1] = 47;
    data.remove(pos + 2);
    assert!(unpack(&data).is_ok());
    assert!(decode(&data, &input("06-columns"))
        .unwrap_err()
        .chain()
        .any(|e| e.to_string().contains("token_ids length")));
}
