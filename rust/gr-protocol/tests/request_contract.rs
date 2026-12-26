// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

mod common;
use common::*;
use gr_protocol::codec::unpack;

#[test]
fn matches_python_message_types_ndarrays_and_auxiliary_buffers() {
    for case in CASES {
        let got = input(case).encode().unwrap();
        let expected = frames(case, "request.frames.json");
        assert_eq!(got[0], [0x0a]);
        assert_eq!(got[0], expected[0]);
        // Msgspec may use map16 where rmpv uses fixmap.
        assert_eq!(
            unpack(&got[1]).unwrap(),
            unpack(&expected[1]).unwrap(),
            "{case}"
        );
        assert_eq!(got[2..], expected[2..], "{case}");
    }
}

#[test]
fn exact_threshold_is_out_of_line() {
    let mut req = input("02-batch");
    for (threshold, extra) in [(25, 0), (24, 1), (23, 1), (16, 2)] {
        req.threshold = threshold;
        assert_eq!(req.encode().unwrap().len(), 2 + extra);
    }
}

#[test]
fn invalid_items_fail_before_encoding() {
    let mut req = input("02-batch");
    req.items[1].id = req.items[0].id.clone();
    assert!(req.encode().is_err());
    let mut req = input("01-single");
    req.items[0].trie_id = -1;
    assert!(req.encode().is_err());
    req.items[0].trie_id = 0;
    req.items[0].tokens[0] = -1;
    assert!(req.encode().is_err());
    req.items.clear();
    assert!(req.encode().is_err());
}
