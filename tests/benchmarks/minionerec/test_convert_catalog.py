# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
from pathlib import Path

import pytest

from benchmarks.minionerec.convert_catalog import convert, main

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

INFO = "<a_2><b_1><c_1>\tThird\t12\n<a_1><b_1><c_1>\tFirst\t10\n<a_1><b_1><c_1>\tSecond\t11\n"
# Values checked by hand: one shared SID, lines out of order.
CATALOG = [["<a_1>", "<b_1>", "<c_1>"], ["<a_2>", "<b_1>", "<c_1>"]]
SIDE = {"<a_1><b_1><c_1>": ["10", "11"], "<a_2><b_1><c_1>": ["12"]}
TRIPLES = {
    "format_version": 1,
    "triples": [{"a": a, "b": "<b_1>", "c": "<c_1>"} for a in ("<a_1>", "<a_2>")],
    "sentinels": {"begin": None, "end": None},
    "relations": {
        "first": ["<a_1>", "<a_2>"],
        "a_to_b": {"<a_1>": ["<b_1>"], "<a_2>": ["<b_1>"]},
        "ab_to_c": {'["<a_1>", "<b_1>"]': ["<c_1>"], '["<a_2>", "<b_1>"]': ["<c_1>"]},
    },
}
REPORT = {
    "info_sha256": "23eee6151c49ee1830a6c70936b96c129ef5b89783a1637b9d5d66b492aec3cd",
    "items": 3,
    "unique_sids": 2,
    "shared_sids": 1,
    "items_on_shared_sids": 2,
    "distinct_a": 2,
    "distinct_b": 1,
    "distinct_c": 1,
    "triples_written": 2,
}


def test_outputs_equal_the_original_converter(tmp_path: Path) -> None:
    info = tmp_path / "info.txt"
    info.write_text(INFO, encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--info", str(info), "--output-dir", str(out)]) == 0
    assert (out / "catalog.json").read_text() == json.dumps(CATALOG, indent=2) + "\n"
    assert (out / "sid_to_items.json").read_text() == json.dumps(SIDE, indent=2) + "\n"
    assert json.loads((out / "constraint_triples.json").read_text()) == TRIPLES
    report = json.loads((out / "catalog_report.json").read_text())
    assert report == {"info_file": str(info), **REPORT}
    assert convert(info, out) == report


def test_catalog_is_in_string_order_of_sids(tmp_path: Path) -> None:
    info = tmp_path / "info.txt"
    info.write_text("<a_2><b_1><c_1>\tA\t1\n<a_10><b_1><c_1>\tB\t2\n", encoding="utf-8")
    convert(info, tmp_path)
    catalog = json.loads((tmp_path / "catalog.json").read_text())
    assert [tokens[0] for tokens in catalog] == ["<a_10>", "<a_2>"]  # string order, not numeric
