# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Convert a MiniOneRec item info file into a deduplicated SID catalog.

Several items can share one SID: the catalog lists each SID once and a side map
keeps the items behind it.

Usage::

    python -m benchmarks.minionerec.convert_catalog \\
        --info Office_Products_5_2016-10-2018-11.txt --output-dir out
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from benchmarks.baseline import write_json
from benchmarks.minionerec.upstream import read_info
from tools.constraints.build_constraint_triples import process_catalog


def convert(info_path: Path, output_dir: Path) -> dict:
    """Write the catalog, triples, side map and report files; return the report."""
    rows = read_info(info_path)
    tokens_by_sid = {row.sid: list(row.tokens) for row in rows}
    items_by_sid: dict[str, list[str]] = {}
    for row in rows:
        items_by_sid.setdefault(row.sid, []).append(row.item_id)
    catalog = [tokens_by_sid[sid] for sid in sorted(tokens_by_sid)]

    write_json(output_dir / "catalog.json", catalog)  # type: ignore[arg-type]
    triples = process_catalog(
        str(output_dir / "catalog.json"), str(output_dir / "constraint_triples.json")
    )
    write_json(output_dir / "sid_to_items.json", dict(sorted(items_by_sid.items())))
    shared = [items for items in items_by_sid.values() if len(items) > 1]
    report = {
        "info_file": str(info_path),
        "info_sha256": hashlib.sha256(info_path.read_bytes()).hexdigest(),
        "items": len(rows),
        "unique_sids": len(catalog),
        "shared_sids": len(shared),
        "items_on_shared_sids": sum(len(items) for items in shared),
        "distinct_a": len({sid[0] for sid in catalog}),
        "distinct_b": len({sid[1] for sid in catalog}),
        "distinct_c": len({sid[2] for sid in catalog}),
        "triples_written": triples,
    }
    write_json(output_dir / "catalog_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--info", type=Path, required=True, help="MiniOneRec item info file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for outputs.")
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.info, args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
