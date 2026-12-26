# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Save a model's real answers, so that the page also works where no model runs.

Takes the options of ``server.py`` and writes ``page/recorded/``. Any web server can then show
``page/``, for example ``python -m http.server``. The page offers only steps that have a saved
answer: it never guesses one.
"""

import argparse
import datetime
import json
from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import regex as re

from examples.online_serving.demo.server import PAGE, Demo, build

KEEP = 20  # answers saved for each history: ten to show, and more for those that get hidden


def histories(store: dict[str, Any], picks: int) -> Iterator[tuple[int, ...]]:
    """All ways to pick up to ``picks`` products from the shelf, then each example with its
    shorter starts, with one product removed, and with two neighbours swapped.
    """
    for n in range(1, picks + 1):
        yield from product(store["shelf"], repeat=n)
    for example in store["examples"]:
        h = tuple(example["history"])
        yield from (h[:n] for n in range(1, len(h) + 1))
        yield from (h[:i] + h[i + 1 :] for i in range(len(h)))
        yield from (h[:i] + (h[i + 1], h[i]) + h[i + 2 :] for i in range(len(h) - 1))


def record(demo: Demo, picks: int, gpu: str) -> dict[str, Any]:
    """What the page needs: the store, and the answers by history."""
    store = demo.describe()
    latest = (h[-store["max_history"] :] for h in histories(store, picks) if h)
    answers = {}
    for done, history in enumerate(dict.fromkeys(latest), start=1):
        answer: dict[str, Any] = {}
        for mode in demo.backends:
            got = demo.recommend(list(history), mode)
            answer["request"] = got["request"]
            answer[mode] = {"candidates": got["candidates"][:KEEP], "ms": got["ms"]}
        answers[" ".join(map(str, history))] = answer
        if done % 100 == 0:
            print(f"{done} histories", flush=True)
    # Products that never appear are left empty: a big catalog would make a slow page.
    used = {*store["shelf"], *(i for e in store["examples"] for i in (*e["history"], e["next"]))}
    for answer in answers.values():
        used.update(c for mode in demo.backends for c in answer[mode]["candidates"])
    codes = {store["items"][i]["code"] for i in used if isinstance(i, int)}
    items = [item if item["code"] in codes else {} for item in store["items"]]
    recorded = {"date": datetime.date.today().isoformat(), "gpu": gpu}
    return store | {"items": items, "recorded": recorded, "answers": answers}


def save(folder: Path, recording: dict[str, Any]) -> Path:
    """Write the recording and add it to ``index.json``, next to those of other stores.

    An entry of ``index.json`` with a ``url`` instead of a ``file`` is a link that the page shows.
    """
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{recording['name']}: {recording['store']}"
    path = folder / (re.sub(r"\W+", "-", name).strip("-").lower() + ".json")
    path.write_text(json.dumps(recording, separators=(",", ":")), encoding="utf-8")
    index = folder / "index.json"
    files = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    files = [f for f in files if f.get("file") != path.name] + [{"name": name, "file": path.name}]
    index.write_text(json.dumps(files), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    parser.add_argument("--out", type=Path, default=PAGE / "recorded")
    parser.add_argument("--gpu", required=True, help='what the servers run on, as in "one L4"')
    parser.add_argument("--picks", type=int, default=3, help="products to pick from the shelf")
    demo, args = build(parser, argv)
    path = save(args.out, record(demo, args.picks, args.gpu))
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
