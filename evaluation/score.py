"""Recompute pooled metrics from ranked document aliases using only the standard library."""

import json
import sys
from pathlib import Path

MODES = ("plain", "baseline", "enhanced")


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate cases")
    for row in rows:
        for field in (*MODES, "gold"):
            ids = row[field]
            if field == "gold" and ids is None:
                continue
            if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("invalid aliases")
            if len(ids) != len(set(ids)) or (field != "gold" and len(ids) > 10):
                raise ValueError("duplicate article or invalid depth")
    return rows


def hits(row, mode, k=10):
    return len(set(row[mode][:k]).intersection(row["gold"]))


def counts(rows, mode):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if r["gold"] == []]
    found = sum(hits(r, mode) for r in pos)
    return [
        (sum(hits(r, mode, 1) for r in pos), len(pos)),
        (sum(bool(hits(r, mode)) for r in pos), len(pos)),
        (found, sum(len(r[mode]) for r in pos)),
        (found, sum(len(r["gold"]) for r in pos)),
        (sum(not r[mode] for r in neg), len(neg)),
    ]


def ratio(pair):
    n, d = pair
    return f"{n}/{d} ({n / d:.1%})" if d else "—"


def report(rows):
    print("| Set | Mode | Hit@1 | Hit@10 | Relevant / returned (+) | Recall (+) | Empty (−) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for label in ["All", *sorted({r["key"].split("-")[0] for r in rows})]:
        group = [r for r in rows if label == "All" or r["key"].startswith(label + "-")]
        for mode in MODES:
            print("|", " | ".join([label, mode, *map(ratio, counts(group, mode))]), "|")
    print("\nBaseline → enhanced, paired questions (counts):\n")
    print("| Event | Both | Baseline only | Enhanced only | Neither |")
    print("|---|---:|---:|---:|---:|")
    for event, cases, test in (
        ("Hit@1 (+)", [r for r in rows if r["gold"]], lambda r, m: hits(r, m, 1)),
        ("Hit@10 (+)", [r for r in rows if r["gold"]], hits),
        ("Empty (+)", [r for r in rows if r["gold"]], lambda r, m: not r[m]),
        ("Empty (−)", [r for r in rows if r["gold"] == []], lambda r, m: not r[m]),
    ):
        pairs = [(bool(test(r, "baseline")), bool(test(r, "enhanced"))) for r in cases]
        totals = [
            pairs.count(p) for p in ((True, True), (True, False), (False, True), (False, False))
        ]
        print("|", event, "|", " | ".join(map(str, totals)), "|")
    print("\nExcluded (incomplete labels):", ", ".join(r["key"] for r in rows if r["gold"] is None))
    print(
        "\nLost all relevant hits:",
        ", ".join(
            r["key"] for r in rows if r["gold"] and hits(r, "baseline") and not hits(r, "enhanced")
        ),
    )


if __name__ == "__main__":
    report(
        load(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("ranks.jsonl"))
    )
