"""Recompute the 14-day totals from the public aggregates. No services required."""

import csv
from pathlib import Path


def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    daily = rows("daily.csv")
    totals = {k: sum(int(d[k]) for d in daily) for k in daily[0] if k != "day_kst"}
    print(totals)
    assert len({d["day_kst"] for d in daily}) == 15
    assert sum(totals[k] for k in ("success", "missing", "failed", "running")) == 2016
    assert sum(v for k, v in totals.items() if k.endswith("_newly_seen")) == 620
    assert sum(v for k, v in totals.items() if k.endswith("_initial_snapshot")) == 46
    results = rows("queries.csv")
    assert len(results) == 120
    for mode in ("previous", "candidate", "control"):
        group = [r for r in results if r["mode"] == mode]
        assert {r["case"] for r in group} == {f"L-{i:02}" for i in range(1, 41)}
        assert all(r["http"] == "200" for r in group)
        assert all(0 <= int(r["relevant"]) <= int(r["returned"]) <= 10 for r in group)
        pos = [r for r in group if int(r["gold"])]
        neg = [r for r in group if not int(r["gold"])]
        hit = sum(bool(r["first_hit"]) for r in pos)
        correct = sum(int(r["relevant"]) for r in pos)
        returned = sum(int(r["returned"]) for r in pos)
        gold = sum(int(r["gold"]) for r in pos)
        empty = sum(r["returned"] == "0" for r in neg)
        wrong = sum(int(r["returned"]) for r in neg)
        constraints = all(r["date_ok"] == "1" and r["wrong_publisher"] == "0" for r in group)
        changed = sum(r["same_ranked_ids_as_previous"] == "0" for r in group)
        assert (len(pos), len(neg), gold) == (30, 10, 96)
        passed = hit / len(pos) >= 0.85 and correct / returned >= 0.70
        passed = passed and empty / len(neg) >= 0.80 and constraints
        print(
            f"{mode}: Hit@10 {hit}/{len(pos)}, precision {correct}/{returned}, "
            f"recall {correct}/{gold}, empty {empty}/{len(neg)}, false returns {wrong}, "
            f"constraints {constraints}, changed lists {changed}, passed {passed}"
        )


if __name__ == "__main__":
    main()
