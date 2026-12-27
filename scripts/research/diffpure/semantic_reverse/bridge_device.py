"""Independently replay every paired interpolation with exactly the same scoring device as the main study."""
import argparse

import bridge_direction as direction
from bridge_direction import s, DEST

OUT = DEST/"direction_gpu"


def verify():
    def records(key):
        folder = DEST/key
        done = s.read(folder/"complete.json")
        if (s.json_hash(s.read(folder/"protocol.json")) != done["protocol"] or
                s.sha(folder/"items.csv") != done["items"]):
            raise ValueError("Wrong direction records")
        return s.read_csv(folder/"items.csv")

    checks = {}
    for a, b in zip(records("direction"), records("direction_gpu"), strict=True):
        if any(a[k] != b[k] for k in ("sample", "route", "label", "method", "reader")):
            raise ValueError("Interpolation chips changed")
        key = a["route"], a["method"]
        d = checks.setdefault(key, dict(route=key[0], method=key[1], n=0, changed_prediction=0, changed_correct=0,
                                        max_gap_diff=0., max_rmse_diff=0.))
        d["n"] += 1
        d["changed_prediction"] += int(a["pred"] != b["pred"])
        d["changed_correct"] += int(a["correct"] != b["correct"])
        d["max_gap_diff"] = max(d["max_gap_diff"], round(abs(float(a["gap"])-float(b["gap"])), 9))
        d["max_rmse_diff"] = max(d["max_rmse_diff"], round(abs(float(a["rmse"])-float(b["rmse"])), 9))
    if len(checks) != 34 or any(v["n"] != 413 for v in checks.values()):
        raise ValueError("Not all controls were scored")
    s.write_rows(OUT/"device_differences.csv", list(checks.values()))
    print("changed", sum(r["changed_prediction"] for r in checks.values()),
          "correct changes", sum(r["changed_correct"] for r in checks.values()),
          "max gap", max(r["max_gap_diff"] for r in checks.values()))


if __name__ == "__main__":
    args = argparse.Namespace(cpu=False, smoke=False)
    direction.OUT = OUT
    direction.main(args)
    verify()
