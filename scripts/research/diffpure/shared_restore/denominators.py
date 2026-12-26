"""Audit clean mistakes and zero edits in fixed archives without dropping any primary query."""
import argparse
import numpy as np

import cross_reader as cross
import tables


def summarize(ids, values, dest):
    y = np.array([label for sid, label in ids])
    n = len(y)
    clean = values["clean", "raw"]
    rows, summary = [], []
    for (rt, method), output in values.items():
        raw = values[rt, "raw"]
        source = None if rt == "clean" else rt.split("8_")[0]
        changed = raw["rmse"] > 0
        if rt != "clean" and np.any((raw["ssim"] < .9999) & ~changed):
            raise ValueError("Unexpected zero-edit structural score")
        if source is not None:
            summary.append(dict(route=rt, method=method, n=n, actual_edit=int(changed.sum()),
                                originally_correct=int((clean[source] == y).sum()),
                                clean_missed_without_edit=int(((clean[source] != y) & ~changed).sum()),
                                clean_right_without_edit=int(((clean[source] == y) & ~changed).sum()),
                                output_untouched=int((output["displacement"] == 0).sum())))
        for reader in cross.NAMES:
            before, after = raw[reader] == y, output[reader] == y
            originally_right = clean[reader] == y
            damaged = originally_right & ~before
            actual = damaged & changed
            lost = before & ~after
            gain = ~before & after
            rows.append(dict(route=rt, method=method, reader=reader, n=n, correct=int(after.sum()),
                             originally_correct=int(originally_right.sum()), before=int(before.sum()),
                             retained=int((before & after).sum()), actual_edit=int(changed.sum()),
                             actual_correct=int((changed & after).sum()), gained=int(gain.sum()), lost=int(lost.sum()),
                             originally_correct_lost=int((originally_right & ~after).sum()),
                             damaged=int(damaged.sum()), repaired=int((damaged & after).sum()),
                             damaged_actual=int(actual.sum()), repaired_actual=int((actual & after).sum()),
                             unchanged_input_gain=int((~changed & gain).sum()),
                             unchanged_input_loss=int((~changed & lost).sum())))
    tables.write(dest/"clean_paired.csv", rows)
    tables.write(dest/"input_counts.csv", summary)


if __name__ == "__main__":
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    plan = json.loads((tables.DOC.parents[4]/args.plan).read_text(encoding="utf-8-sig"))
    summarize(*cross.resolve(plan["groups"]), cross.DEST/plan["tag"])
