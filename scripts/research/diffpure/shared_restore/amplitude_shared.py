"""Separate reduced over-correction on jointly recovered inputs from changing which inputs recover."""
import numpy as np

import amplitude_table as tables_amp
import cross_reader as cross
import study as s
import tables


def compare(a, b):
    """Report A as the intervention, B as the reference. All counts over exactly paired samples."""
    for k in ("damaged", "repaired", "worse", "repaired_five"):
        if a[k].shape != b[k].shape or a[k].dtype != bool or b[k].dtype != bool:
            raise ValueError("Mismatched paired event")
    if not np.array_equal(a["damaged"], b["damaged"]):
        raise ValueError("Changed eligibility")
    for record in (a, b):
        if (np.any(record["repaired"] & ~record["damaged"])
                or np.any((record["worse"] | record["repaired_five"]) & ~record["repaired"])
                or np.any(record["worse"] & record["repaired_five"])):
            raise ValueError("Invalid nested events")
    common = a["repaired"] & b["repaired"]
    new, lost = a["repaired"] & ~common, b["repaired"] & ~common
    row = dict(damaged=int(a["damaged"].sum()), common=int(common.sum()),
               new=int(new.sum()), lost=int(lost.sum()))
    for key in ("worse", "repaired_five"):
        aa, bb = a[key], b[key]
        within, before = int((common & aa).sum()), int((common & bb).sum())
        enters, leaves = int((new & aa).sum()), int((lost & bb).sum())
        if int(aa.sum()-bb.sum()) != within-before+enters-leaves:
            raise ValueError("Failed decomposition")
        row.update({key+"_"+k: v for k, v in dict(a_common=within, b_common=before,
                                                 a_new=enters, b_lost=leaves,
                                                 net=int(aa.sum()-bb.sum())).items()})
    return row


def main():
    run = tables_amp.run
    plan = run.plan()
    root = tables_amp.DEST
    meta = s.read(root/"verified.json")
    if (meta["plan"] != s.json_hash(plan) or s.read(run.REGISTERED) != plan
            or meta["analysis"] != s.sha(tables_amp.__file__)
            or meta["records"]["overview"] != s.sha(root/"overview.csv")):
        raise ValueError("Changed strength comparison")
    ids, full = cross.resolve(["foundation", *tables_amp.METHODS])
    small, _ = tables_amp.half_tables(plan, ids)
    y = np.asarray([k for _, k in ids])
    reference = {(int(r["level"]), r["attack"], r["method"]): r
                 for r in tables.read_rows(root/"overview.csv")}
    output = []
    for level, dataset in ((8, full), (4, small)):
        for attack in cross.ATTACKS:
            rt = f"res{level}_{attack}"
            sets = {}
            for m in tables_amp.METHODS:
                v = tables_amp.true_recovery(y, full["clean", "raw"], dataset[rt, "raw"], dataset[rt, m], "res")
                for event, col in (("damaged", "r_damaged"), ("repaired", "r_repaired"),
                                   ("worse", "r_worse"), ("repaired_five", "r_joint")):
                    if int(v[event].sum()) != int(reference[level, attack, m][col]):
                        raise ValueError("Incorrect repair denominator")
                sets[m] = v
            for a, b in run.pairs():
                output.append(dict(level=level, attack=attack, method=a, baseline=b, n=len(y),
                                   **compare(sets[a], sets[b])))
    tables.write(root/"shared_repair.csv", output)
    print("verified shared repair cohorts", len(output))


if __name__ == "__main__":
    main()
