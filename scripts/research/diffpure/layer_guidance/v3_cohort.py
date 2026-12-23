"""Lock regression, pilot and confirmatory IDs before looking at new chain outcomes."""
import csv
import random
from collections import Counter, defaultdict

from experiment import json_hash, paths, read, source, write_rows
from v3_cache import DEST, OUT


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def pick(rows, count, rng):
    # Proportional allocation by serial and 30-degree sector within each class.
    selected = []
    for c in range(10):
        bins = defaultdict(list)
        for r in rows:
            if int(r["label"])==c:
                bins[r["serial"],int(float(r["az"])//30)].append(r["sample"])
        total = sum(map(len,bins.values()))
        if total<count:
            raise ValueError(f"Too few remaining samples for class {c}")
        ideal = {k:count*len(v)/total for k,v in bins.items()}
        take = {k:int(v) for k,v in ideal.items()}
        order = sorted(bins,key=lambda k: (ideal[k]-take[k],rng.random()),reverse=True)
        for k in order[:count-sum(take.values())]:
            take[k]+=1
        selected.extend(s for k,v in bins.items() for s in rng.sample(v,take[k]))
    rng.shuffle(selected)
    return selected


def main():
    spec = source()
    old = DEST.parents[1]/"v2/results"
    rows = [r for r in read_rows(paths.DOC/"soc_angles.csv") if r["split"]=="test"]
    catalog = read(paths.OUT/"catalog.json")
    inputs = dict(previous=set(catalog["held"]), first=set(spec["ids"]["test"][:200]),
                  transfer=set(read(paths.BASE/"transfer/protocol.json")["ids"]),
                  examples={r["sample"] for r in read_rows(old/"examples.csv")},
                  witness={r["sample"] for r in read_rows(old/"witness_images.csv") if r["route"]=="witness"})
    blocked = set.union(*inputs.values())
    if set(spec["ids"]["test"])!={r["sample"] for r in rows} or len(rows)!=2425:
        raise ValueError("Invalid manifest")
    rng = random.Random(641113)
    remaining = [r for r in rows if r["sample"] not in blocked]
    pilot = pick(remaining,10,rng)
    confirm = pick([r for r in remaining if r["sample"] not in pilot],50,rng)
    # This additional diagnostic deliberately retains template failures.
    hard = [r for r in rows if r["sample"] in inputs["witness"]-set.union(*[v for k,v in inputs.items() if k!="witness"])]
    stress = rng.sample(sorted(r["sample"] for r in hard),100)
    cohorts = dict(pilot=pilot,confirm=confirm,stress=stress)
    ids = pilot+confirm+stress
    if len(set(ids))!=700 or set(pilot+confirm)&blocked:
        raise ValueError("Contaminated cohort")
    protocol = dict(source=json_hash(spec),seed=641113,blocked=json_hash(sorted(blocked)),
                    counts={k:len(v) for k,v in inputs.items()},available=len(remaining),**cohorts)
    paths.write_once(OUT/"cohort.json",protocol)
    paths.write_once(DEST/"cohort.json",protocol)
    status = {r["sample"]:r["status"] for r in read_rows(old/"verification_images.csv")
              if r["stage"]=="test" and r["name"]=="dynamic300"}
    table = []
    for r in rows:
        sid = r["sample"]
        tag = next((k for k,v in cohorts.items() if sid in v),"other")
        table.append(dict(**r,stage=tag,reason="+".join(k for k,v in inputs.items() if sid in v),
                          verified=status[sid]))
    write_rows(DEST/"cohort_audit.csv",table)
    print(Counter((r["stage"],r["verified"]) for r in table))


if __name__=="__main__":
    main()
