"""Standard-library checks of archived counts, identity and paired extrapolation contrasts."""
import csv
import json
import random
from pathlib import Path

DOC = Path(__file__).resolve().parents[5]/"docs/research/diffpure/mstar_linear"
DATA = DOC/"layer_recovery/direction"


def read(name):
    with (DATA/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def record(path):
    return json.loads(path.read_text(encoding="utf8"))


def mask(pred):
    assert len(pred)==200
    return [i%10==int(k) for i,k in enumerate(pred)]


def verify():
    ext = record(DATA/"extend.json")["pred"]
    proto = record(DOC/"cross_attack/results/protocol.json")
    sets = [set(record(p)["ids"]) for p in (DATA/"pixel.json",DATA/"holdout.json",DATA/"fresh.json")]
    sets.append(set(record(DOC/"layer_recovery/results/protocol.json")["identity"]["test_ids"]))
    assert len(set.union(*sets))==800 and all(len(x)==200 for x in sets) and sets[0]==set(proto["ids"])
    routes = list(proto["groups"])
    imgs = {(r["group"],r["stage"]):r for r in read("images")}
    for row in read("rays"):
        base = imgs[row["source"]+"/"+row["attack"],row["stage"]]
        assert int(row["eligible"])==int(row["recovered"])+int(row["failed"])
        assert row["recovered"]==base["recovered"] and row["eligible"]==base["eligible"]
        assert sum(int(row[k]) for k in ("shorter","longer","never"))==int(row["failed"])
    for r in read("extend"):
        key = r["split"]+"/"+r["source"]+"/"
        adv,clean = ext[key+r["attack"]],ext[key+"clean"]
        x,a,b,h,base = map(mask,(clean["raw"],adv["raw"],adv[r["method"]],clean[r["method"]],adv["final"]))
        actual = [sum(b),sum(h),sum(i and not j for i,j in zip(x,h)),
                  sum(i and not j and k for i,j,k in zip(x,a,b)),
                  sum(i and not j for i,j in zip(b,base)),sum(i and not j for i,j in zip(base,b))]
        assert actual==[int(r[k]) for k in ("correct","clean","spoiled","recovered","gained","lost")]
    rows = read("vectors")
    for r in rows:
        assert int(r["closer"])+int(r["only_positive"])==int(r["positive"])<=int(r["n"])
        if r["group"] in routes and r["space"]=="pixel":
            assert int(r["n"])==200-proto["groups"][r["group"]]["zero"]
    for r in read("pixel"):
        key = r["source"]+"/"+r["attack"]
        if r["method"] in ("final","half"):
            tag = "final" if r["method"]=="final" else "pixel_0.5"
            assert int(r["correct"])==sum(mask(ext["main/"+key][tag]))
    print("Verified 800 distinct IDs across four batches,",len(rows),"vector rows and archived decision counts")
    for split in ("main","holdout"):
        for group in ("linf","l2"):
            paths = [k for k in ext if k.startswith(split+"/") and not k.endswith("clean")
                     and k.endswith("_8_255")== (group=="linf")]
            for tag in ("feature_0.5","pixel_0.5"):
                differences = [[int(a)-int(b) for a,b in zip(mask(ext[k][tag]), mask(ext[k]["final"]))] for k in paths]
                delta = [sum(s)*100/len(paths) for s in zip(*differences)]
                rng = random.Random(20270101)
                draws = sorted(sum(delta[i+10*rng.randrange(20)] for i in range(10) for _ in range(20))/200
                               for _ in range(3000))
                print(split,group,tag,*(round(v,3) for v in (sum(delta)/200,draws[75],draws[2924])))


if __name__=="__main__":
    verify()
