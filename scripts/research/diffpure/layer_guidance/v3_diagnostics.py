"""Audit denominators, event rates, class-specific harms and conditional gains."""
import numpy as np

from experiment import write_rows, source
from v3_cache import DEST
from v3_cohort import read_rows


def rows_for(stage,route,rows):
    value = lambda key: np.array([int(r[key]) for r in rows])
    y = value("label")
    a,b = value("bank")==y, value("ddim")==y
    result = []
    for only_a,only_b in ((0,0),(1,0),(0,1),(1,1)):
        mask = (a==only_a)&(b==only_b)
        if not mask.any():
            continue
        r = dict(stage=stage,route=route,bank=only_a,ddim=only_b,n=int(mask.sum()))
        for k in ("prior","weight1","weight2"):
            v = np.array([float(t[k]) for t in rows])[mask]
            r[k] = round(float(v.mean()),6)
        for k in ("learned","risk","continuous","shrink","fusion","fusion2","hard"):
            r[k] = int((value(k)[mask]==y[mask]).sum())
        result.append(r)
    return result


def main():
    spec = source()
    rows = read_rows(DEST/"risk_images.csv")
    summaries,classes = [],[]
    for stage,n in (("soc",2425),("transfer",200),("vv",3569),("dep30",1151),("cv",2710)):
        base = read_rows(DEST/f"{stage}_images.csv")
        pack = {(r["sample"],r["route"]):r for r in base}
        routes = sorted(set(r["route"] for r in base))
        if len(pack)!=len(base) or len(base)!=n*len(routes):
            raise ValueError("Invalid denominator")
        for route in routes:
            sub = [r for r in rows if r["stage"]==stage and r["route"]==route]
            if len(sub)!=n or len({r["sample"] for r in sub})!=n:
                raise ValueError("Repeated sample")
            for r in sub:
                earlier = pack[r["sample"],route]
                if any(r[k]!=earlier[k] for k in ("label","ddim","bank","continuous","learned","shrink","raw","hard","fusion")):
                    raise ValueError("Changed baseline")
                r.update(prior=earlier["weight"],weight1=earlier["gain"],weight2=r["gain"])
            summaries.extend(rows_for(stage,route,sub))
            if stage=="soc" and route=="clean":
                for label,name in enumerate(spec["classifier"]["classes"]):
                    g = [r for r in sub if int(r["label"])==label]
                    for k in ("learned","shrink","risk","bank","fusion","fusion2"):
                        classes.append(dict(name=name,method=k,n=len(g),
                                  raw_correct=sum(r["raw"]==r["label"] for r in g),
                                  harmed=sum(r["raw"]==r["label"]!=r[k] for r in g),
                                  saved=sum(r["raw"]!=r["label"]==r[k] for r in g)))
    write_rows(DEST/"conditional.csv",summaries)
    write_rows(DEST/"clean_by_class.csv",classes)
    paths = read_rows(DEST/"paths.csv")
    stats = []
    for route in ("clean","seventh"):
        subset = [r for r in paths if r["route"]==route]
        median = lambda k:np.median([float(r[k]) for r in subset])
        stats.append(dict(route=route,n=len(subset),max_error=max(float(r["reconstruction"]) for r in subset),
                weight_dominant=sum(float(r["w"])>max(float(r["z"]),float(r["d"])) for r in subset),
                **{k:median(k) for k in ("z","d","w","whole","zd","zw","dw")}))
    write_rows(DEST/"path_summary.csv",stats)
    print("Paired rows",len(rows),"conditional groups",len(summaries))


if __name__=="__main__":
    main()
