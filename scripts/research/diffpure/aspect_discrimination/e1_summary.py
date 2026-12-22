"""Match the zero-reference run to the previous three chains and verify all IDs."""
import csv
import math

from paths import OUT,ROOT,DOC,read,json_hash
from data import write_rows


def main():
    folder = OUT/"e1"
    prior = ROOT/"docs/research/diffpure/clean_response_transport/results_20261222"
    with (prior/"matched.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    protocol = read(folder/"protocol.json")
    if read(folder/"complete.json")["protocol"]!=json_hash(protocol):
        raise ValueError("Incomplete E1")
    old = read(prior/"protocol.json")["eot"]["eot2_n30_b5"]["protocol"]
    if protocol["source"]!=json_hash(old) or old["ids"]!=protocol["ids"]:
        raise ValueError("EOT inputs changed")
    baseline = [r for r in data if r["method"]=="ddim"]
    for j in range(0,30,5):
        pack = read(folder/f"zero_{j:03d}.json")
        for i,sid in enumerate(pack["ids"]):
            other = baseline[j+i]
            if (other["sample"]!=sid or int(other["label"])!=pack["y"][i] or
                    not 0<=pack["linf"][i]<=8/255+2e-6 or not 0<pack["gradient"][i]<math.inf):
                raise ValueError("Unmatched EOT evaluation or invalid gradient")
            data.append(dict(sample=sid,method="zero",label=str(pack["y"][i]),
                         **{k:str(v[i]) for k,v in pack["predictions"].items()}))
    for key in ("ddim","full","residual","zero"):
        rows = [r for r in data if r["method"]==key]
        if [r["sample"] for r in rows]!=protocol["ids"]:
            raise ValueError("Cohort differs")
        print(key,[sum(r[m]==r["label"] for r in rows) for m in ("clean","pgd","autoattack","adaptive")])
    write_rows(DOC/"e1.csv",data)


if __name__=="__main__":
    main()
