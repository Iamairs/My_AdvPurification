"""Paired chain report, with exact chip checks and block sensitivities."""
from pathlib import Path
import numpy as np
import torch

from experiment import atomic_json, evaluation, json_hash, load, read, source, write_rows
from v3_chain import BASE, DEST, BATCH, NAMES, config, metadata, verify
from v3_cohort import read_rows
from summarize_adaptive import matched


def block_interval(delta,keys,rng):
    # Sensitivity to shared vehicles/sectors, not independent samples per angle.
    unique = sorted(set(keys))
    parts = [delta[np.array(keys)==k] for k in unique]
    weights = rng.integers(len(parts),size=(5000,len(parts)))
    ratio = (np.array([p.sum() for p in parts])[weights].sum(1) /
             np.array([len(p) for p in parts])[weights].sum(1))
    return np.percentile(ratio*100,[2.5,97.5]).tolist()


def report(name,origins):
    root = BASE/name
    dest = DEST/"chain"/name
    m = read(root/"protocol.json")
    ids = m["ids"]
    spec = source()
    if (m!=metadata(m["stage"],m["radius"],ids,spec,m["device"]) or m!=read(dest/"protocol.json")
            or len(set(ids))!=len(ids) or len(set(origins))!=len(origins)):
        raise ValueError("Mixed protocols or duplicated candidates")
    d = evaluation(spec)
    ix = [d["ids"].index(s) for s in ids]
    meta = {r["sample"]:r for r in read_rows(DEST/"cohort_audit.csv")}
    rows,times,all_hits = [],[],[]
    for origin in origins:
        method,_,loss = origin.partition("_")
        cfg = config(m["stage"],m["radius"],loss or "margin",method)
        pack = []
        seconds = peak = 0
        for j in range(0,len(ids),BATCH):
            sl = slice(j,j+BATCH)
            r = load(root/origin/f"{j:04d}.pt",[json_hash(m),origin,cfg,j])
            verify(r,ids[sl],d["raw"][ix[sl]],d["y"][ix[sl]],cfg["epsilon"])
            seconds += r["seconds"]
            peak = max(peak,r["peak"])
            for i,sid in enumerate(ids[sl]):
                rec = dict(sample=sid,origin=origin,label=int(r["label"][i]),
                           grad=float(r["grad"][i]) if origin!="clean" else "",linf=float(r["linf"][i]),
                           **{k:int(v[i]) for k,v in r["pred"].items()})
                if m["radius"]<=8 and meta[sid]["verified"]=="robust" and rec["bank"]!=rec["label"]:
                    raise ValueError("Certified reference changed")
                pack.append(rec)
        rows.extend(pack)
        h = np.array([[r[k]==r["label"] for k in NAMES] for r in pack])
        all_hits.append(h)
        times.append(dict(origin=origin,n=len(ids),seconds=round(seconds,2),peak=peak,
                          **dict(zip(NAMES,h.sum(0).tolist()))))
    joint = np.logical_and.reduce(all_hits)
    times.append(dict(origin="all",n=len(ids),seconds="",peak="",**dict(zip(NAMES,joint.sum(0).tolist()))))
    rng = np.random.default_rng(706011)
    comparison = []
    a = joint[:,NAMES.index("learned")]
    for ref in ("shrink","continuous","fusion","bank","risk","calibrated"):
        b = joint[:,NAMES.index(ref)]
        paired = matched(a,b)
        delta = a.astype(float)-b
        vehicles = [meta[s]["serial"] for s in ids]
        blocks = [v+"_"+str(int(float(meta[s]["az"])//30)) for v,s in zip(vehicles,ids)]
        bounds = block_interval(delta,vehicles,rng)+block_interval(delta,blocks,rng)
        comparison.append(dict(ref=ref,**paired,vehicle_low=bounds[0],vehicle_high=bounds[1],
                               sector_low=bounds[2],sector_high=bounds[3],
                               approximate_n=round(7.84*float((a!=b).mean())/.02**2)))
    value = 0.
    for i,r in enumerate(sorted(comparison,key=lambda q:q["exact_p"])):
        value = max(value,min(1.,(len(comparison)-i)*r["exact_p"]))
        r["holm_p"] = value
    write_rows(dest/"outputs.csv",rows)
    write_rows(dest/"summary.csv",times)
    write_rows(dest/"comparisons.csv",comparison)
    atomic_json(dest/"complete.json",dict(protocol=json_hash(m),origins=origins,rows=len(rows)))
    from v3_evidence import report as verify_matrix
    verify_matrix(dest)
    print(times[-1],flush=True)
