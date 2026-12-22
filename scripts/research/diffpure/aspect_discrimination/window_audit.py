"""Recheck every unresolved 5x5 position search and produce the final counts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from paths import DOC, atomic_json, file_hash, init, json_hash, read, source
from data import write_rows
from report import csv_rows, contrast
from compare_templates import cases, load_bank, STAGES
from margin_train import trained
from template_bank import SIZE
from window_study import BANKS, MODES, POSITION
from advpur.research.diffpure.aspect_discrimination import templates, window_verify, window_boundary


def run():
    init("cpu",.1)
    torch.set_num_threads(4)
    spec = source()
    meta = read(DOC/"window_protocol.json")
    if meta["source"]!=json_hash(spec) or meta["position"]!=POSITION:
        raise ValueError("Window results do not match data")
    rows = csv_rows(DOC/"window_status.csv")
    raw = csv_rows(DOC/"window_box.csv")
    changes,summary,paired = [],[],[]
    symbols = dict(robust="R",error="E",open="?")
    for stage in STAGES:
        rr = [r for r in rows if r["stage"]==stage]
        d,groups = cases(spec,stage)
        if d["ids"]!=[r["sample"] for r in rr] or d["y"].tolist()!=[int(r["label"]) for r in rr]:
            raise ValueError("Unexpected window input")
        px = templates.crop(d["raw"],SIZE+2*POSITION).numpy()
        results = {}
        for mode in MODES:
            for bank in BANKS:
                name = f"{bank}_{mode}"
                status = np.array([r[name] for r in rr])
                ref, = [r for r in raw if r["stage"]==stage and r["method"]==bank and
                        r["training"]==mode and r["subset"]=="all"]
                for sym,col in (("R","robust"),("C","clean_error"),("E","counterexample"),("?","open")):
                    if int(ref[col])!=int((status==sym).sum()):
                        raise ValueError("Window counts disagree")
                todo = np.flatnonzero(status=="?")
                if len(todo):
                    weights = load_bank(spec,bank) if mode=="initial" else trained(spec,bank,0 if mode=="nominal" else 8)
                    expanded = window_verify.expand(weights,POSITION)
                    for j in todo:
                        final,records = window_boundary.audit(px[j],int(d["y"][j]),*expanded)
                        for record in records:
                            item = dict(stage=stage,method=name,sample=rr[j]["sample"],outcome=final,**record)
                            changes.append(item)
                            print(item,flush=True)
                        status[j] = symbols[final]
                    del expanded
                if not np.isin(status,["C","E","R","?"]).all():
                    raise ValueError("Unknown outcome")
                results[name] = status
                for subset,mask in groups:
                    counts = Counter(status[mask].tolist())
                    n = int(mask.sum())
                    summary.append(dict(stage=stage,method=bank,training=mode,subset=subset,n=n,
                        clean=round(100*(1-counts["C"]/n),4),robust=counts["R"],counterexample=counts["E"],
                        open=counts["?"],clean_error=counts["C"],lower=round(100*counts["R"]/n,4),
                        upper=round(100*(counts["R"]+counts["?"])/n,4)))
            for bank in BANKS[1:]:
                a,b = f"angle_{mode}",f"{bank}_{mode}"
                for subset,mask in groups:
                    paired.append(dict(stage=stage,method=a,ref=b,subset=subset,
                                       **contrast(results[a][mask]=="R",results[b][mask]=="R")))
    if changes:
        write_rows(DOC/"window_boundary.csv",changes)
    write_rows(DOC/"window_final.csv",summary)
    write_rows(DOC/"window_final_paired.csv",paired)
    atomic_json(DOC/"window_final_protocol.json",dict(source=json_hash(meta),initial=file_hash(DOC/"window_status.csv"),
        code={p.name:file_hash(p) for p in (Path(__file__),Path(window_boundary.__file__))},
        n_ambiguous=sum(int(r["open"]) for r in raw if r["subset"]=="all"),
        n_unresolved=sum(int(r["open"]) for r in summary if r["subset"]=="all")))


if __name__=="__main__":
    run()
