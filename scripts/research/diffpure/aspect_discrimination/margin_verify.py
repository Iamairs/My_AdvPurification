"""Verify trained linear banks using the same integer verifier on all five splits."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,atomic_json,file_hash,init,json_hash,read,source
from data import since,write_rows
from report import contrast
from compare_templates import cases,verify_case,STAGES
from margin_train import config,BANKS,RADII,trained,FOLDER
from advpur.research.diffpure.aspect_discrimination import templates as t
from template_bank import SIZE


def run():
    init("cpu",.1)
    spec = source()
    manifest = read(DOC/"margin_protocol.json")
    if manifest["config"]!=config(spec):
        raise ValueError("Changed protocol")
    meta = dict(src=json_hash(spec),weights=manifest["hashes"],code=file_hash(Path(__file__)),
                verification=read(DOC/"appearance_run.json"))
    stats,details,paired = [],[],[]
    start = time.monotonic()
    for stage in STAGES:
        data,groups = cases(spec,stage)
        x = t.to_pixels(data["raw"],SIZE).numpy()
        predictions = {}
        for name in BANKS:
            for radius in RADII:
                m = f"{name}_{radius}"
                if file_hash(FOLDER/(m+".pt"))!=manifest["hashes"][m]:
                    raise ValueError("Changed trained bank")
                w = trained(spec,name,radius)
                result = verify_case(data,x,stage,"margin_"+m,w,meta)
                status = np.array([r["status"] for r in result["rows"]])
                predictions[m] = status
                clean = (result["clean"]==data["y"]).numpy()
                if not np.array_equal(clean,status!="clean_error"):
                    raise ValueError("Unexpected clean statuses")
                for subset,mask in groups:
                    n = int(mask.sum())
                    counter = Counter(status[mask].tolist())
                    stats.append(dict(stage=stage,bank=name,radius=radius,subset=subset,n=n,
                                      clean=round(float(clean[mask].mean()*100),4),
                                      lower=round(100*counter["robust"]/n,4),
                                      upper=round(100*(counter["robust"]+counter["open"])/n,4),
                                      robust=counter["robust"],witness=counter["error"],
                                      clean_error=counter["clean_error"],open=counter["open"]))
        contrasts = [(f"{m}_8",f"{m}_0") for m in BANKS]
        contrasts.extend((f"angle_{r}",f"{m}_{r}") for m in BANKS if m!="angle" for r in RADII)
        for a,b in contrasts:
            for sub,mask in groups:
                paired.append(dict(stage=stage,subset=sub,method=a,ref=b,
                                   **contrast(predictions[a][mask]=="robust",predictions[b][mask]=="robust")))
        symbols = dict(robust="R",error="E",clean_error="C",open="?")
        for i,sid in enumerate(data["ids"]):
            details.append(dict(stage=stage,sample=sid,label=int(data["y"][i]),
                                **{n:symbols[s[i]] for n,s in predictions.items()}))
        print(stage,since(start),flush=True)
    write_rows(DOC/"margin_verified.csv",stats)
    write_rows(DOC/"margin_paired.csv",paired)
    write_rows(DOC/"margin_status.csv",details)
    atomic_json(DOC/"margin_run.json",meta)


if __name__=="__main__":
    run()
