"""Lock the single-draw image method and report the matched two-draw alternative."""
import sys
import time
from pathlib import Path

import torch

from experiment import atomic_json, file_hash, json_hash, paths, source, write_rows
from v3_cache import DEST, setup
from v3_common import gr
from v3_observe import fetch
from v3_learn import restore_heads, fuse


@torch.no_grad()
def run(device):
    setup(device)
    spec = source()
    net = paths.classifier(spec,device)
    cfg,heads = restore_heads(device)
    val = fetch(spec,device,"val")
    n = 413
    totals = []
    for i,route in enumerate(("clean","current","old")):
        sl = slice(i*n,(i+1)*n)
        v = val["features"][sl].to(device)
        y = val["label"][sl].to(device)
        logits = val["logits"][sl].to(device)
        scores = val["scores"][sl].to(device)
        out = val["out"][sl].to(device)
        z = val["z"][sl].to(device)
        soft = cfg["soft"]
        methods = dict(bank=scores,ddim=logits,continuous=val["proposal"][sl].to(device),
                       shrink=val["shrink"][sl].to(device),
                       calibrated=fuse(scores,logits,v.new_full((len(v),),soft["gain"]),soft["temp"]))
        if i!=2:
            methods["mean2"] = val["average"][sl].to(device)
        for key,head in heads.items():
            if i==2 and head.mean.numel()==12:
                continue
            gain = head.gain(v)
            methods[key] = torch.cat([net(b) for b in gr.blend(z,out,gain).split(16)])
            methods["fusion_"+key] = fuse(scores,logits,gain,.075)
        for k,r in methods.items():
            total = int((r.argmax(1)==y).sum())
            totals.append(dict(route=route,name=k,n=len(y),correct=total))
        print(route,{r["name"]:r["correct"] for r in totals if r["route"]==route},flush=True)
    write_rows(DEST/"selection.csv",totals)
    # Compare the selected cross-fitted predictor with v2 even if the validation scores saturate.
    frozen = dict(single=cfg["single"], soft=cfg["soft"], validation=json_hash(totals),
                  heads=file_hash(DEST/"heads.json"), device=device,
                  code=file_hash(Path(__file__)),predeclared="minimum validation three-event Brier, one draw")
    paths.write_once(DEST/"selection.json",frozen)


if __name__=="__main__":
    run(sys.argv[1])
