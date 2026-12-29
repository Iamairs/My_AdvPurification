"""Numerical controls on existing L2 images. No training, purification or attack generation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import arithmetic_identity
from advpur.research.diffpure.mstar_linear import resources, inference
from advpur.research.diffpure.mstar_linear.cross_attack import analysis as an, engine as e, protocol as p
from scripts.research.diffpure.mstar_linear import check_precision as prec


def summary(logits, original, archived, labels):
    top = logits.topk(2).values
    gap = top[:,0]-top[:,1]
    mismatch = original != archived
    coord = logits.argmax(1)
    return dict(n=len(coord),correct=int((coord==labels).sum()),disagree_archive=int((coord!=archived).sum()),
                disagree_main=int((coord!=original).sum()),median_top_gap=an.median(gap),
                mismatch_max_gap=float(gap[mismatch].max()) if mismatch.any() else "",
                mismatch_median_gap=an.median(gap[mismatch]))


@torch.no_grad()
def run(mode):
    cfg=resources.configuration()
    data=p.load(cfg)
    study=an.Study(cfg)
    archive,test=data["archive"],data["test"]
    position={archive.ids[i]:j for j,i in enumerate(archive.evaluation)}
    batches=prec.assigned_batches([position[sid] for sid in test.ids],len(position))
    _,net=inference.load_trained("shared",mode)
    networks=e.readers(data,net,mode)
    rows=[]
    for key,model in networks.items():
        for attack in ("cw","deepfool"):
            images,archived=p.examples(data,key,attack)
            original=study.output((key,attack),"raw",head="original")
            if mode=="cpu":
                scores={"cpu_fp32":prec.replay(model,images,"strict_fp32",mode)}
                # Evaluate double precision on the entire group, including very small gaps.
                scores["cpu_fp64"]=prec.replay(model.double(),images.double(),"strict_fp32",mode)
                model.float()
            else:
                with sdpa_kernel(SDPBackend.MATH):
                    scores={"strict10":prec.replay(model,images,"strict_fp32",mode),
                            "strict32":prec.replay(model,images,"strict_fp32",mode,size=32)}
                if not torch.equal(scores["strict10"].argmax(1),original):
                    raise ValueError("Changed main predictions")
                scores.update(default10=prec.replay(model,images,"default",mode),
                              default32=prec.replay(model,images,"default",mode,size=32),
                              default32_slot=prec.replay(model,images,"default",mode,batches=batches),
                              default32_no_tf32=prec.replay(model,images,"default",mode,disable_tf32=True,size=32))
            for tag,logits in scores.items():
                rec=summary(logits,original,archived,test.labels)
                rows.append(dict(source=key,attack=attack,mode=tag,**rec))
                print(key,attack,tag,rec["correct"],rec["disagree_archive"],rec["disagree_main"],flush=True)
    name="precision_"+mode
    digest=an.save(name,rows)
    atomic_json(p.TABLES/(name+".json"),dict(sample=json_hash(study.ids),code=e.code(__file__,prec.__file__),
                arithmetic=arithmetic_identity(),table=digest,torch=str(torch.__version__)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("cpu","cuda"))
    args=parser.parse_args()
    if args.mode=="cuda" and torch.cuda.device_count()!=1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    run(args.mode)
