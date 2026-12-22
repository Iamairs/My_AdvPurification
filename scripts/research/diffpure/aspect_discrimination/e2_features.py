"""Where do clean chips move relative to fixed training class centroids and head?"""
import argparse
import csv
import torch

from paths import DOC, ROOT, classifier, init, source, split
from data import evaluation, write_rows
from advpur.research.diffpure.aspect_discrimination.features import encode, margin, unit, class_prototypes


@torch.no_grad()
def extract(net, x, device):
    parts = []
    for batch in x.split(64):
        v = batch.to(device)
        layers, logits = encode(net,v,True)
        if not parts:
            torch.testing.assert_close(net(v), logits, atol=1e-5, rtol=1e-5)
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid logits")
        parts.append([f.cpu() for f in [*layers,logits]])
    return [torch.cat(x) for x in zip(*parts)]


def mean(x):
    return round(float(x.double().mean()),6)


def run(device):
    init(device,.12)
    spec = source()
    train = split(spec,"train")
    classes = train.classes
    net = classifier(spec,device)
    x,y,_ = zip(*(train[i] for i in range(len(train))))
    train_features = extract(net,torch.stack(x),device)
    centers = [class_prototypes(h,torch.tensor(y)) for h in train_features[:-1]]
    pack = evaluation(spec)
    y = pack["y"]
    original = extract(net,pack["raw"],device)
    bmp,tank = classes.index("BMP2"),classes.index("T72")
    base = original[-1].argmax(1)
    summary,confusion,per_image = [],[],[]
    prev = ROOT / "docs/research/diffpure/clean_response_transport/results_20261222/predictions.csv"
    with prev.open(encoding="utf-8") as f:
        archived = list(csv.DictReader(f))
    if [r["sample"] for r in archived] != pack["ids"]:
        raise ValueError("Test order changed")
    clean_pred = torch.tensor([int(r["clean_ddim"]) for r in archived])
    for name, column in (("raw","clean_raw"),("clean","clean_ddim"),("raw_pgd","pgd_raw"),
                         ("pgd","pgd_ddim"),("raw_aa","autoattack_raw"),("aa","autoattack_ddim")):
        result = original if name=="raw" else extract(net,pack[name],device)
        logits = result[-1]
        pred = logits.argmax(1)
        mismatch = sum(int(r[column])!=int(p) for r,p in zip(archived,pred))
        print(name,"correct",int((pred==y).sum()),"previous differences",mismatch,flush=True)
        if mismatch>3:
            raise ValueError("Unexpected disagreement with prior predictions")
        conf = torch.bincount(10*y+pred,minlength=100).reshape(10,10)
        for i in range(10):
            confusion.append(dict(route=name,actual=classes[i],**dict(zip(classes,conf[i].tolist()))))
        rows = [dict(sample=sid,route=name,label=int(y[i]),prediction=int(pred[i]),
                     margin=round(float(margin_value),6),bmp_minus_t72=round(float(logits[i,bmp]-logits[i,tank]),6))
                for i,(sid,margin_value) in enumerate(zip(pack["ids"],margin(logits,y)))]
        for i, h in enumerate(result):
            is_head = i==4
            score = h if is_head else unit(h) @ centers[i].T
            ref = original[i] if is_head else unit(original[i]) @ centers[i].T
            mg = margin(score,y)
            toward = score[:,bmp]-score[:,tank]
            delta = toward - (ref[:,bmp]-ref[:,tank])
            cosine = (unit(h)*unit(original[i])).sum(1)
            hit = score.argmax(1)==y
            if not is_head:
                for j,r in enumerate(rows):
                    r[f"L{i+1}_margin"] = round(float(mg[j]),6)
                    r[f"L{i+1}_bmp_minus_t72"] = round(float(toward[j]),6)
            for subset, wh in [("all",torch.ones_like(y,dtype=torch.bool)),
                               ("BMP2",y==bmp),("T72",y==tank),
                               ("BMP2_raw_correct",(y==bmp)&(base==y)),
                               ("BMP2_clean_to_T72",(y==bmp)&(base==y)&(clean_pred==tank))]:
                if not wh.any():
                    continue
                n = int(wh.sum())
                summary.append(dict(route=name,subset=subset,layer="head" if is_head else f"L{i+1}",n=n,
                                    accuracy=mean(hit[wh]*100),margin=mean(mg[wh]),
                                    cos_to_clean=mean(cosine[wh]),pred_t72=int((score[wh].argmax(1)==tank).sum()),
                                    bmp_minus_t72=mean(toward[wh]),delta_bmp_minus_t72=mean(delta[wh]),
                                    bmp_margin_decreased=int((delta[wh]<0).sum()),replay_diff=mismatch))
        per_image.extend(rows)
    write_rows(DOC/"feature_summary.csv",summary)
    write_rows(DOC/"feature_images.csv",per_image)
    write_rows(DOC/"confusions.csv",confusion)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
