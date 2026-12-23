"""Affine shallow-to-deep bridge with a checkable bound on the predicted deep readout."""
import torch
from torch.nn import functional as F

from experiment import (DOC, ROOT, atomic_json, classifier, dev_data, encode, evaluation,
                        file_hash, init, json_hash, save, source, write_rows)
from advpur.research.diffpure.aspect_discrimination.templates import crop

EPS = 8/255
SIZE = 48
GUARD = 1e-5


def affine_margin(scores, weight, labels):
    # Rows of weight are raw-pixel coefficients of the ten logits.
    penalty = EPS*torch.cdist(weight, weight, p=1)
    intervals = scores.gather(1,labels[:,None])-scores-penalty[labels]
    return intervals.masked_fill(F.one_hot(labels,len(weight)).bool(),torch.inf).amin(1)


def fit(x, deep, y, fc, reset=False):
    # Center every chip and compose centering into the raw-pixel weights.
    x = x.double()
    x = x-x.mean(1,keepdim=True)
    mean, bias = x.mean(0), deep.double().mean(0)
    a = x-mean
    beta = torch.linalg.solve(a.T@a + 5*torch.eye(x.shape[1],dtype=x.dtype),a.T@(deep.double()-bias))
    beta = beta-beta.mean(0)
    intercept = bias-mean@beta
    w = fc.weight.detach().double()
    b = fc.bias.detach().double()
    raw = (beta,intercept)
    logits_weight, logits_bias = w@beta.T,w@intercept+b
    # Change only the component visible through the original head.
    delta = (-logits_weight if reset else torch.zeros_like(logits_weight)).requires_grad_()
    shift = (-logits_bias if reset else torch.zeros_like(logits_bias)).requires_grad_()
    opt = torch.optim.Adam([delta,shift],lr=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,300,eta_min=.00003)
    for _ in range(300):
        out = logits_weight+delta
        out = out-out.mean(1,keepdim=True)
        s = x@out.T+logits_bias+shift
        worst = s+EPS*torch.cdist(out,out,p=1)[y]
        loss = .5*F.cross_entropy(s,y)+.5*F.cross_entropy(worst,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    inv = torch.linalg.pinv(w)
    change = delta.detach()-delta.detach().mean(1,keepdim=True)
    corrected = beta+change.T@inv.T,intercept+inv@shift.detach()
    return dict(ridge=raw,margin=corrected)


def main():
    init("cpu",.1)
    spec = source()
    net = classifier(spec,"cpu")
    train = dev_data(spec,"train")
    fc = net.backbone.fc
    x = crop(train["raw"],SIZE)
    target = torch.cat([encode(net,v)[0][-1] for v in train["raw"].split(32)])
    maps = fit(x,target,train["y"],fc)
    maps["reset"] = fit(x,target,train["y"],fc,reset=True)["margin"]
    meta = dict(source=json_hash(spec),train=json_hash(train["ids"]),size=SIZE,epsilon=EPS,
                ridge=5,optimizer="Adam",steps=300,lr=.003,minimum=.00003,guard=GUARD)
    meta["variants"] = ["ridge","margin","reset"]
    save(ROOT/"linear_v2.pt",maps,[json_hash(meta)])
    data = evaluation(spec)
    y = data["y"]
    results, rows = [],[]
    for name,(beta,bias) in maps.items():
        w = fc.weight.double()@beta.T
        b = fc.weight.double()@bias+fc.bias.double()
        for key in ("raw","raw_pgd","raw_aa"):
            x = crop(data[key],SIZE).double()
            deep = x@beta+bias
            scores = x@w.T+b
            torch.testing.assert_close(scores,F.linear(deep,fc.weight.double(),fc.bias.double()),
                                       rtol=1e-9,atol=1e-9)
            pred = scores.argmax(1)
            margin = affine_margin(scores,w,pred)
            stable = margin>GUARD
            if key=="raw":
                safe = stable & (pred==y)
                clean_pred = pred
            elif (pred[safe]!=y[safe]).any() or (pred[stable]!=clean_pred[stable]).any():
                raise ValueError("Bound violation")
            rec = dict(method=name,route=key,n=len(y),correct=int((pred==y).sum()),
                       stable=int(stable.sum()),stable_correct=int((stable & (pred==y)).sum()))
            results.append(rec)
            print(rec,flush=True)
            for i,sid in enumerate(data["ids"]):
                rows.append(dict(method=name,route=key,sample=sid,label=int(y[i]),
                                 prediction=int(pred[i]),margin=float(margin[i])))
    write_rows(DOC/"linear.csv",results)
    write_rows(DOC/"linear_predictions.csv",rows)
    atomic_json(DOC/"linear_protocol.json",dict(**meta,hash=file_hash(ROOT/"linear_v2.pt")))


if __name__=="__main__":
    main()
