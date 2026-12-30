"""Prespecified-after-observation falsification tests on the exact same 200 chips."""
from __future__ import annotations

from collections import defaultdict
import time

import torch

from .....common.artifacts import atomic_json, json_hash
from .. import first_geometry as fg, inference, sampled
from ..resources import read_json, tensor_digest
from . import analysis as an, diagnostics as d, engine as e, probes as pr, protocol as p, response as r

LOWER=tuple(a.replace("_8_","_4_") for a in p.ATTACKS[:3])
LEVELS={"q0":0,"q60":60,"first":100,"q140":140,"ddim01":180}
DESCRIPTORS=("raw","weak","train_zero","first","ddim01","matched100","matched140","q140")
EXTRA=tuple(k for k in LEVELS if k!="first")
FACTOR={100:("matched100","over100","weak","first"),
        140:("matched140","over140","weak140","q140")}
ADDED=("over100","over140","matched140","weak140")
V1="d84167490b108f7f9a87471c1d8fc149ab617f44b266a3da0511ebaa10309193"


def subtract_pair(y,eps,lower,upper):
    if not 0<lower<upper or y.shape!=eps.shape:
        raise ValueError("Expect two ordered subtraction coefficients on one observation")
    return y-lower*eps,y-upper*eps


def crossed_conditions(observer,x,z,q,*,matched=True):
    """Factorial order is (e=q,s=q), (e=q,s=180), (e=180,s=q), (e=180,s=180)."""
    if q not in FACTOR:
        raise ValueError("Unknown actual noise")
    proc=observer.pur.process
    low=fg.sigma(proc,q)
    y=x+low*z
    level=q if matched else 180
    sigma=fg.sigma(proc,level)
    t=torch.full((len(x),),level-1,device=x.device,dtype=torch.long)
    state=proc.q_sample(2*x-1,t,noise=z*(low/sigma))
    memo={}
    def record(*args,**kw):
        out=observer.pur.noise_model(*args,**kw)
        memo["eps"]=out[:,:1]
        return out
    def capture(pred):
        memo["pre"]=(pred+1)*.5
        return pred
    proc.p_mean_variance(record,state,t,clip_denoised=True,denoised_fn=capture)
    weak,strong=subtract_pair(y,memo["eps"],low,observer.high)
    torch.testing.assert_close(memo["pre"],weak if matched else strong,atol=1.e-6,rtol=0)
    # Preserve the project's native x0 calculation whenever the coefficient matches e.
    return (memo["pre"],strong) if matched else (weak,memo["pre"])


def lower(bundle,key,route):
    if route not in LOWER:
        raise ValueError("Unexpected archive group")
    x,archived,meta=sampled.fetch(bundle["archive"],bundle["test"],key,
                                  bundle["identity"]["readers"][key],route)
    spec=meta["attack"]
    if (spec["name"]!=route.split("_")[0] or spec["norm"]!="Linf" or abs(spec["epsilon"]-4/255)>1.e-8
            or (route==LOWER[0] and (spec["steps"]!=20 or not spec["random_start"]))):
        raise ValueError("Unexpected lower-budget route")
    return x,archived,dict(**meta,inputs=tensor_digest([x]),archived=tensor_digest([archived]))


def inspect(bundle):
    results={}
    for key in p.READERS:
        for attack in LOWER:
            _,_,results[key+"/"+attack]=lower(bundle,key,attack)
    return results


def render(observer,full=True):
    base=observer.render(tuple(k for k in r.PRIMARY if not full or k!="matched100"),save=True)
    def batch(s,x,z):
        images,cache=base(s,x,z)
        pre=cache["pre"]
        y=x+observer.low*z
        aux=dict(first=pre,train_zero=torch.lerp(y,pre,observer.zero/observer.high),y=y)
        if full:
            aux["weak"]=y-observer.low*cache["eps"]
            for q in FACTOR:
                a,b,c,h=FACTOR[q]
                aux[a],aux[b]=crossed_conditions(observer,x,z,q)
                if q==140:
                    aux[c],aux[h]=crossed_conditions(observer,x,z,q,matched=False)
            for stage in ("q0","q60","ddim01"):
                aux[stage]=d.clean_estimate(observer.pur,x,z,LEVELS[stage])
            images.update({name:aux[name].clamp(0,1) for name in ("matched100",*EXTRA,*ADDED)})
            images={name:images[name] for name in (*r.PRIMARY,*EXTRA,*ADDED)}
        return images,aux
    return batch


def approximate(networks,record,filt,device):
    noisy=record["aux"]["y"]
    images=filt.predict(noisy)
    def render_filter(s,x,z):
        return {k:v[s].to(device).clamp(0,1) for k,v in images.items()},{}
    surrogate=e.collect(networks,noisy,torch.zeros_like(noisy),render_filter,device)
    record["stages"].extend(surrogate["stages"])
    for k in ("features","logits"):
        record[k].update(surrogate[k])
    return {name:float((v-record["aux"]["first"]).double().square().mean().sqrt()*255)
            for name,v in images.items()}


def substitutions(net,key,delta,clean,data,bank,filt,observer,device,y):
    """Also test if a fixed learned linear response can replace the nonlinear paired change."""
    filtered=filt.change(delta)
    stack={}
    for stage,frac in (("first",1.),("train_zero",observer.zero/observer.high)):
        clean_pre=clean["aux"][stage]
        other_pre=data["aux"][stage]
        view=d.substitute(delta,clean_pre,other_pre,torch.lerp(delta,filtered,frac))
        stack.update({(stage,k):v for k,v in view.items()})
    def batch(s,x,z):
        return {name:image[s].to(device) for name,image in stack.items()},{}
    variants=e.collect({key:net},delta,torch.zeros_like(delta),batch,device)
    predictions={}
    for (stage,control),image in stack.items():
        logits=pr.scores(variants["features"][(stage,control),key],bank[stage,key])
        predictions.setdefault(stage,{})[control]=pr.encode(logits.argmax(1))
    return predictions


def classify(key,data,clean,bank,y,previous=None):
    tables,decision=[],{}
    for stage in data["stages"]:
        pair=stage,key
        model=bank[pair]
        feat=data["features"][pair]
        actual=data["logits"][pair].argmax(1)
        probe=pr.scores(feat,model).argmax(1)
        anchor=pr.scores(clean["features"][pair],model).argmax(1)
        if previous is not None and stage in previous["stages"]:
            for kind,pred in (("probe",probe),("original",actual)):
                if not torch.equal(pred,an.pred(previous,stage,key,kind)):
                    raise ValueError(f"Changed {key}/{stage}/{kind} in supplemental controls")
        decision[stage]=pr.encode(probe)
        geom=pr.movement(clean["features"][pair],feat,model,y)
        tables.append(dict(stage=stage,n=len(y),clean_original=int((clean["logits"][pair].argmax(1)==y).sum()),
                           clean=int((anchor==y).sum()),original=int((actual==y).sum()),
                           probe=int((probe==y).sum()),crossed=int((geom["crossed"]).sum()),
                           changed=int((anchor!=probe).sum()),relative=an.mean(geom["relative"])))
    return tables,decision


def scale_check(key,attack,data,clean,bank,y,observed):
    for tag in (*r.PRIMARY,"ddim01"):
        pair=(tag,key)
        if pair not in data["features"]:
            continue
        calibration=bank[pair]
        for name,head in calibration["heads"].items():
            a=fg.scores(head,clean["features"][pair])
            b=fg.scores(head,data["features"][pair])
            if name=="channel" and pr.encode(b.argmax(1))!=observed[tag]:
                raise ValueError("Alternate dual implementation disagrees")
            gap=pr.margins(b,y).amin(1).abs()
            yield dict(source=key,attack=attack,stage=tag,scaling=name,n=len(y),
                       width=calibration["width"],rare=calibration["rare"],typical=calibration["typical"],
                       clean=fg.count(a,y),probe=fg.count(b,y),gap_max=float(gap.max()),
                       gap_median=float(gap.median()),gap_p95=float(gap.quantile(.95)))


def projection(delta,normal,data):
    length=r.norm(delta)
    good=length>0
    stable=length>.001
    rows,bands=[],[]
    for stage in (*LEVELS,"train_zero","weak","matched100",*ADDED):
        change=data["aux"][stage]-normal["aux"][stage]
        gain,ratio=r.projection(delta,change)
        rows.append(dict(stage=stage,n=int(good.sum()),gain=an.mean(gain[good]),
                         negative=int((gain[good]<0).sum()),ratio=an.mean(ratio[good]),
                         stable_n=int(stable.sum()),stable_gain=an.mean(gain[stable]),
                         stable_negative=int((gain[stable]<0).sum()),
                         stable_ratio=an.mean(ratio[stable])))
        bands.extend(dict(stage=stage,**row) for row in d.spectral(delta,change))
    return rows,bands


def extra_intervals(study,decisions):
    table=[]
    for tag in ("q0","q60","q140","ddim01","affine","stationary"):
        pairs={route:(pr.decode(pred["read"][tag])==study.labels,pr.decode(pred["read"]["first"])==study.labels)
               for route,pred in decisions.items() if route[1] not in LOWER}
        table.extend(study.compare(tag+"_to_first",pairs))
    for a,b,c,h in FACTOR.values():
        for tag,other in ((a,b),(a,c),(c,h),(b,h),(a,h)):
            pairs={route:(pr.decode(v["read"][tag])==study.labels,pr.decode(v["read"][other])==study.labels)
                   for route,v in decisions.items() if route[1] not in LOWER}
            table.extend(study.compare(tag+"_to_"+other,pairs))
    for tag in ("train_zero","first"):
        pairs={route:(pr.decode(v["read"][tag])==study.labels,pr.decode(v["read"]["q140"])==study.labels)
               for route,v in decisions.items() if route[1] not in LOWER}
        table.extend(study.compare(tag+"_to_q140",pairs))
    for stage in ("first","train_zero"):
        for start,end in (("freeze","actual"),("linear","actual"),("equal_positive","equal_real"),
                          ("equal_negative","equal_real"),("swap_different","actual")):
            pairs={}
            for route,record in decisions.items():
                if route[1] in LOWER:
                    continue
                data=dict(**record["controls"][stage],actual=record["read"][stage])
                pairs[route]=(pr.decode(data[start])==study.labels,pr.decode(data[end])==study.labels)
            table.extend(study.compare(stage+"_"+start+"_to_"+end,pairs))
    return table


@torch.no_grad()
def run(bundle,device,policy):
    start=time.monotonic()
    study=an.Study(bundle["cfg"])
    prior=study.items["first"]
    y=study.labels
    train,test=bundle["train"],bundle["test"]
    lower_info=inspect(bundle)
    shared,net=inference.load_trained("shared",device)
    readers=e.readers(bundle,net,device)
    obs=r.Observation(shared.purifier,bundle["identity"]["train"]["training_gain"],train.clean,device)
    z={"test":p.field(test.clean,p.TEST_SEED,device),"train":p.field(train.clean,fg.TRAIN_SEED,device)}
    stamp=e.stamp(bundle,"extension",policy,device,z,__file__,d.__file__,r.__file__,an.__file__,
                  levels=LEVELS,lower=lower_info,factor={str(k):list(v) for k,v in FACTOR.items()})
    for k,v in stamp["fields"].items():
        if v!=study.index["first"]["stamp"]["fields"][k]:
            raise ValueError("Unexpected noise field")
    print("verified all 12 lower-budget conditions",flush=True)
    train_data=e.collect(readers,train.clean,z["train"],render(obs),device)
    filt=d.Approximation.fit(train_data["aux"]["y"],train_data["aux"]["first"])
    train_error=approximate(readers,train_data,filt,device)
    bank=e.models(train_data,train.labels)
    scales={pair:d.scale_models(v,train.labels) for pair,v in train_data["features"].items()
            if pair[0] in (*r.PRIMARY,"ddim01")}
    del train_data
    clean=e.collect(readers,test.clean,z["test"],render(obs),device)
    clean_error=approximate(readers,clean,filt,device)
    details=dict(scalar=float(filt.scalar),frequency=tensor_digest([filt.frequency]),
                 mean_y=float(filt.mean_x),mean_pre=float(filt.mean_y),
                 train_error_255=train_error,clean_error_255=clean_error)
    print("stationary estimate",details,flush=True)
    saved=p.folder(bundle["cfg"])/"extension_factorial"
    results=defaultdict(list)
    all_predictions={}
    for key,reader in readers.items():
        info=e.filename(saved,key,"summary")
        if not info.with_suffix(".json").exists():
            local=defaultdict(list)
            predictions={}
            _,clean_decision=classify(key,clean,clean,bank,y,prior[an.CLEAN])
            features={name:{"clean":clean["features"][name,key]} for name in DESCRIPTORS}
            for attack in (*p.ATTACKS,*LOWER):
                instant=time.monotonic()
                route=key,attack
                if attack in LOWER:
                    x,display,meta=lower(bundle,key,attack)
                    if meta!=lower_info[key+"/"+attack]:
                        raise ValueError("Changed lower-budget example")
                else:
                    x,display=p.examples(bundle,key,attack)
                data=e.collect({key:reader},x,z["test"],render(obs,attack not in LOWER),device)
                if attack not in LOWER:
                    approximate({key:reader},data,filt,device)
                part,decisions=classify(key,data,clean,bank,y,prior.get(route))
                local["scales"].extend(scale_check(key,attack,data,clean,scales,y,decisions))
                for row in part:
                    local["supplement"].append(dict(source=key,attack=attack,**row))
                predictions[attack]=dict(read=decisions,archive=pr.encode(display))
                for name in DESCRIPTORS:
                    if name in data["stages"]:
                        features[name][attack]=data["features"][name,key]
                if attack not in LOWER:
                    delta=x-test.clean
                    change,bands=projection(delta,clean,data)
                    for name,rows in (("noise_levels",change),("spectrum",bands)):
                        local[name].extend(dict(source=key,attack=attack,**entry) for entry in rows)
                    controls=substitutions(reader,key,delta,clean,data,bank,filt,obs,device,y)
                    predictions[attack]["controls"]=controls
                    for tag,items in controls.items():
                        counts={k:int((pr.decode(v)==y).sum()) for k,v in items.items()}
                        local["substitutions"].append(dict(source=key,attack=attack,stage=tag,
                            actual=int((pr.decode(decisions[tag])==y).sum()),**counts,
                            donor=int((pr.decode(items["swap_different"])==y.roll(1)).sum())))
                    base=prior[route]["extra"]["interventions"]["pred"]["pixel_frozen"]
                    if controls["first"]["freeze"]!=pr.encode(base):
                        raise ValueError("Pre-registered freeze was not reproduced")
                print(key,attack,[row["probe"] for row in part],round(time.monotonic()-instant,1),"s",flush=True)
                del data
            for name,clouds in features.items():
                for row in d.alignment(clouds,y):
                    local["alignment"].append(dict(source=key,stage=name,**row))
            out=dict(tables=dict(local),predictions=predictions,clean=clean_decision)
            e.persist(info,stamp,out)
            del features
        cache=e.restore(info,stamp)
        for name,rows in cache["tables"].items():
            results[name].extend(rows)
        all_predictions.update({(key,a):block for a,block in cache["predictions"].items()})
    results["supplement_intervals"]=extra_intervals(study,all_predictions)
    values={k+"/"+a:v for (k,a),v in all_predictions.items()}
    replay={route:dict(**{k:v for k,v in entry.items() if k!="read"},
                       read={k:v for k,v in entry["read"].items() if k not in ADDED})
            for route,entry in values.items()}
    if json_hash(replay)!=V1:
        raise ValueError("Original supplemental decisions changed")
    hashes={name:an.save(name,rows) for name,rows in results.items()}
    atomic_json(p.TABLES/"supplement_predictions.json",values)
    atomic_json(p.TABLES/"supplement.json",dict(stamp=stamp,linear=details,tables=hashes,
                prediction_hash=json_hash(values),prior_replay=V1,post_hoc=True))
    print("supplement completed",round(time.monotonic()-start,1),"s",flush=True)
