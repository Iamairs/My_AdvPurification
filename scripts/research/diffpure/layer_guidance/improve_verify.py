"""Independent static verification of selected templates on SOC and external views."""
import numpy as np

from experiment import init, json_hash, save, source, write_rows
from improve_bank import DEST, OUT, restore_selected, t
from compare_templates import cases
from boundary_audit import verify_open
from template_verify import verify, check_data
from summarize_adaptive import matched


def main():
    init("cpu",.1)
    spec = source()
    banks, choice = restore_selected(spec)
    rows,summary,paired = [],[],[]
    for stage in ("test","vv","dep30","cv"):
        data,_ = cases(spec,stage)
        pixels = t.to_pixels(data["raw"],48)
        x = pixels.numpy()
        groups = {}
        for name in dict.fromkeys((choice,"original","assigned")):
            weights = banks[name]
            y,ids = data["y"],data["ids"]
            s,g,_ = t.integer_margins(pixels,y,weights,(8,))
            ref = [dict(sample=sid,label=int(y[i]),raw_clean=int(s[i].argmax()),margin8=int(g[8][i]))
                   for i,sid in enumerate(ids)]
            w = weights.long().numpy()
            result = verify(x,y.numpy(),ids,w,ref,stage,name)
            check_data(result,data["raw"],y,weights)
            for i,r in enumerate(result["rows"]):
                if r["status"]=="open" and verify_open(t.crop(data["raw"][i:i+1],48)[0].numpy(),
                                                       w,int(y[i]))["both_strict"]:
                    r["status"]="robust"
                rows.append(dict(stage=stage,name=name,sample=ids[i],label=int(y[i]),status=r["status"]))
            save(OUT/"verification"/stage/(name+".pt"),result,[name,stage,json_hash(ids)])
            status = np.array([r["status"] for r in result["rows"]])
            groups[name] = status=="robust"
            summary.append(dict(stage=stage,name=name,n=len(y),correct=int((s.argmax(1)==y).sum()),
                                certified=int(groups[name].sum()),open=int((status=="open").sum()),
                                failed=int((status=="error").sum())))
            print(summary[-1],flush=True)
        for ref in ("original","assigned"):
            paired.append(dict(stage=stage,method=choice,ref=ref,**matched(groups[choice],groups[ref])))
        write_rows(DEST/"verified.csv",summary)
        write_rows(DEST/"verification_images.csv",rows)
        write_rows(DEST/"verified_paired.csv",paired)


if __name__=="__main__":
    main()
