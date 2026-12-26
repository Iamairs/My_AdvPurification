"""Only after a continuous output is frozen, export the nearest admissible 8-bit image."""
import argparse

import torch

import freeze
import frozen
import panels
import study as s
from advpur.research.diffpure.shared_restore import gray_export


GROUP = "bounded_png"
METHODS = {"png_integrated": "integrated", "png_recognition": "recognition"}


def project(observed, pixels):
    outputs, stats = {}, {}
    for key, name in METHODS.items():
        z = pixels[name]
        if (z-observed).abs().max() > 8/255+2e-6:
            raise ValueError("Invalid source displacement")
        codes = gray_export.bounded_uint8(observed, z)
        image = codes.float()/255
        direct = (255*z).round().byte()
        if (int((codes.int()-direct.int()).abs().max()) > 1
                or float((codes.double()-255*observed.double()).abs().max()) > 8.0001):
            raise ValueError("Incorrect bounded export")
        outputs[key] = image
        stats[key] = (codes != direct).flatten(1).sum(1)
    return outputs, stats


@torch.no_grad()
def main(device):
    settings = s.setup(device)
    plan = freeze.read(freeze.ROOT/"primary.json")
    if plan != freeze.primary(plan["source"]):
        raise ValueError("Registered comparison changed")
    entry = next(v for v in plan["models"] if v["group"] == "selected")
    meta = frozen.metadata(entry["group"])
    if meta["model"]["entry"] != entry or not set(METHODS.values()).issubset(meta["methods"]):
        raise ValueError("Invalid source images")
    cfg = dict(source=s.json_hash(meta), plan=s.json_hash(plan), methods=METHODS,
               scope="posthoc_export_only", tolerance_gray=.0001)
    info, data, _ = frozen.initialize(GROUP, settings, METHODS, panels.VIEWS, cfg,
                                     s.signatures(__file__, gray_export.__file__), device)
    rows = []
    for rt in panels.VIEWS:
        counts = {k: [] for k in METHODS}
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            source = frozen.batch(meta, rt, j)
            if source["ids"] != data["ids"][sl]:
                raise ValueError("Unpaired source")
            x = data["views"][rt][sl]
            images, stats = project(x, source["pixels"])
            if not s.valid(*frozen.file(info, rt, j)):
                frozen.save(info, rt, j, source["ids"], images)
            else:
                saved = frozen.batch(info, rt, j)
                torch.testing.assert_close(saved["pixels"], images, atol=0, rtol=0)
            for k, values in stats.items():
                counts[k].extend(values.tolist())
        for k, records in counts.items():
            rows.append(dict(route=rt, method=k, n=len(records), changed=sum(v > 0 for v in records),
                             pixels=sum(records), fraction=sum(records)/len(records)/128**2))
        print(rt, rows[-2]["changed"], rows[-1]["changed"], flush=True)
    frozen.finish(info, data)
    s.write_rows(frozen.DEST/GROUP/"changes.csv", rows)
    record = dict(tag=GROUP, primary=s.json_hash(plan), panel=plan["panel"], groups=["foundation", "selected", GROUP],
                  comparisons=[[k, v] for k, v in METHODS.items()], scope=cfg["scope"], methods=METHODS)
    freeze.exact(freeze.ROOT/(GROUP+".json"), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    main(p.parse_args().device)
