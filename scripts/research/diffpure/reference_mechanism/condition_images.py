"""Only replace the clean reference. DDIM initial noise, schedule, classifier and strength stay fixed."""
import sys
import time

import torch

from common import DOC, OUT, begin, json_hash, load, paths, read, read_csv, save, sha, tr, valid, write_rows
import export_reference as ex
import transfer as tf
from advpur.research.diffpure.reference_mechanism import conditioned

ROOT = OUT/"condition_images"
NAMES = ("krr_123", "mlp_4_2501")


@torch.no_grad()
def main(device):
    spec = begin(device, .10)
    net, mobile, group, prior = tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    old = read(tf.DEST/"protocol.json")
    assert old["data"] == json_hash(group) and old["script"] == sha(tf.__file__)
    assert old["edit"] == sha(tf.layer_guidance.__file__) and old["schedule"] == sha(tf.sched.__file__)
    assert old["metric"] == sha(tf.im.__file__)
    meta = dict(parent=json_hash(old), code=sha(conditioned.__file__), script=sha(__file__), device=device,
                references={k: json_hash(read(DOC/f"export_{k}.json")) for k in NAMES}, actual=100,
                condition=180, schedule="B3", torch=str(torch.__version__), noise="shared_9417")
    paths.write_once(DOC/"condition_images.json", meta)
    start, output = time.monotonic(), []
    for name in NAMES:
        reader = ex.restore(spec, name).to(device)
        method = conditioned.FirstObservation(pur, net, reader).eval()
        for j in range(0, 200, 10):
            path, key = ROOT/name/f"{j:04d}.pt", [json_hash(meta), name, j]
            if not valid(path, key):
                data = tf.inputs(group, j)
                clean = data["views"]["clean"]["x"].to(device)
                teacher = tr.responses(net, clean)[1]
                noise = torch.randn(clean.shape, device=device,
                                    generator=torch.Generator(device=device).manual_seed(group["noise"]+100*j))
                if j == 0:
                    old_pack = load(tf.ROOT/"base"/f"{j:04d}.pt", [meta["parent"], "base", j])
                    previous = load(tf.ROOT/"late"/f"{j:04d}.pt", [meta["parent"], "late", j])
                block, images = [], {}
                for rt in tf.ROUTES:
                    x = data["views"][rt]["x"].to(device)
                    z = data["views"][rt]["z"].to(device)
                    if j == 0:
                        first = old_pack["targets"][rt][0].to(device)
                        original = conditioned.guide_from_reference(pur, net, x, noise, first)
                        torch.testing.assert_close(original.cpu(), previous["images"][rt], rtol=0, atol=0)
                    target = method.reference(x, noise)
                    result = conditioned.guide_from_reference(pur, net, x, noise, target)
                    if j == 0:
                        torch.testing.assert_close(result, method.purify(x, noise), rtol=0, atol=0)
                    images[rt] = result.cpu()
                    block.extend(tf.rows(net, mobile, data, rt, name, result, [target], clean, z, teacher, prior))
                save(path, dict(rows=block, images=images), key)
                if j % 50 == 0:
                    print(name, j+10, round(time.monotonic()-start, 1), flush=True)
            output.extend(load(path, key)["rows"])
        print(name, [sum(r["label"] == r["resnet"] for r in output if r["method"] == name and r["route"] == rt)
                     for rt in tf.ROUTES], flush=True)
    write_rows(DOC/"condition_images_items.csv", output)


if __name__ == "__main__":
    main(sys.argv[1])
