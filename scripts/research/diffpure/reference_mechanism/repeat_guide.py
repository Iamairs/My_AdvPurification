"""Audit repeated exact calls, old pilot records and callback equivalence on one fixed input."""
import os
import sys
import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, ro, write_rows
import transfer as tf
from full_images import BS, historical, observations, noise_like, sched, sp
from advpur.research.diffpure.reference_mechanism import conditioned


@torch.no_grad()
def main(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    spec = begin(device, .12)
    training = fetch(spec, "train", "clean")
    data, first = observations(spec, "test")
    net, _, group, _ = tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    reference = ro.FirstStepReference(training["stats"][:, 1], training["deep"][:, 0]).eval().to(device)
    ids = data["ids"][:BS]
    _, prior = historical()
    x = data["raw"][:BS].to(device)
    noise = noise_like(data["raw"][:BS], device, 772).to(device)
    z = data["clean"][:BS].to(device)
    archive = json_hash(read(tf.DEST/"protocol.json"))
    transfer = tf.inputs(group, 0)
    old_x = transfer["views"]["clean"]["x"].to(device)
    old_noise = torch.randn(old_x.shape, device=device, generator=torch.Generator(device=device).manual_seed(9417))
    old_target = load(tf.ROOT/"base/0000.pt", [archive, "base", 0])["targets"]["clean"][0].to(device)
    old_output = load(tf.ROOT/"late/0000.pt", [archive, "late", 0])["images"]["clean"].to(device)
    output = []
    def compare(stage, method, base, test):
        delta = (test-base).abs().flatten(1)*255
        row = dict(stage=stage, comparison=method, n=len(x), gray_max=float(delta.max()),
                   gray_rms=float(delta.square().mean().sqrt()),
                   changed=int((net(test).argmax(1) != net(base).argmax(1)).sum()))
        output.append(row)
        print(row, flush=True)
    for stage in ("default", "deterministic"):
        torch.use_deterministic_algorithms(stage == "deterministic")
        base = sched.guided(pur, net, reference, x, noise, "B0")[0]
        compare(stage, "ddim_vs_cache", z, base)
        for tag, code in (("late", "B3"), ("ramp", "B5")):
            a, target, _ = sched.guided(pur, net, reference, x, noise, code)
            b, t1, _ = sched.guided(pur, net, reference, x, noise, code)
            torch.testing.assert_close(target, t1, atol=0, rtol=0)
            torch.testing.assert_close(target, reference.from_stats(first["clean"][:BS].to(device), net.backbone.fc)[0],
                                       rtol=1e-5, atol=1e-5)
            compare(stage, tag+"_repeat", a, b)
            reimplementation = conditioned.guide_from_reference(pur, net, x, noise, target, code)
            compare(stage, tag+"_fixed_callback", a, reimplementation)
            old = [prior[tag, sid, "clean"] for sid in ids]
            actual = sp.size(a-z)
            expected = actual.new_tensor([float(r["rms"]) for r in old])
            print(tag, "pilot rms delta", float((actual-expected).abs().max()), "pilot prediction changes",
                  sum(v != int(r["pred"]) for v, r in zip(net(a).argmax(1).tolist(), old)), flush=True)
        a = conditioned.guide_from_reference(pur, net, old_x, old_noise, old_target)
        b = conditioned.guide_from_reference(pur, net, old_x, old_noise, old_target)
        compare(stage, "transfer_repeat", a, b)
        compare(stage, "transfer_old", old_output, a)
    write_rows(DOC/"repeat_guide.csv", output)


if __name__ == "__main__":
    main(sys.argv[1])
