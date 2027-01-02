"""Fixed additional cohort for the local fidelity experiment."""

import sys
import cifar_refine_collect as first

c = first.c
DOC = first.DOC / "align"
SPECS = {
    "dev": first.SPECS["dev"],
    "oldfield": first.SPECS["oldfield"],
    "audit": (1200, 401010, True),
    "audit_repeat": (1200, 406010, True),
}

if __name__ == "__main__":
    c.torch.set_num_threads(3)
    c.seed_everything(401010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        c.run(c.ds.cp.only_device(), sys.argv[1:] or SPECS, specs=SPECS)
