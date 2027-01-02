"""Collect shared paths, without scoring the new comparison cohort."""

import sys
import cifar_texture_collect as c

DOC = c.PARENT / "refine"
SPECS = {
    "dev": (0, 101010, True),
    "new": (1000, 301010, True),
    "resample": (1000, 306010, True),
    "unguided": (1000, 301010, False),
    "oldfield": (0, 106010, True),
}


if __name__ == "__main__":
    c.torch.set_num_threads(3)
    c.seed_everything(301010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        c.run(c.ds.cp.only_device(), sys.argv[1:] or SPECS, specs=SPECS)
