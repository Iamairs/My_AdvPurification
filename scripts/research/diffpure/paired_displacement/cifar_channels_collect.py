"""Additional independent images for the frozen intensity/colour comparison."""

import sys
import cifar_align_collect as align

c = align.c
DOC = align.DOC.parent / "channels"
SPECS = {
    "dev": align.SPECS["dev"],
    "oldfield": align.SPECS["oldfield"],
    "colour": (1400, 501010, True),
    "colour_repeat": (1400, 506010, True),
}

if __name__ == "__main__":
    c.torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        c.run(c.ds.cp.only_device(), sys.argv[1:] or SPECS, specs=SPECS)
