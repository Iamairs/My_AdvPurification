"""Evaluate the same paired measures on fixed archived images while limiting GPU synchronization."""
import torch
from torch.nn import functional as F

import study as s
import replay
from advpur.research.diffpure.shared_restore import structure

im = structure.im


class FixedMeasures:
    def __init__(self, device):
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device)
        self.filters = torch.stack([sx, sx.T])[:, None]
        self.runner = replay.ExactReplay(self.tensor_only, s.BS)
        self.checked = set()

    def tensor_only(self, image, clean, observed, support, dark):
        err = image-clean
        p, q = im.bright(image), im.bright(clean)
        contrast = structure.mean_map(err, 5)-structure.mean_map(err, 17)
        near = F.max_pool2d(support.float(), 11, stride=1, padding=5).bool()
        edges, target = [F.conv2d(x, self.filters).flatten(1) for x in (image, clean)]
        return dict(rmse=structure.spread(err), ssim=im.structural_similarity(image, clean),
                    bright_iou=(p & q).sum(1)/(p | q).sum(1), edge_cos=F.cosine_similarity(edges, target),
                    stable_rmse=structure.masked_rms(err, support), dark_rmse=structure.masked_rms(err, dark),
                    contrast_rmse=structure.masked_rms(contrast, near),
                    low_rmse=structure.spread(structure.mean_map(err, 9)),
                    detail_rmse=structure.spread(err-structure.mean_map(err, 5)),
                    displacement=structure.spread(image-observed))

    def __call__(self, *args):
        result = self.runner(*args)
        if len(args[0]) not in self.checked:
            torch.testing.assert_close(result, structure.evaluate(*args), rtol=0, atol=0)
            self.checked.add(len(args[0]))
        return result


def pack(metrics):
    if any(v.ndim != 1 for v in metrics.values()):
        raise ValueError("Expected scalar metrics on each sample")
    # All floating measurements are float32. Class indices and gallery ranks
    # are exactly representable at these cohort sizes.
    return torch.stack(list(metrics.values()))


def columns(stats, packed, decimals=7):
    if not torch.isfinite(packed).all() or len(stats) != len(packed):
        raise ValueError("Incomplete or nonfinite measurements")
    result = {}
    for (name, original), values in zip(stats.items(), packed.tolist()):
        if original.is_floating_point():
            result[name] = [round(v, decimals) for v in values]
        else:
            if any(int(v) != v for v in values):
                raise ValueError("Integer not preserved")
            result[name] = [int(v) for v in values]
    return result
