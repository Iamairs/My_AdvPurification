"""像素误差、原片配对、单图入口的独立小例子。"""
import numpy as np
from PIL import Image
import pytest
import torch

from scripts.research.local_reliability import coupling_report as analysis, purify, report


def test_fixed_noise_axes_and_cross_terms():
    x = torch.zeros(2, 1, 1, 2)
    y = x.clone()
    y[0, 0, 0, 0] = .5
    out = torch.tensor([.5, .25]).reshape(1, 1, 1, 2).expand_as(y)
    normal = torch.full_like(x, .25)
    part = analysis.mse_axes(out, normal, x, y)
    assert part["axis"][0] == pytest.approx(.5**2*255**2/2)
    assert part["off_axis"][0] == pytest.approx(.25**2*255**2/2)
    assert np.isnan(part["axis"][1]) and part["coefficient"][0] == 1
    row = analysis.record_row("method", "test", part)
    assert row["n_nonzero"] == 1 and row["n"] == 2
    assert row["clean_cost"]+row["response_cost"]+row["interaction"] == pytest.approx(row["total"])
    assert row["total_valid"] == pytest.approx(row["axis_valid"]+row["off_axis_valid"])


def test_symmetric_energy():
    x = torch.full((2, 1, 3, 4), .5)
    a, b = x+.25, x-.125
    s = analysis.symmetry(a, b, (a+b)*.5, x)
    assert s["odd_mse"][0] == pytest.approx((.1875*255)**2)
    np.testing.assert_allclose(s["both_mse"], s["even_mse"]+s["odd_mse"])


def test_id_pairing():
    strata = np.arange(10).repeat(2)
    weights = report.bootstrap(strata, repeats=512)
    np.testing.assert_allclose(weights.reshape(512, 10, 2).sum(2), .1)
    mat = np.zeros((3, len(strata)))
    a = {k: mat+np.asarray([[1.], [0.], [0.]]) for k in report.METRICS}
    b = {k: mat for k in report.METRICS}
    result = report.paired(a, b, weights)
    assert result["wins"] == 20 and result["losses"] == 0
    assert result["accuracy_lo"] == pytest.approx(1/3)
    assert result["accuracy_hi"] == pytest.approx(1/3)


def test_amplitude_roundtrip(tmp_path):
    data = np.arange(128*128, dtype=np.uint8).reshape(128, 128)
    png, npy = tmp_path/"input.png", tmp_path/"input.npy"
    Image.fromarray(data).save(png)
    np.save(npy, data[None].astype(np.float32)/255.)
    assert torch.equal(purify.read_input(png), purify.read_input(npy))
    assert purify.read_input(npy).shape == (1, 1, 128, 128)
    for bad in (data, data/1., np.full((128, 128), np.nan), np.zeros((3, 128, 128))):
        np.save(npy, bad)
        with pytest.raises(ValueError):
            purify.read_input(npy)
    Image.fromarray(data).convert("RGB").save(png)
    with pytest.raises(ValueError):
        purify.read_input(png)


def test_dark_selection_and_ties():
    from scripts.research.local_reliability import brightness
    x = torch.ones(2, 1, 128, 128)
    x[0, :, :64] = 0.
    x[1, :, 64:] = 0.
    low = brightness.mask(x)
    assert (low.flatten(1).sum(1) == int(.15*128**2)).all()
    assert not (x*low).count_nonzero()
    assert torch.equal(low[:1], brightness.mask(x[:1]))
    assert brightness.PLAN.high == 200 and brightness.PLAN.low == 100 and brightness.PLAN.jumps == 3
