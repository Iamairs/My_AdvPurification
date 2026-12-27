"""Synthetic checks of paired evaluation, never a claim about a trained defense."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[3]/"scripts/research/diffpure/semantic_reverse"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import bridge_direction as geometry
    import bridge_tables as tables


def test_strict_success_requires_change_clean_hit_recovery_feature_and_all_five():
    y = np.zeros(7)
    clean = {r: np.array([0, 0, 1, 0, 0, 0, 0]) for r in tables.READERS}
    observed = {r: np.array([1, 1, 1, 0, 1, 1, 1]) for r in tables.READERS}
    observed["changed"] = np.array([1, 0, 1, 1, 1, 1, 1])
    out = {r: np.array([0, 0, 0, 0, 1, 0, 0]) for r in tables.READERS}
    for r in tables.READERS:
        observed[r+"_cos"] = np.zeros(7)
        out[r+"_cos"] = np.array([1, 1, 1, 1, 1, 0, 1])
    for key in tables.pilot.KEYS:
        observed[key] = np.full(7, .5)
        out[key] = np.full(7, .8 if key == "ssim" else .4)
    out["dark_rmse"][-1] = .5
    results = tables.measures(y, clean, observed, out)
    np.testing.assert_array_equal(results["other"]["strict"], [1, 0, 0, 0, 0, 0, 0])
    assert results["other"]["damaged"].sum() == 4
    assert results["other"]["repaired_five"].sum() == 2
    assert results["ext2_strict"].sum() == 1
    out["mob"][0] = 1
    results = tables.measures(y, clean, observed, out)
    assert results["ext2_strict"].sum() == 0
    assert results["any2_strict"].sum() == 1


def test_move_shortens_per_chip_and_retains_direction():
    x = torch.zeros(2, 1, 7, 7)
    end = torch.stack([torch.ones_like(x[0]), torch.full_like(x[1], .75)])
    sizes = torch.tensor([25.5, 76.5])
    z = geometry.toward(x, end, sizes)
    torch.testing.assert_close(z[0], torch.full_like(z[0], .1))
    torch.testing.assert_close(z[1], torch.full_like(z[1], .3))
    with pytest.raises(ValueError):
        geometry.toward(x, end, sizes*3)


def test_same_noise_decomposition_keeps_interaction_and_zeros():
    clean = torch.full((2, 1, 7, 7), .5)
    delta = torch.zeros_like(clean)
    delta[0] = .02
    clean_result = clean-.01
    z = clean_result+.4*delta
    result = geometry.scoring.decompose(z, clean_result, clean, clean+delta)
    torch.testing.assert_close(result["projection"], torch.tensor([.4, 0.], dtype=torch.double), atol=1e-6, rtol=0)
    torch.testing.assert_close(result["h_perp"], torch.zeros_like(result["h_perp"]))
    assert result["interaction"][0] < 0
    torch.testing.assert_close(result["b2"]+result["h2"]+result["interaction"], geometry.rms(z.double()-clean)**2)


def test_paired_rows_reject_reordered_or_repeated_cases():
    records = [dict(route="pgd", sample=f"val/{i}", label="2", rmse="1") for i in [1, 0]]
    with pytest.raises(ValueError):
        tables.group(records, ("route",), ["val/0", "val/1"], np.array([2, 2]))
