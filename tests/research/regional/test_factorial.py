import numpy as np
import pandas as pd
import pytest

from advpur.research.regional.factorial import effects, paired_cells


def test_within_seed_before_between_seed():
    grid = [["neither", "f", "s", "both"], ["a", "b"], [1, 2], ["clean", "pgd"]]
    frame = pd.MultiIndex.from_product(
        grid, names=["method", "sample", "seed", "view"]
    ).to_frame(index=False)
    frame["label"] = 0
    frame["pred"] = ((frame.view == "clean") == (frame.seed == 1)).astype(int)
    frame["asc_cos"] = 0.7
    frame.loc[frame.method == "both", "pred"] = 0
    args = [grid[0], grid[3], grid[2], grid[1]]
    names, tab = paired_cells(frame.sample(frac=1, random_state=3), *args)
    assert names == ["clean", "pgd", "all", "asc_clean", "asc_pgd"]
    np.testing.assert_allclose(tab[0].mean((0, 1)), [50, 50, 0, 0.7, 0.7])
    np.testing.assert_allclose(
        effects(tab)["interaction"].mean((0, 1)), [50, 50, 100, 0, 0]
    )
    with pytest.raises(ValueError, match="paired"):
        paired_cells(frame.iloc[1:], *args)
    with pytest.raises(ValueError, match="paired"):
        paired_cells(pd.concat([frame, frame.iloc[:1]]), *args)
