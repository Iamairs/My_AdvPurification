import numpy as np
import pytest

from advpur.research.regional.progress import PairedProgress


def test_restart_verifies_arrays_and_removes_incomplete_tail(tmp_path):
    p = tmp_path / "pred_1.pending"
    x = np.lib.format.open_memmap(
        tmp_path / "x.npy", mode="w+", shape=(5, 2), dtype=np.float32
    )
    a = {("clean", "uniform"): x}
    prog = PairedProgress(p, "lock")
    with p.open("w", encoding="utf8") as f:
        f.write("header\n图1\n图2\n")
        x[:2] = 1.0
        prog.mark(f, a, 0, 2)
        f.write("图3\n图4\n")
        x[2:4] = 2.0
        prog.mark(f, a, 2, 4)
        f.write("图")
        x[4] = 3.0
    with pytest.raises(ValueError, match="protocol"):
        PairedProgress(p, "different")
    prog = PairedProgress(p, "lock")
    assert prog.completed == 4
    assert p.read_text(encoding="utf8").endswith("图4\n")
    prog.validate(a, 5, 2)
    with p.open("a", encoding="utf8") as f:
        f.write("图5\n")
        x[4] = 4.0
        prog.mark(f, a, 4, 5)
    prog = PairedProgress(p, "lock")
    prog.validate(a, 5, 2)
    with pytest.raises(ValueError, match="schedule"):
        prog.validate(a, 5, 3)
    x[3] = 99
    with pytest.raises(ValueError, match="image"):
        prog.validate(a, 5, 2)
    p.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="prediction"):
        PairedProgress(p, "lock")


def test_recover_grid_only_at_full_pair_boundaries(tmp_path):
    from advpur.research.regional.progress import resume_tasks

    path = tmp_path / "pred_bridge.pending"
    tasks = [{"grid": "unit", "time": 2, "mesh": [2, 1, 0]}]
    args = (
        path,
        "bridge",
        tasks,
        ["a", "b", "c"],
        np.array([1, 2, 3]),
        ["clean", "pgd10"],
        2,
    )
    header = "sample,view,model,grid,time,calls,label,margin\n"
    prefix = header + "".join(
        f"{sid},{view},bridge,unit,2,2,{label},0.4\n"
        for view in ["clean", "pgd10"]
        for sid, label in [("a", 1), ("b", 2)]
    )
    suffix = "c,clean,bridge,unit,2,2,3,0.4\nc,pgd10,bridge,unit,2,2,3,1.3\n"
    assert resume_tasks(*args) == 0
    for tail in (suffix[:6], suffix[:-1], suffix[:-2]):
        path.write_text(prefix + tail, encoding="utf8")
        assert resume_tasks(*args) == 1
        assert path.read_text(encoding="utf8") == prefix
        assert (
            path.with_suffix(".interrupted").read_text(encoding="utf8") == prefix + tail
        )
    path.write_text(prefix + suffix, encoding="utf8")
    assert resume_tasks(*args) == 2
    path.write_text(prefix.replace(",bridge,", ",native,"), encoding="utf8")
    with pytest.raises(ValueError, match="prefix"):
        resume_tasks(*args)
