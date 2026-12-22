import json

import pytest

from advpur.common.artifacts import file_hash
from advpur.research.regional.nine_bundle import load_nine, options


def test_nine_archive_bound_to_shared_policy(tmp_path):
    base = {
        "classifier": "c",
        "source_texture": "t",
        "prior": "p",
        "grid": [240, 180, 135, 90, 60, 35, 16, 6, 1, 0],
        "high": 150,
        "eta": 0.0,
    }
    file = tmp_path / "policy.json"
    file.write_text(json.dumps(base), encoding="utf8")
    spec = {
        **base,
        "format": "advpur_regional_nine_v1",
        "files": {"policy.json": file_hash(file)},
        "texture": "t",
        "paths": {"learned": {"methods": {"attention": {}, "single": {}}}},
    }
    path = tmp_path / "regional.json"
    path.write_text(json.dumps(spec), encoding="utf8")
    assert options(tmp_path) == {"learned": ["attention", "single"]}
    with pytest.raises(ValueError, match="Unknown"):
        load_nine(tmp_path, path="learned", method="hidden")
    path.write_text(json.dumps(dict(spec, high=180)), encoding="utf8")
    with pytest.raises(ValueError, match="Different"):
        options(tmp_path)
    file.write_text(json.dumps(dict(base, high=180)), encoding="utf8")
    with pytest.raises(ValueError, match="Changed"):
        options(tmp_path)
