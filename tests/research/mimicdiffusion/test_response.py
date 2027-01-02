import numpy as np
import pytest

from advpur.research.mimicdiffusion import response


def test_orthogonal_response_uses_all_pixels():
    d = np.array([[.1, 0., 0., 0.], [0., .2, 0., 0.]])
    out = np.array([[.2,.1,0.,0.], [0.,-.1,0.,.3]])
    result = response.components(d, out)
    np.testing.assert_allclose(result["gain"], [2., -.5])
    np.testing.assert_allclose(result["orthogonal"], [12.75, 38.25])
    np.testing.assert_allclose(result["response"], np.linalg.norm(out, axis=1)*255/2)
    with pytest.raises(ValueError, match="zero"):
        response.components(d*0., out)


def test_matched_views_use_clustered_ratios():
    y = np.zeros(3, dtype=int)
    src = np.array([[0,0,0],[1,0,1],[1,1,1],[1,0,1]])
    dp = np.array([[0,0,0],[0,0,1],[0,0,0],[0,0,0]])
    mimic = np.array([[0,0,1],[1,0,1],[1,0,1],[0,0,0]])
    x = src[...,None]*.05
    preds = dict(input=src, diffpure=dp, public=mimic)
    scale = dict(input=1., diffpure=.25, public=.6)
    images = {k:x*v for k,v in scale.items()}
    raw = {k:dict(hit=p == y, pred=p, paired_rmse=images[k][...,0]*255) for k,p in preds.items()}
    routes = ("pgd_8_255","fgsm_8_255","autoattack_8_255")
    data = dict(labels=y.tolist(), ids=list("abc"),
                inputs={k: {"predictions":src[i]} for i,k in enumerate(routes,1)})
    counts = np.array([[2.,1.,0.],[1.,2.,0.]])
    rows, report = response.compare(data, raw, images, counts, "public")
    assert report["views"] == 4 and report["clean_ids"] == 2 and report["used_ids"] == 2
    assert [v["id"] for v in rows] == ["a","a","b","a"]
    assert report["method_error_count"] == report["method_same_error_count"] == 2
    assert report["dp_error_count"] == 0
    assert report["delta_error"] == .5
    assert report["delta_gain"] == pytest.approx(.35)
    np.testing.assert_allclose([report["low_error"],report["high_error"]], np.quantile([4/7,2/5],[.025,.975]))
