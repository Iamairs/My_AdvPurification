"""Validate each exported cell and a few independent cross-report invariants."""

import csv
import json
import math
from collections import Counter
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from build import FAST, HEAD, collect
from records import CIFAR, COUNTS, FLOATS, LINEAR, OLD, OUT, PERCENT, RN


def check_against_sources(rows):
    assert set(r["ds"] for r in rows) == {CIFAR, LINEAR, OLD}
    assert set(FAST) <= {r["view"] for r in rows}
    keys = {(r["block"][:2], r["key"]): r for r in rows if r["block"][:2] in ("A1", "A2", "A4", "B2", "C9")}
    for block, k, counts in [
        ("A1", "new / resnet18 / single", (336, 400, 0, 382)),
        ("A1", "unguided / resnet18 / single", (350, 400, 0, 382)),
        ("A2", "primary / resnet18 / single", (979, 1200, 2, 1118)),
        ("A2", "primary / resnet18 / adaptive_plain_sharp", (928, 1200, 798, 1118)),
        ("A2", "repeat / resnet18 / adaptive_plain_sharp", (923, 1200, 796, 1118)),
        ("A4", "colour / resnet18 / adaptive_split", (307, 400, 205, 364)),
        ("B2", "20 / first_guided", (1040, 1200, 803, 1066)),
        ("C9", "8 / Q / all", (1899, 2400, 0, 2221)),
        ("C9", "8 / bounded / all", (1237, 2400, 697, 2221)),
    ]:
        r = keys[block, k]
        assert tuple(r[x] for x in ("ok", "n", "joint", "eligible")) == counts, (block, k)
    # C9 clean and attacked counts must also agree with the four separate readers.
    for r in rows:
        if r["block"][:2] == "C9" and r["key"].endswith(" / all") and r["kind"] == "固定输入":
            prefix = r["key"].removesuffix("all")
            subset = [
                z for z in rows if z["block"] == r["block"] and z["key"].startswith(prefix) and z is not r
            ]
            assert len(subset) == 4
            for key in (
                "n",
                "ok",
                "miss",
                "initial",
                "clean_ok",
                "clean_n",
                "eligible",
                "joint",
                "strict",
                "recovered",
            ):
                assert sum(x[key] for x in subset) == r[key], (key, r["key"])
    off = {
        r["key"].split(" / ")[-1]: r
        for r in rows
        if r["view"] == "开关引导" and r["key"].startswith("unguided / ")
    }
    for m, r in off.items():
        comp = keys["A1", "new / resnet18 / " + m]
        assert r["reader"] == RN and r["guide"] != comp["guide"]
        assert all(r[k] == comp[k] for k in ("method", "cohort", "n", "eligible", "initial", "attacks"))
    for r in rows:
        assert not any(isinstance(v, str) and v.startswith(("=", "+", "-", "@")) for v in r.values())
        if r["kind"].startswith("离线真值"):
            assert r["view"] == "其他记录"
        if r["kind"] == "整链白盒小样本":
            assert r["ids"] in (30, 100) and "EOT" in r["attacks"]


def check_export(rows):
    with (OUT / "metrics.csv").open("r", encoding="utf-8-sig", newline="") as file:
        csv_rows = csv.DictReader(file)
        assert list(csv_rows.fieldnames) == list(HEAD.values())
        for line, r in zip(csv_rows, rows, strict=True):
            for k, v in r.items():
                text = line[HEAD[k]]
                if v is not None and k in FLOATS | COUNTS:
                    assert math.isclose(float(text), v, rel_tol=0, abs_tol=6e-9)
                else:
                    assert text == ("" if v is None else v)
    html = (OUT / "metrics.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="source">', 1)[1].split("</script>", 1)[0]
    db = json.loads(payload)
    assert db["columns"] == HEAD and db["views"] == FAST
    for line, r in zip(db["data"], rows, strict=True):
        index = list(HEAD).index("url")
        line[index] = db["urls"][line[index]]
        assert line == list(r.values())
    book = OUT / "metrics.xlsx"
    with ZipFile(book) as z:
        assert z.testzip() is None
    wb = load_workbook(book)
    assert wb.sheetnames == ["方案指标"]
    page = wb.active
    assert page.freeze_panes == "C5"
    assert page.max_row == len(rows) + 4 and page.max_column == len(HEAD)
    assert page.auto_filter.ref == f"A4:{get_column_letter(len(HEAD))}{len(rows) + 4}"
    lookup = {name: key for key, name in HEAD.items()}
    keys = [lookup[cell.value] for cell in page[4]]
    assert keys[10] == "view" and set(keys) == set(HEAD)
    for r, fields in zip(rows, page.iter_rows(min_row=5), strict=True):
        for k, cell in zip(keys, fields, strict=True):
            val = r[k]
            assert cell.data_type != "f"
            if val is None or val == "":
                assert cell.value is None
            elif k == "url":
                assert cell.hyperlink.target == val
            elif k in FLOATS:
                assert math.isclose(cell.value * (100 if k in PERCENT else 1), val, rel_tol=0, abs_tol=1e-10)
            else:
                assert cell.value == val
    wb.close()


def main():
    rows = collect()
    check_against_sources(rows)
    check_export(rows)
    print(f"通过 · {len(rows):,} 行 × {len(HEAD)} 列 · CSV / 网页 / Excel")
    print(Counter(r["ds"] for r in rows))


if __name__ == "__main__":
    main()
