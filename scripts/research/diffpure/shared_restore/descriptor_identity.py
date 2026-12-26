"""Does a high classifier score identify the original chip? Class labels and clean gallery are audit-only."""
import numpy as np
import torch
from torch.nn import functional as F

import study as s
import cross_reader as cross
import direct
import freeze
import frozen
import panels
import reference_masks
import representation
import tables


DEST = s.DOC/"descriptor_identity"
SOURCES = ("pair", "single", "low")


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(x).all():
        raise ValueError("Invalid descriptor")
    return x/norm


def coarse(masks):
    """16 by 16 occupied fractions of the strong support. No fitted or selected crop."""
    if masks.ndim != 4 or masks.shape[1:] != (1, 128, 128) or masks.dtype != torch.bool:
        raise ValueError("Expected fixed masks derived from the clean acquisitions")
    return unit(F.avg_pool2d(masks.float(), 8, 8).flatten(1).numpy().astype(np.float64))


def identify(query, gallery, structure, labels):
    """True paired rank, and the geometry of the best *other* example from the correct class."""
    n = len(labels)
    if query.shape != gallery.shape or len(query) != n or len(structure) != n:
        raise ValueError("Mismatched gallery")
    query, gallery = map(unit, (query, gallery))
    result = {k: np.empty(n, dtype=np.int64 if k in ("rank", "peer", "others") else np.float64)
              for k in ("rank", "peer", "others", "cosine", "advantage", "peer_layout", "random_layout", "best_layout")}
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        m = len(indices)
        if m < 2:
            raise ValueError("Need a same-class comparison for every example")
        sim = query[indices]@gallery[indices].T
        paired = np.diag(sim).copy()
        np.fill_diagonal(sim, -np.inf)
        winner = np.argmax(sim, axis=1)
        layout = structure[indices]@structure[indices].T
        np.fill_diagonal(layout, 0)
        result["others"][indices] = m-1
        result["rank"][indices] = 1+(sim >= paired[:, None]).sum(1)
        result["cosine"][indices] = paired
        result["advantage"][indices] = paired-sim.max(1)
        result["peer"][indices] = indices[winner]
        result["peer_layout"][indices] = layout[np.arange(m), winner]
        result["random_layout"][indices] = layout.sum(1)/(m-1)
        result["best_layout"][indices] = layout.max(1)
    if np.any(result["peer"] == np.arange(n)) or np.any(labels[result["peer"]] != labels):
        raise ValueError("Invalid held-out neighbor")
    return result


def summarize(stats):
    rank = stats["rank"]
    return dict(n=len(rank), cosine=round(float(stats["cosine"].mean()), 6),
                top1=int((rank == 1).sum()), top5=int((rank <= 5).sum()),
                median_rank=float(np.median(rank)), first_lead=round(float(np.median(stats["advantage"])), 6),
                outranked=round(float(np.mean((rank-1)/stats["others"])), 6),
                random_expected=round(float(np.sum(1/(1+stats["others"]))), 6),
                **{k: round(float(stats[k].mean()), 6) for k in ("peer_layout", "random_layout", "best_layout")})


@torch.no_grad()
def main():
    spec = s.setup("cpu")
    primary = freeze.read(freeze.ROOT/"primary.json")
    if primary != freeze.primary(primary["source"]):
        raise ValueError("Changed source selection")
    folder = s.DOC/"direct"/"primary"/"selected"
    meta, done = s.read(folder/"protocol.json"), s.read(folder/"complete.json")
    archive, inputs = frozen.metadata("selected"), panels.pack()
    if (meta["images"] != s.json_hash(archive) or meta["plan"] != s.json_hash(primary)
            or s.json_hash(meta) != done["protocol"] or s.sha(folder/"scores.csv") != done["scores"]
            or archive["ids"] != s.json_hash(inputs["ids"])):
        raise ValueError("Missing or different semantic archive")
    ids, y = inputs["ids"], inputs["y"].numpy()
    layout = coarse(reference_masks.get(spec, "test", ids))
    bank = representation.gallery("cpu")["res"].numpy().astype(np.float64)
    ref = identify(bank, bank, layout, y)
    if not np.all(ref["rank"] == 1):
        raise ValueError("Different query and gallery indexing")
    recorded = {(r["route"], r["source"]): r for r in tables.read_rows(folder/"scores.csv")}
    vectors = direct.collect(archive, "selected", ids, cross.ROUTES)
    summary = [dict(route="clean", source="teacher_clean", direct="", **summarize(ref))]
    tags, changes = [], []
    for route in cross.ROUTES:
        per_image, results = [], {}
        for source in SOURCES:
            x = torch.cat(vectors[route][source]).numpy().astype(np.float64)
            stats = identify(x, bank, layout, y)
            results[source] = stats
            measurements = summarize(stats)
            raw = recorded[route, source]
            if abs(measurements["cosine"]-float(raw["cosine"])) > 2e-6 or len(y) != int(raw["n"]):
                raise ValueError("Teacher or query mismatch")
            summary.append(dict(route=route, source=source, direct=int(raw["correct"]), **measurements))
            for j, sid in enumerate(ids):
                per_image.append(dict(sample=sid, label=int(y[j]), source=source,
                                      peer=ids[stats["peer"][j]], rank=int(stats["rank"][j]),
                                      **{k: round(float(v[j]), 7) for k, v in stats.items() if k not in ("rank", "peer")}))
        tables.write(DEST/(route+".csv"), per_image)
        for k in ("pair", "single", "low"):
            stat = results[k]
            if k == "pair":
                for metric in ("top1", "top5", "peer_layout"):
                    def value(part):
                        if metric.startswith("top"):
                            return (part["rank"] <= int(metric[3:])).astype(float)*100.
                        return part[metric]
                    for key in ("low", "single"):
                        tags.append(dict(route=route, source=k, baseline=key, metric=metric, n=len(y)))
                        changes.append(value(stat)-value(results[key]))
            tags.append(dict(route=route, source=k, baseline="same_class_uniform", metric="peer_layout", n=len(y)))
            changes.append(stat["peer_layout"]-stat["random_layout"])
    tables.write(DEST/"overview.csv", summary)
    tables.write(DEST/"paired.csv", tables.effects(tags, changes, tables.paired_weights(y)))
    info = dict(plan=s.json_hash(primary), archive=s.json_hash(archive), input=meta["images"],
                references=s.json_hash(s.read(representation.DEST/"complete.json")),
                masks=s.sha(s.DOC/"support_test.json"), stride=8, code=s.signatures(__file__, direct.__file__),
                scope="class_restricted_offline_diagnostic", n=len(ids), groups=len(summary))
    s.paths.write_once(DEST/"complete.json", info)
    print(info["n"], info["groups"])


if __name__ == "__main__":
    main()
