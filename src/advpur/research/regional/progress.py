"""Recover complete paired batches after process interruption without changing RNG."""

import csv
import hashlib
import json

import numpy as np


def digest_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


class PairedProgress:
    """Write a small atomic cursor only after both CSV and mapped arrays are flushed."""

    def __init__(self, path, protocol):
        self.path = path
        self.file = path.with_suffix(".cursor")
        self.protocol = protocol
        self.history = []
        if not self.file.exists():
            return
        state = json.loads(self.file.read_text(encoding="utf8"))
        if state["protocol"] != protocol:
            raise ValueError("Changed experiment protocol")
        self.history = state["batches"]
        if not self.history:
            raise ValueError("Empty progress record")
        offset = 0
        stop = 0
        with path.open("rb") as f:
            for item in self.history:
                if (
                    item["start"] != stop
                    or item["stop"] <= stop
                    or item["offset"] <= offset
                ):
                    raise ValueError("Inconsistent batch markers")
                stop = item["stop"]
                records = f.read(item["offset"] - offset)
                if hashlib.sha256(records).hexdigest() != item["digest"]:
                    raise ValueError("Damaged committed prediction batch")
                offset = item["offset"]
        if path.stat().st_size > offset:
            with path.open("r+b") as f:
                f.truncate(offset)

    @property
    def completed(self):
        return self.history[-1]["stop"] if self.history else 0

    @staticmethod
    def hashes(arrays, start, stop):
        return {
            f"{view}/{name}": digest_array(x[start:stop])
            for (view, name), x in arrays.items()
        }

    def validate(self, arrays, total, batch):
        for row in self.history:
            start, stop = row["start"], row["stop"]
            if start % batch or stop != min(total, start + batch):
                raise ValueError("Changed batch schedule")
            if self.hashes(arrays, start, stop) != row["images"]:
                raise ValueError("Damaged committed image batch")

    def mark(self, stream, arrays, start, stop):
        if start != self.completed or stop <= start:
            raise ValueError("Out-of-order batch")
        stream.flush()
        for v in arrays.values():
            v.flush()
        previous = self.history[-1]["offset"] if self.history else 0
        with self.path.open("rb") as f:
            f.seek(previous)
            payload = f.read()
        if not payload:
            raise ValueError("Empty prediction batch")
        self.history.append(
            {
                "start": start,
                "stop": stop,
                "offset": previous + len(payload),
                "digest": hashlib.sha256(payload).hexdigest(),
                "images": self.hashes(arrays, start, stop),
            }
        )
        tmp = self.file.with_suffix(".cursor.tmp")
        tmp.write_text(
            json.dumps({"protocol": self.protocol, "batches": self.history}),
            encoding="utf8",
        )
        tmp.replace(self.file)


def resume_tasks(file, name, tasks, ids, y, views, batch):
    """Keep a verified prefix of complete mesh/view pairs after an interrupted run."""
    if not file.is_file() or file.stat().st_size == 0:
        return 0
    payload = file.read_bytes()
    lines = payload.splitlines(keepends=True)
    complete = len(lines) - int(not payload.endswith(b"\n"))

    def rollback(n):
        keep = b"".join(lines[:n])
        if keep == payload:
            return
        file.with_suffix(".interrupted").write_bytes(payload)
        tmp = file.with_suffix(".rollback")
        tmp.write_bytes(keep)
        tmp.replace(file)

    if not complete:
        rollback(0)
        return 0
    reader = csv.DictReader(line.decode("utf8") for line in lines[:complete])
    accepted = 0
    length = 0
    for start in range(0, len(ids), batch):
        section = slice(start, start + batch)
        for item in tasks:
            mark = length
            for view in views:
                for sid, label in zip(ids[section], y[section].tolist(), strict=True):
                    row = next(reader, None)
                    if row is None or None in row.values():
                        rollback(mark + 1)
                        return accepted
                    if (
                        row["sample"] != sid
                        or row["model"] != name
                        or row["grid"] != item["grid"]
                        or int(row["time"]) != item["time"]
                        or row["view"] != view
                        or int(row["label"]) != label
                        or int(row["calls"]) != len(item["mesh"]) - 1
                    ):
                        raise ValueError("Inconsistent interrupted grid prefix")
                    length += 1
            accepted += 1
    if next(reader, None) is not None or complete != len(lines):
        raise ValueError("Extra rows at grid destination")
    return accepted
