"""Deterministic pure-Python greedy and local search baseline pipeline."""
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from design_matrix import DesignMatrix, design_dimensions

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "results.json"
SETTINGS = dict(seed=1, greedy=1000, neighbours=10000, max_swaps=5)
GRID = [
    (s, b, m)
    for b in range(2, 9)
    for s in range(2, 8)
    for m in sorted(set(design_dimensions(s, b)))
]
STAGES = ("greedy", "local")


def greedy(k):
    best = None
    for _ in range(SETTINGS["greedy"]):
        candidate = DesignMatrix(None, *k)
        if best is None or candidate.is_better(best) == "win":
            best = candidate
    return best


def neighbours(d):
    for c in range(d.m):
        for i in range(d.n):
            for j in range(i + 1, d.n):
                if d.matrix[i, c] != d.matrix[j, c]:
                    yield d.generate_neighbour(c, i, j)
    for swaps in range(2, SETTINGS["max_swaps"] + 1):
        for _ in range(SETTINGS["neighbours"]):
            yield d.generate_random_neighbour(swaps)


def local(d):
    if (d.n - 1) % (d.beta - 1) == 0 and d.is_ideal():
        return d
    while True:
        for candidate in neighbours(d):
            if d.is_better(candidate) == "loss":
                d = candidate
                break
        else:
            return d


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def record(d, parent):
    matrix = d.matrix.astype(int).tolist()
    return dict(
        matrix=matrix,
        distance_counts=list(d.distance_counts()),
        sha256=digest(matrix),
        input_sha256=parent,
    )


def sources():
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("search.py", "design_matrix.py")
    }


def validate(data):
    if data["settings"] != SETTINGS or data["sources"] != sources():
        raise ValueError("Settings or source changed since generation")
    rows = data["designs"]
    if [(r["s"], r["beta"], r["m"]) for r in rows] != GRID:
        raise ValueError("Incomplete, duplicated or misordered grid")
    for k, r in zip(GRID, rows):
        s, b, m = k
        parent = None
        previous = None
        for name in STAGES:
            saved = r[name]
            d = DesignMatrix(np.array(saved["matrix"]), *k)
            if (
                any(
                    sorted(col.tolist()) != [v for v in range(s) for _ in range(b)]
                    for col in d.matrix.T
                )
                or record(d, parent) != saved
            ):
                raise ValueError((k, name, "invalid matrix, histogram or handoff"))
            if previous is not None and previous.is_ideal() and saved["sha256"] != parent:
                raise ValueError((k, name, "ideal design changed"))
            previous, parent = d, saved["sha256"]
    return rows


def load():
    return validate(json.loads(OUTPUT.read_text()))


def summary():
    for r in load():
        for stage in STAGES:
            h = r[stage]["distance_counts"]
            d = next(i for i, v in enumerate(h) if v)
            yield dict(
                s=r["s"],
                beta=r["beta"],
                m=r["m"],
                stage=stage,
                minimum=d,
                frequency=h[d],
            )


def run():
    import fcntl

    with (ROOT / "search.py").open() as lock, tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = sources()
        rows = {k: dict(zip(("s", "beta", "m"), k)) for k in GRID}
        current = {}
        for stage in STAGES:
            random.seed(SETTINGS["seed"])
            for k in GRID:
                parent = None
                if stage == "greedy":
                    result = greedy(k)
                else:
                    start = current[k]
                    parent = digest(start.matrix.astype(int).tolist())
                    result = local(start)
                rows[k][stage] = record(result, parent)
                current[k] = result
            print(stage, "complete", flush=True)
        data = dict(settings=SETTINGS, sources=code, designs=list(rows.values()))
        validate(data)
        staged = Path(tmp) / "results.json"
        staged.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        if OUTPUT.exists() and json.loads(OUTPUT.read_text()) != data:
            raise ValueError("Existing results differ. Review before replacing.")
        os.replace(staged, OUTPUT)
