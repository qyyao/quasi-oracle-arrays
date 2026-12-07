"""Verify pure-Python baseline designs, SA sweep SQLite database, and paper counts.

Runs with the Python standard library only:
    python3 verify_study.py
"""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sqlite3

import annealing

ROOT = Path(__file__).resolve().parent


def read_json(rel_path):
    return json.loads((ROOT / rel_path).read_text())


def main():
    baseline = read_json("data/results.json")
    for name, expected_sha in baseline["sources"].items():
        actual_sha = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Source hash mismatch for {name}"

    designs_map = {(z["s"], z["beta"], z["m"]): z for z in baseline["designs"]}
    assert len(designs_map) == 70

    stage_certs = Counter()
    for key, row in sorted(designs_map.items()):
        for stage in ("greedy", "local"):
            annealing.verify_matrix(row[stage]["matrix"], *key, row[stage]["distance_counts"])
        g, l = row["greedy"]["distance_counts"], row["local"]["distance_counts"]
        assert l <= g
        stage_certs["greedy", annealing.certificate(*key, g)] += 1
        stage_certs["local", annealing.certificate(*key, l)] += 1

    assert (stage_certs["greedy", "I"], stage_certs["greedy", "P"]) == (8, 12)
    assert (stage_certs["local", "I"], stage_certs["local", "P"]) == (9, 15)

    sweep_results_path = ROOT / "sa_sweep" / "results.json"
    sweep_db_path = ROOT / "sa_sweep" / "trials.sqlite"
    if not (sweep_results_path.exists() and sweep_db_path.exists()):
        print("Baseline verified (70 greedy + local records). SA sweep results not yet generated.")
        return

    sweep = read_json("sa_sweep/results.json")
    db = sqlite3.connect(f"file:{sweep_db_path}?mode=ro", uri=True)
    pooled = {}
    row_count = 0
    for s, beta, m, cnt_raw in db.execute("SELECT s, beta, m, counts_json FROM trials"):
        k = (s, beta, m)
        c = json.loads(cnt_raw)
        pooled[k] = min(c, pooled.get(k, c))
        row_count += 1

    assert row_count == sweep["grid"]["total_trials"], f"Expected {sweep['grid']['total_trials']} SQLite rows, got {row_count}"

    best_70 = read_json("data/best_designs.json")
    assert len(best_70) == 70
    final_certs = Counter()
    for d in best_70:
        k = (d["s"], d["beta"], d["m"])
        annealing.verify_matrix(d["matrix"], *k, d["counts"])
        expected_c = pooled.get(k, designs_map[k]["local"]["distance_counts"])
        assert d["counts"] == expected_c, f"Best counts mismatch at {k}"
        assert d["counts"] <= designs_map[k]["local"]["distance_counts"]
        cert = annealing.certificate(*k, d["counts"])
        assert d["certificate"] == cert
        final_certs[cert] += 1

    assert final_certs["I"] == sweep["certificate_counts"]["I"]
    assert final_certs["P"] == sweep["certificate_counts"]["P"]
    print(f"Verified 70 baseline records, {row_count} SQLite SA sweep trials, and 70 final designs:")
    print(f"  greedy  : {stage_certs['greedy','I'] + stage_certs['greedy','P']:2d}/70 optimal ({stage_certs['greedy','I']} Lemma 1/oracle, {stage_certs['greedy','P']} Prop. 4)")
    print(f"  local   : {stage_certs['local','I'] + stage_certs['local','P']:2d}/70 optimal ({stage_certs['local','I']} Lemma 1/oracle, {stage_certs['local','P']} Prop. 4)")
    print(f"  sa_sweep: {final_certs['I'] + final_certs['P']:2d}/70 optimal ({final_certs['I']} Lemma 1/oracle, {final_certs['P']} Prop. 4)")


if __name__ == "__main__":
    main()
