"""Single pure-Python simulated annealing hyperparameter sweep for Quasi-Oracle Arrays.

Evaluates a full factorial grid across all 60 settings with n <= s^m:
  - Initial temperature:      T0 in {0.25, 0.5, 1.0}
  - Cooling factor (600 lvls): alpha in {0.985, 0.990, 0.993}
  - Proposals per level:      L in {1000m, 2000m, 4000m}
  - Starting design:          start in {"local", "random"}
  - Paired seeds:             seed in {1, 2, 3}
  - Fixed:                    q = 20, scale = 10, levels = 600

Resumable via SQLite checkpointing in sa_sweep/trials.sqlite.
Run with:
    python3 sa_sweep.py --workers 7
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import time

import annealing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sa_sweep"
BASELINE_PATH = ROOT / "data" / "results.json"

INITIAL_TEMPS = (0.25, 0.5, 1.0)
COOLING_FACTORS = (0.985, 0.990, 0.993)
PROPOSALS_PER_COL = (1000, 2000, 4000)
STARTS = ("local", "random")
SEEDS = (1, 2, 3)
LEVELS = 600
Q = 20
SCALE = 10.0

CONFIGS = [
    dict(id=idx, t0=t0, alpha=alpha, per_col=per_col, start=start)
    for idx, (t0, alpha, per_col, start) in enumerate(
        itertools.product(INITIAL_TEMPS, COOLING_FACTORS, PROPOSALS_PER_COL, STARTS)
    )
]


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def run_task(task):
    s, beta, m, cfg_id, t0, alpha, per_col, start_name, seed, start_matrix = task
    t_start = time.perf_counter()
    matrix, counts, early_stop = annealing.simulated_annealing(
        start_matrix,
        s,
        beta,
        m,
        initial_temp=t0,
        cooling=alpha,
        proposals_per_col=per_col,
        levels=LEVELS,
        q=Q,
        scale=SCALE,
        seed=seed,
    )
    elapsed = time.perf_counter() - t_start
    return (
        s,
        beta,
        m,
        cfg_id,
        t0,
        alpha,
        per_col,
        start_name,
        seed,
        json.dumps(matrix, separators=(",", ":")),
        json.dumps(counts, separators=(",", ":")),
        int(early_stop),
        round(elapsed, 4),
    )


def summarize(db, baseline_designs):
    by_key = {(d["s"], d["beta"], d["m"]): d for d in baseline_designs}
    eligible_keys = sorted(k for k in by_key if k[0] * k[1] <= k[0] ** k[2])
    open_at_ls = {
        k
        for k in eligible_keys
        if not annealing.certificate(*k, by_key[k]["local"]["distance_counts"])
    }

    # Load all trial counts and elapsed times, and keep best matrix per setting
    best_by_key = {}
    best_mat_by_key = {}
    best_cfgs_by_key = {}
    records = {}
    timings = {}
    early_stops = {}

    for s, beta, m, cfg_id, t0, alpha, per_col, start, seed, mat_raw, cnt_raw, early_stop, elapsed in db.execute(
        "SELECT s, beta, m, cfg_id, t0, alpha, per_col, start, seed, matrix_json, counts_json, early_stop, elapsed "
        "FROM trials ORDER BY s, beta, m, cfg_id, seed"
    ):
        k = (s, beta, m)
        counts = json.loads(cnt_raw)
        records[k, cfg_id, seed] = counts
        timings[k, cfg_id, seed] = elapsed
        early_stops[k, cfg_id, seed] = early_stop
        if k not in best_by_key or counts < best_by_key[k]:
            best_by_key[k] = counts
            best_mat_by_key[k] = json.loads(mat_raw)
            best_cfgs_by_key[k] = [[cfg_id, t0, alpha, per_col, start, seed]]
        elif counts == best_by_key[k]:
            best_cfgs_by_key[k].append([cfg_id, t0, alpha, per_col, start, seed])

    expected_trials = len(eligible_keys) * len(CONFIGS) * len(SEEDS)
    assert len(records) == expected_trials, f"Expected {expected_trials} trials, found {len(records)}"

    # Compute average rank of each config within every (setting, seed) across all 54 configs
    rank_sum_all = Counter()
    rank_sum_open = Counter()
    for k in eligible_keys:
        for seed in SEEDS:
            ordered = sorted(
                ((records[k, cfg["id"], seed], cfg["id"]) for cfg in CONFIGS),
                key=lambda item: item[0],
            )
            idx = 0
            while idx < len(ordered):
                end = idx + 1
                while end < len(ordered) and ordered[end][0] == ordered[idx][0]:
                    end += 1
                avg_rank = 0.5 * ((idx + 1) + end)
                for pos in range(idx, end):
                    cid = ordered[pos][1]
                    rank_sum_all[cid] += avg_rank
                    if k in open_at_ls:
                        rank_sum_open[cid] += avg_rank
                idx = end

    # Evaluate every configuration across all 60 eligible settings (and the open-at-LS subset)
    config_summaries = []
    for cfg in CONFIGS:
        cid = cfg["id"]
        best_any_all = 0
        best_any_open = 0
        run_hits_all = 0
        run_hits_open = 0
        optimal_runs = 0
        optimal_settings_any = 0
        improved_over_ls = 0
        worse_than_ls = 0
        total_time = 0.0
        for k in eligible_keys:
            ls_c = by_key[k]["local"]["distance_counts"]
            best_k = best_by_key[k]
            hit_k = False
            opt_k = False
            for seed in SEEDS:
                c = records[k, cid, seed]
                total_time += timings[k, cid, seed]
                if c == best_k:
                    hit_k = True
                    run_hits_all += 1
                    if k in open_at_ls:
                        run_hits_open += 1
                if annealing.certificate(*k, c):
                    optimal_runs += 1
                    opt_k = True
                if c < ls_c:
                    improved_over_ls += 1
                elif c > ls_c:
                    worse_than_ls += 1
            if hit_k:
                best_any_all += 1
                if k in open_at_ls:
                    best_any_open += 1
            if opt_k:
                optimal_settings_any += 1
        n_all_runs = len(eligible_keys) * len(SEEDS)
        n_open_runs = len(open_at_ls) * len(SEEDS)
        config_summaries.append({
            **cfg,
            "settings_matched_all": best_any_all,
            "settings_matched_open": best_any_open,
            "runs_matched_all": run_hits_all,
            "runs_matched_open": run_hits_open,
            "optimal_settings_any": optimal_settings_any,
            "optimal_runs": optimal_runs,
            "improved_over_ls": improved_over_ls,
            "worse_than_ls": worse_than_ls,
            "mean_rank_all": round(rank_sum_all[cid] / n_all_runs, 3),
            "mean_rank_open": round(rank_sum_open[cid] / n_open_runs, 3),
            "mean_elapsed_s": round(total_time / n_all_runs, 3),
            "total_elapsed_s": round(total_time, 2),
        })

    # Rank configurations (best overall recommendation: lowest mean rank on open settings,
    # then most open runs matching pooled best, then most optimal runs, then lower cost)
    ranked_configs = sorted(
        config_summaries,
        key=lambda r: (
            -r["mean_rank_open"],
            r["runs_matched_open"],
            r["settings_matched_open"],
            r["optimal_runs"],
            -r["per_col"],
        ),
        reverse=True,
    )

    # Paired main-effect comparisons (holding all other factors + seed identical!)
    def factor_summary(factor_name, levels):
        rows = []
        for val in levels:
            matching_cfgs = [c for c in config_summaries if c[factor_name] == val]
            n_runs = len(matching_cfgs) * len(eligible_keys) * len(SEEDS)
            n_open_runs = len(matching_cfgs) * len(open_at_ls) * len(SEEDS)
            matched_all = sum(
                1
                for k in eligible_keys
                if any(records[k, c["id"], sd] == best_by_key[k] for c in matching_cfgs for sd in SEEDS)
            )
            matched_open = sum(
                1
                for k in open_at_ls
                if any(records[k, c["id"], sd] == best_by_key[k] for c in matching_cfgs for sd in SEEDS)
            )
            total_t = sum(c["total_elapsed_s"] for c in matching_cfgs)
            rows.append({
                "level": val,
                "runs_total": n_runs,
                "runs_open": n_open_runs,
                "runs_matched_all": sum(c["runs_matched_all"] for c in matching_cfgs),
                "runs_matched_open": sum(c["runs_matched_open"] for c in matching_cfgs),
                "settings_matched_all": matched_all,
                "settings_matched_open": matched_open,
                "optimal_runs": sum(c["optimal_runs"] for c in matching_cfgs),
                "improved_over_ls": sum(c["improved_over_ls"] for c in matching_cfgs),
                "worse_than_ls": sum(c["worse_than_ls"] for c in matching_cfgs),
                "mean_rank_open": round(
                    sum(c["mean_rank_open"] for c in matching_cfgs) / len(matching_cfgs), 3
                ),
                "mean_elapsed_s": round(total_t / n_runs, 3),
            })
        return rows

    # Paired head-to-head comparisons for every factor (holding all other factors + seed identical)
    cfg_lookup = {(c["t0"], c["alpha"], c["per_col"], c["start"]): c["id"] for c in CONFIGS}

    def paired_factor(factor_idx, levels):
        other_axes = [
            INITIAL_TEMPS,
            COOLING_FACTORS,
            PROPOSALS_PER_COL,
            STARTS,
        ]
        pairs_out = []
        for lv_a, lv_b in itertools.combinations(levels, 2):
            c_all = Counter()
            c_open = Counter()
            other_ranges = [ax for i, ax in enumerate(other_axes) if i != factor_idx]
            for combo in itertools.product(*other_ranges):
                def make_key(lv):
                    lst = list(combo)
                    lst.insert(factor_idx, lv)
                    return tuple(lst)
                id_a = cfg_lookup[make_key(lv_a)]
                id_b = cfg_lookup[make_key(lv_b)]
                for k in eligible_keys:
                    for seed in SEEDS:
                        ca = records[k, id_a, seed]
                        cb = records[k, id_b, seed]
                        out = "a" if ca < cb else "b" if cb < ca else "tie"
                        c_all[out] += 1
                        if k in open_at_ls:
                            c_open[out] += 1
            pairs_out.append({
                "a": lv_a,
                "b": lv_b,
                "all_60": {"a_wins": c_all["a"], "b_wins": c_all["b"], "ties": c_all["tie"]},
                "open_at_ls": {"a_wins": c_open["a"], "b_wins": c_open["b"], "ties": c_open["tie"]},
            })
        return pairs_out

    paired_starts_all = Counter()
    paired_starts_open = Counter()
    for t0, alpha, per_col in itertools.product(INITIAL_TEMPS, COOLING_FACTORS, PROPOSALS_PER_COL):
        loc_id = cfg_lookup[t0, alpha, per_col, "local"]
        rnd_id = cfg_lookup[t0, alpha, per_col, "random"]
        for k in eligible_keys:
            for seed in SEEDS:
                lc = records[k, loc_id, seed]
                rc = records[k, rnd_id, seed]
                outcome = "local" if lc < rc else "random" if rc < lc else "tie"
                paired_starts_all[outcome] += 1
                if k in open_at_ls:
                    paired_starts_open[outcome] += 1

    # Build per-setting report across all 60 eligible settings
    per_setting = []
    for k in eligible_keys:
        s, beta, m = k
        starts_hitting = "".join(
            ch
            for name, ch in (("local", "L"), ("random", "R"))
            if any(origin[4] == name for origin in best_cfgs_by_key[k])
        )
        per_setting.append({
            "key": list(k),
            "n": s * beta,
            "s": s,
            "beta": beta,
            "m": m,
            "local": by_key[k]["local"]["distance_counts"],
            "best": best_by_key[k],
            "matrix": best_mat_by_key[k],
            "certificate": annealing.certificate(s, beta, m, best_by_key[k]),
            "starts": starts_hitting,
            "hit_count": len(best_cfgs_by_key[k]),
            "origins": best_cfgs_by_key[k],
        })

    # Build complete 70-setting best_designs.json (60 SA + 10 local-only binary settings)
    all_70 = []
    for k, d in sorted(by_key.items()):
        s, beta, m = k
        if k in best_by_key:
            mat = best_mat_by_key[k]
            cnt = best_by_key[k]
            starts_hitting = "".join(
                ch
                for name, ch in (("local", "L"), ("random", "R"))
                if any(origin[4] == name for origin in best_cfgs_by_key[k])
            )
            origin = best_cfgs_by_key[k][0]
        else:
            mat = d["local"]["matrix"]
            cnt = d["local"]["distance_counts"]
            starts_hitting = ""
            origin = "local"
        annealing.verify_matrix(mat, s, beta, m, cnt)
        all_70.append({
            "n": s * beta,
            "s": s,
            "beta": beta,
            "m": m,
            "matrix": mat,
            "counts": cnt,
            "certificate": annealing.certificate(s, beta, m, cnt),
            "starts": starts_hitting,
            "origin": origin,
        })
    all_70.sort(key=lambda item: (item["n"], item["m"], item["s"]))

    cert_counts = Counter(item["certificate"] for item in all_70)
    summary_obj = {
        "grid": {
            "initial_temps": list(INITIAL_TEMPS),
            "cooling_factors": list(COOLING_FACTORS),
            "proposals_per_col": list(PROPOSALS_PER_COL),
            "starts": list(STARTS),
            "seeds": list(SEEDS),
            "levels": LEVELS,
            "q": Q,
            "scale": SCALE,
            "total_configs": len(CONFIGS),
            "eligible_settings": len(eligible_keys),
            "open_settings_at_ls": len(open_at_ls),
            "total_trials": expected_trials,
        },
        "certificate_counts": {
            "I": cert_counts["I"],
            "P": cert_counts["P"],
            "unresolved": cert_counts[""],
            "total_optimal": cert_counts["I"] + cert_counts["P"],
        },
        "recommended_config": ranked_configs[0],
        "top_configs": ranked_configs[:10],
        "all_configs": config_summaries,
        "main_effects": {
            "t0": factor_summary("t0", INITIAL_TEMPS),
            "alpha": factor_summary("alpha", COOLING_FACTORS),
            "per_col": factor_summary("per_col", PROPOSALS_PER_COL),
            "start": factor_summary("start", STARTS),
        },
        "paired_starts": {
            "all_60": dict(paired_starts_all),
            "open_at_ls": dict(paired_starts_open),
        },
        "paired_effects": {
            "t0": paired_factor(0, INITIAL_TEMPS),
            "alpha": paired_factor(1, COOLING_FACTORS),
            "per_col": paired_factor(2, PROPOSALS_PER_COL),
            "start": paired_factor(3, STARTS),
        },
        "settings": per_setting,
    }
    save_json(OUT / "results.json", summary_obj)
    (ROOT / "data" / "best_designs.json").write_text(
        json.dumps(all_70, separators=(",", ":")) + "\n"
    )
    return summary_obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7, help="Parallel worker processes")
    parser.add_argument("--summarize-only", action="store_true", help="Only regenerate summary from SQLite")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    baseline = json.loads(BASELINE_PATH.read_text())["designs"]
    by_key = {(d["s"], d["beta"], d["m"]): d for d in baseline}
    eligible_keys = sorted(k for k in by_key if k[0] * k[1] <= k[0] ** k[2])
    assert len(eligible_keys) == 60

    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = {
            "keys": [list(k) for k in eligible_keys],
            "configs": CONFIGS,
            "seeds": list(SEEDS),
            "levels": LEVELS,
            "q": Q,
            "scale": SCALE,
            "sources": {
                name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in ("annealing.py", "sa_sweep.py", "data/results.json")
            },
        }
        protocol_path = OUT / "protocol.json"
        if protocol_path.exists():
            saved_protocol = json.loads(protocol_path.read_text())
            if saved_protocol["keys"] != protocol["keys"] or saved_protocol["configs"] != protocol["configs"] or saved_protocol["seeds"] != protocol["seeds"]:
                raise ValueError("Existing sa_sweep/protocol.json does not match current grid")
        else:
            save_json(protocol_path, protocol)

        db = sqlite3.connect(OUT / "trials.sqlite")
        db.execute(
            "CREATE TABLE IF NOT EXISTS trials ("
            "s INT, beta INT, m INT, cfg_id INT, t0 REAL, alpha REAL, per_col INT, "
            "start TEXT, seed INT, matrix_json TEXT, counts_json TEXT, "
            "early_stop INT, elapsed REAL, "
            "PRIMARY KEY (s, beta, m, cfg_id, seed))"
        )

        if args.summarize_only:
            summary = summarize(db, baseline)
            print("Summarized:", json.dumps(summary["certificate_counts"]))
            return

        done = set(db.execute("SELECT s, beta, m, cfg_id, seed FROM trials"))
        total = len(eligible_keys) * len(CONFIGS) * len(SEEDS)
        print(f"SA sweep: {len(done)}/{total} trials already completed.", flush=True)

        # Pre-generate deterministic distinct-row random starts for each (setting, seed)
        random_starts = {}
        for k in eligible_keys:
            for seed in SEEDS:
                random_starts[k, seed] = annealing.random_distinct_design(*k, seed)

        # Order heaviest tasks first (largest n*m*per_col) for best load balancing across workers
        tasks = []
        for k in eligible_keys:
            s, beta, m = k
            local_mat = by_key[k]["local"]["matrix"]
            for cfg in CONFIGS:
                for seed in SEEDS:
                    if (s, beta, m, cfg["id"], seed) in done:
                        continue
                    start_mat = local_mat if cfg["start"] == "local" else random_starts[k, seed]
                    tasks.append((
                        s,
                        beta,
                        m,
                        cfg["id"],
                        cfg["t0"],
                        cfg["alpha"],
                        cfg["per_col"],
                        cfg["start"],
                        seed,
                        start_mat,
                    ))
        tasks.sort(key=lambda t: (t[6] * t[0] * t[1] * t[2]), reverse=True)
        print(f"Launching {len(tasks)} remaining trials across {args.workers} workers...", flush=True)

        t0_wall = time.perf_counter()
        completed_now = 0
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_task, task) for task in tasks]
                for fut in as_completed(futures):
                    row = fut.result()
                    db.execute(
                        "INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        row,
                    )
                    completed_now += 1
                    if completed_now % 20 == 0 or completed_now == len(tasks):
                        db.commit()
                    if completed_now % 100 == 0 or completed_now == len(tasks):
                        elapsed = time.perf_counter() - t0_wall
                        rate = completed_now / elapsed
                        rem = (len(tasks) - completed_now) / rate if rate > 0 else 0
                        print(
                            f"Progress: {len(done) + completed_now}/{total} "
                            f"({100.0 * (len(done) + completed_now) / total:.1f}%) | "
                            f"elapsed {elapsed/60:.1f}m | ETA {rem/60:.1f}m",
                            flush=True,
                        )
            db.commit()

        summary = summarize(db, baseline)
        print("Sweep finished!", json.dumps(summary["certificate_counts"]), flush=True)
        print("Top config:", json.dumps(summary["recommended_config"]), flush=True)


if __name__ == "__main__":
    main()
