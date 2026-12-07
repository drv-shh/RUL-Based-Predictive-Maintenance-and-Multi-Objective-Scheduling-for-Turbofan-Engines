"""End-to-end pipeline: saved RUL predictions -> maintenance deadlines -> MILP schedules.

Needs results/<dataset>/predictions_test_last.csv, created by src/train_models.py.

For ONE fleet of engines (drawn at random from the test engines) it builds jobs from
  - 'oracle'  : the official true RUL labels. Offline reference only: unavailable in real operation.
  - each RUL model's predictions
then for every source it
  - checks deadline feasibility (5.5 / 5.6: infeasible cases are REPORTED, never relaxed)
  - computes the two exact extreme solutions (min makespan, min cost)
  - computes the epsilon-constraint Pareto front for the headline model and the oracle
  - evaluates every schedule against the TRUE labels (offline analysis, Step 5.9)

Run:  python src/pipeline.py [--model cnn_bilstm_att] [--resources 3] [--buffer 5] [--alpha 1.0] [--seed 42]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import scheduler as sc


def pick_fleet(engine_ids, fleet_size, seed):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.asarray(engine_ids), size=fleet_size, replace=False).tolist())


def true_label_violations(schedule, true_rul, alpha, buffer):
    """OFFLINE check of a schedule against the official labels (unknown in real operation).
    'after failure'  : maintenance finishes after the engine's true end of life  (c_i > alpha * RUL_true)
    'after true deadline': finishes after the deadline we WOULD have set with a perfect prediction
                           (c_i > alpha * max(0, RUL_true - buffer))."""
    finish = schedule.set_index("engine")["finish"]
    y = true_rul.loc[finish.index].to_numpy(dtype=float)
    return {"n_after_true_failure": int((finish.to_numpy() > alpha * y + sc.TOL).sum()),
            "n_after_true_deadline": int((finish.to_numpy() > alpha * np.maximum(0, y - buffer) + sc.TOL).sum())}


def run_source(name, jobs, true_rul, K, alpha, buffer, with_front, policy):
    """All scheduling work for one source of RUL values. Returns (summary row, jobs, front, schedules).
    policy 'report'         : Step 5 behaviour. One engine with d_i < p_i makes the whole problem infeasible.
    policy 'exclude_urgent' : OUR ADDITION (not in Step 5). Such engines are flagged URGENT, removed from the
                              MILP, and the remaining engines are scheduled with all constraints intact."""
    row = {"source": name, "n_engines": len(jobs), "n_resources": K}
    bad = sc.find_infeasible_jobs(jobs)
    row["n_engines_deadline_shorter_than_duration"] = len(bad)
    row["infeasible_engines"] = " ".join(map(str, bad["engine"]))
    row["strict_step5_status"] = "ok" if len(bad) == 0 else "infeasible: deadline shorter than maintenance duration"
    row["excluded_urgent_engines"] = ""
    front, schedules = pd.DataFrame(), pd.DataFrame()
    if policy == "exclude_urgent" and len(bad) > 0:
        row["excluded_urgent_engines"] = " ".join(map(str, bad["engine"]))
        jobs = jobs.drop(bad.index).reset_index(drop=True)
        bad = bad.iloc[0:0]
    if len(bad) > 0:
        row["status"] = "infeasible: deadline shorter than maintenance duration"
        return row, front, schedules

    fastest = sc.solve_milp(jobs, K, "makespan")                       # exact, fast
    cheapest = sc.solve_milp(jobs, K, "cost")
    cheapest = sc.solve_milp(jobs, K, "makespan", cost_limit=cheapest["cost"]) if cheapest["schedule"] is not None else cheapest
    if fastest["schedule"] is None:
        row["status"] = fastest["status"]                              # 'infeasible' (resources too few) or time limit
        return row, front, schedules
    row.update(status="ok", min_makespan=fastest["makespan"], min_makespan_status=fastest["status"],
               min_cost=cheapest["cost"], min_cost_status=cheapest["status"],
               max_mip_gap=max(fastest["mip_gap"], cheapest["mip_gap"]))
    for label, result in [("minmakespan", fastest), ("mincost", cheapest)]:
        for key, value in true_label_violations(result["schedule"], true_rul, alpha, buffer).items():
            row[f"{label}_{key}"] = value
    if with_front:
        front, info = sc.pareto_front(jobs, K)
        row.update(front_status=info["status"], front_points=len(front), front_solve_seconds=info["solve_seconds"],
                   front_all_proven_optimal=info["all_optimal"])
        schedules = pd.concat([pt["schedule"].assign(point=pt["point"]) for _, pt in front.iterrows()], ignore_index=True)
        front = front.drop(columns="schedule")
    return row, front, schedules


def main(model, resources, buffer, alpha, fleet_seed, dataset, policy):
    out_dir = config.RESULTS_DIR / dataset
    pred = pd.read_csv(out_dir / "predictions_test_last.csv").set_index("unit")
    model_cols = [c for c in pred.columns if c.startswith("pred_")]
    assert f"pred_{model}" in model_cols, f"unknown model {model}; choose from {model_cols}"
    fleet = pick_fleet(pred.index, config.FLEET_SIZE, fleet_seed)
    true_rul = pred["rul_true"]

    sources = {"oracle": true_rul.loc[fleet].to_numpy()}
    sources.update({c.replace("pred_", ""): pred.loc[fleet, c].to_numpy() for c in model_cols})

    scheduling_dir = out_dir / "scheduling"
    scheduling_dir.mkdir(exist_ok=True)
    summary_rows = []
    for name, rul_values in sources.items():
        jobs = sc.make_jobs(fleet, rul_values, buffer=buffer, alpha=alpha, seed=fleet_seed)
        with_front = name in ("oracle", model)
        row, front, schedules = run_source(name, jobs, true_rul, resources, alpha, buffer, with_front, policy)
        jobs = jobs[~jobs["engine"].isin(map(int, row["excluded_urgent_engines"].split()))] if row["excluded_urgent_engines"] else jobs
        jobs.to_csv(scheduling_dir / f"jobs_{name}.csv", index=False)
        if with_front and not front.empty:
            front.to_csv(scheduling_dir / f"front_{name}.csv", index=False)
            schedules.to_csv(scheduling_dir / f"schedules_{name}.csv", index=False)
        summary_rows.append(row)
        print(f"[{name:15s}] {row['status']}  " + "  ".join(f"{k}={v:.1f}" for k, v in row.items()
              if k in ("min_makespan", "min_cost") and isinstance(v, float)), flush=True)

    pd.DataFrame(summary_rows).to_csv(scheduling_dir / "scheduling_summary.csv", index=False)
    settings = {"headline_model": model, "fleet": fleet, "fleet_seed": fleet_seed, "n_resources": resources,
                "safety_buffer_cycles": buffer, "alpha_units_per_cycle": alpha,
                "duration_choices": config.DURATION_CHOICES, "fixed_cost_per_unit_time": config.FIXED_COST_PER_UNIT_TIME,
                "unused_life_cost": config.UNUSED_LIFE_COST, "n_epsilon_points": config.N_EPSILON_POINTS,
                "infeasible_policy": policy, "solver": "HiGHS via PuLP", "solver_time_limit_s": config.SOLVER_TIME_LIMIT, "mip_gap": config.MIP_GAP,
                "note": "ALL values above are assumptions, not NASA or paper data"}
    (scheduling_dir / "scheduling_config.json").write_text(json.dumps(settings, indent=2))
    print("Saved to", scheduling_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_bilstm_att")
    ap.add_argument("--resources", type=int, default=config.N_RESOURCES)
    ap.add_argument("--buffer", type=float, default=config.SAFETY_BUFFER)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--seed", type=int, default=config.FLEET_SEED)
    ap.add_argument("--dataset", default=config.DATASET)
    ap.add_argument("--on-infeasible", default="exclude_urgent", choices=["report", "exclude_urgent"],
                    help="report = strict Step 5; exclude_urgent = flag engines with d<p and schedule the rest (our addition)")
    a = ap.parse_args()
    main(a.model, a.resources, a.buffer, a.alpha, a.seed, a.dataset, a.on_infeasible)
