"""Maintenance deadlines, MILP scheduling and the epsilon-constraint method (Step 5, 5.5 - 5.7).

Time unit: 1 scheduling unit = 1 engine cycle when ALPHA = 1 (an ASSUMPTION).

Main functions
  make_jobs(...)           RUL predictions -> table of jobs with deadlines d_i (5.5) and assumed p_i, m_i, e_i
  solve_milp(...)          one MILP solve (5.6). Objective: makespan  OR  cost.
  pareto_front(...)        epsilon-constraint method (5.7) -> list of Pareto-efficient schedules
  check_schedule(...)      independent re-check of a schedule against every constraint
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

TOL = 1e-6


# ----------------------------------------------------------------- 5.5: RUL -> deadline
def make_jobs(engine_ids, predicted_rul, buffer=None, alpha=None, seed=None):
    """One maintenance job per engine.
        usable RUL  r~_i = max(0, r_i - b_i)        deadline  d_i = t0 + alpha * r~_i   (t0 = 0)
    p_i is drawn from config.DURATION_CHOICES (seeded, so the same engine gets the same
    duration whichever RUL model is used). m_i = cost-per-time * p_i. All of these are ASSUMPTIONS."""
    buffer = config.SAFETY_BUFFER if buffer is None else buffer
    alpha = config.ALPHA if alpha is None else alpha
    seed = config.FLEET_SEED if seed is None else seed
    engine_ids = list(engine_ids)
    rng = np.random.default_rng(seed)
    durations = rng.choice(config.DURATION_CHOICES, size=len(engine_ids)).astype(float)
    predicted_rul = np.asarray(predicted_rul, dtype=float)
    usable = np.maximum(0.0, predicted_rul - buffer)
    return pd.DataFrame({
        "engine": engine_ids,
        "predicted_rul": predicted_rul,
        "usable_rul": usable,
        "deadline": alpha * usable,
        "duration": durations,
        "fixed_cost": config.FIXED_COST_PER_UNIT_TIME * durations,
        "unused_life_cost": config.UNUSED_LIFE_COST,
    })


def find_infeasible_jobs(jobs):
    """Jobs that cannot meet their own deadline even on an idle resource (d_i < p_i)."""
    return jobs[jobs["deadline"] < jobs["duration"] - TOL]


# ----------------------------------------------------------------- 5.6: the MILP
def solve_milp(jobs, n_resources, objective, cost_limit=None, makespan_limit=None,
               time_limit=None, symmetry_breaking=None):
    """Solve the scheduling MILP once.

    objective      'makespan' (f1 = Cmax)  or  'cost' (f2 = sum m_i + e_i q_i)
    cost_limit     optional epsilon:  f2 <= cost_limit      (epsilon-constraint)
    makespan_limit optional:          Cmax <= makespan_limit (used for the 2nd lexicographic stage)
    Returns a dict with status, schedule (DataFrame) and the objective values recomputed from it.
    """
    time_limit = config.SOLVER_TIME_LIMIT if time_limit is None else time_limit
    symmetry_breaking = config.SYMMETRY_BREAKING if symmetry_breaking is None else symmetry_breaking
    n, K = len(jobs), n_resources
    d, p = jobs["deadline"].to_numpy(), jobs["duration"].to_numpy()
    m, e = jobs["fixed_cost"].to_numpy(), jobs["unused_life_cost"].to_numpy()
    # Big-M for pair (i, j): c_i - s_j <= d_i - 0, so M = d_i is valid and tighter than one global M.

    prob = pulp.LpProblem("maintenance_scheduling", pulp.LpMinimize)
    start = [pulp.LpVariable(f"s_{i}", lowBound=0) for i in range(n)]
    finish = [pulp.LpVariable(f"c_{i}", lowBound=0) for i in range(n)]
    unused = [pulp.LpVariable(f"q_{i}", lowBound=0) for i in range(n)]
    cmax = pulp.LpVariable("Cmax", lowBound=0)
    z = [[pulp.LpVariable(f"z_{i}_{k}", cat="Binary") for k in range(K)] for i in range(n)]
    u = {(i, j, k): pulp.LpVariable(f"u_{i}_{j}_{k}", cat="Binary")
         for i in range(n) for j in range(i + 1, n) for k in range(K)}

    total_cost = pulp.lpSum(m[i] + e[i] * unused[i] for i in range(n))      # f2
    prob += cmax if objective == "makespan" else total_cost

    # Valid inequality (does not remove any feasible schedule): K resources must process sum(p_i)
    # units of work, so Cmax >= sum(p)/K. It only helps the solver PROVE the makespan optimum.
    prob += cmax >= p.sum() / K
    for i in range(n):
        prob += pulp.lpSum(z[i]) == 1                       # Constraint 1: one resource per job
        prob += finish[i] == start[i] + p[i]                # Constraint 2: c_i = s_i + p_i
        prob += finish[i] <= d[i]                           # Constraint 4: deadline
        prob += cmax >= finish[i]                           # Constraint 5: makespan
        prob += unused[i] >= d[i] - finish[i]               # unused life (q_i >= 0 by variable bound)
    for (i, j, k), uijk in u.items():                       # Constraint 3: no overlap on a resource
        both = 2 - z[i][k] - z[j][k]
        prob += start[j] >= finish[i] - d[i] * (1 - uijk) - d[i] * both
        prob += start[i] >= finish[j] - d[j] * uijk - d[j] * both
    if symmetry_breaking:                                   # identical resources: job i only on k <= i
        for i in range(n):
            for k in range(i + 1, K):
                prob += z[i][k] == 0
    if cost_limit is not None:
        prob += total_cost <= cost_limit + TOL              # epsilon-constraint
    if makespan_limit is not None:
        prob += cmax <= makespan_limit + TOL

    t0 = time.time()
    prob.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=config.MIP_GAP, gapAbs=1e-7, threads=config.SOLVER_THREADS))
    elapsed = time.time() - t0

    if prob.sol_status == pulp.LpSolutionOptimal:
        status = "optimal"              # proven optimal within MIP_GAP (the gap actually reached is stored)
    elif prob.sol_status == pulp.LpSolutionIntegerFeasible:
        status = "time_limit_feasible"      # feasible, but optimality NOT proven
    elif prob.status == pulp.LpStatusInfeasible:
        status = "infeasible"
    else:
        status = "no_solution"
    result = {"status": status, "solve_seconds": round(elapsed, 3), "schedule": None,
              "makespan": None, "cost": None, "mip_gap": None}
    if status in ("optimal", "time_limit_feasible"):
        resource = [int(np.argmax([pulp.value(z[i][k]) for k in range(K)])) for i in range(n)]
        s_values = np.array([pulp.value(v) for v in start])
        schedule = pd.DataFrame({"engine": jobs["engine"].to_numpy(), "resource": resource,
                                 "start": s_values, "finish": s_values + p})
        # recompute the objectives from the schedule itself (q_i inside the solver can be loose)
        result.update(schedule=schedule, mip_gap=float(prob.solverModel.getInfo().mip_gap),
                      **schedule_objectives(jobs, schedule))
    return result


def schedule_objectives(jobs, schedule):
    """f1 = latest finish; f2 = sum(m_i + e_i * max(0, d_i - c_i)), from a schedule table."""
    finish = schedule["finish"].to_numpy()
    q = np.maximum(0.0, jobs["deadline"].to_numpy() - finish)
    return {"makespan": float(finish.max()),
            "cost": float(np.sum(jobs["fixed_cost"].to_numpy() + jobs["unused_life_cost"].to_numpy() * q))}


# ----------------------------------------------------------------- independent checker
def check_schedule(jobs, n_resources, schedule):
    """Re-check a schedule against Constraints 1-6 without using the solver's variables.
    Returns a list of violation messages (empty list = valid)."""
    problems = []
    sched = schedule.set_index("engine")
    jobs_i = jobs.set_index("engine")
    if sorted(sched.index) != sorted(jobs_i.index):
        return ["engines in the schedule differ from the jobs (C1: every job exactly once)"]
    for eng, row in sched.iterrows():
        job = jobs_i.loc[eng]
        if not (0 <= row["resource"] < n_resources):
            problems.append(f"engine {eng}: resource {row['resource']} out of range (C1)")
        if abs(row["finish"] - (row["start"] + job["duration"])) > TOL:
            problems.append(f"engine {eng}: finish != start + duration (C2)")
        if row["finish"] > job["deadline"] + TOL:
            problems.append(f"engine {eng}: finishes {row['finish']:.3f} after deadline {job['deadline']:.3f} (C4)")
        if row["start"] < -TOL:
            problems.append(f"engine {eng}: negative start (C6)")
    for k, group in schedule.groupby("resource"):
        group = group.sort_values("start")
        overlap = group["start"].to_numpy()[1:] < group["finish"].to_numpy()[:-1] - TOL
        if overlap.any():
            problems.append(f"resource {k}: overlapping jobs (C3)")
    return problems


# ----------------------------------------------------------------- 5.7: epsilon-constraint
def _point(label, result, epsilon=None):
    return {"label": label, "epsilon": epsilon, "makespan": result["makespan"], "cost": result["cost"],
            "status": result["status"], "schedule": result["schedule"]}


def _lexicographic(jobs, K, first, time_limit):
    """Solve `first` objective, then the other objective with the first held at its optimum.
    This gives one well-defined, non-dominated extreme point."""
    r1 = solve_milp(jobs, K, first, time_limit=time_limit)
    if r1["schedule"] is None:
        return r1, r1
    if first == "makespan":      # stage 1's own cost is a valid upper bound for stage 2 (cutoff, helps the solver)
        r2 = solve_milp(jobs, K, "cost", makespan_limit=r1["makespan"], cost_limit=r1["cost"], time_limit=time_limit)
    else:
        r2 = solve_milp(jobs, K, "makespan", cost_limit=r1["cost"], makespan_limit=r1["makespan"], time_limit=time_limit)
    return r1, r2


def pareto_front(jobs, n_resources, n_points=None, time_limit=None):
    """Epsilon-constraint method.
      1. extreme point A: min makespan (then min cost)      -> eps_max = cost at A
      2. extreme point B: min cost     (then min makespan)  -> eps_min = cost at B
      3. for eps between them: min makespan s.t. cost <= eps (then min cost at that makespan)
      4. drop duplicates and dominated points.
    Returns (front DataFrame, info dict). If a deadline cannot be met the status is reported, not relaxed."""
    n_points = config.N_EPSILON_POINTS if n_points is None else n_points
    time_limit = config.SOLVER_TIME_LIMIT if time_limit is None else time_limit
    info = {"status": "ok", "infeasible_engines": [], "solve_seconds": 0.0, "all_optimal": True, "n_solves": 0}

    bad = find_infeasible_jobs(jobs)
    if len(bad) > 0:                                   # d_i < p_i: no number of resources can fix this
        info.update(status="infeasible_deadline_shorter_than_duration", infeasible_engines=bad["engine"].tolist())
        return pd.DataFrame(), info

    start_a, end_a = _lexicographic(jobs, n_resources, "makespan", time_limit)
    if end_a["schedule"] is None:
        info.update(status=start_a["status"], solve_seconds=start_a["solve_seconds"])   # e.g. 'infeasible'
        return pd.DataFrame(), info
    start_b, end_b = _lexicographic(jobs, n_resources, "cost", time_limit)
    points = [_point("min makespan", end_a), _point("min cost", end_b)]
    runs = [start_a, end_a, start_b, end_b]

    eps_low, eps_high = end_b["cost"], end_a["cost"]
    for eps in np.linspace(eps_low, eps_high, n_points + 2)[1:-1]:       # interior epsilon values
        r1 = solve_milp(jobs, n_resources, "makespan", cost_limit=eps, time_limit=time_limit)
        if r1["schedule"] is None:
            runs.append(r1)
            continue
        r2 = solve_milp(jobs, n_resources, "cost", makespan_limit=r1["makespan"], cost_limit=min(eps, r1["cost"]),
                        time_limit=time_limit)
        runs += [r1, r2]
        if r2["schedule"] is not None:
            points.append(_point("epsilon", r2, eps))

    info["n_solves"] = len(runs)
    info["solve_seconds"] = round(sum(r["solve_seconds"] for r in runs), 2)
    info["all_optimal"] = all(r["status"] == "optimal" for r in runs)
    if not info["all_optimal"]:
        info["status"] = "ok_but_some_solves_hit_time_limit"
    return _keep_non_dominated(points), info


def _keep_non_dominated(points):
    """Sort by makespan and keep a point only if its cost is strictly lower than every point before it."""
    points = sorted(points, key=lambda pt: (pt["makespan"], pt["cost"]))
    kept, best_cost = [], np.inf
    for pt in points:
        if pt["cost"] < best_cost - 1e-4:
            kept.append(pt)
            best_cost = pt["cost"]
    front = pd.DataFrame(kept).reset_index(drop=True)
    front.insert(0, "point", range(len(front)))
    return front
