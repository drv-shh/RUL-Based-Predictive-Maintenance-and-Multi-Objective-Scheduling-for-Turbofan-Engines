"""Tests for src/scheduler.py.   Run:  python -m pytest tests/test_scheduler.py -q

The key test enumerates EVERY assignment and job order on tiny instances, solves the timing of each
with a small linear program (scipy), and checks that the MILP reaches the same optimum.
That checks the MILP model (big-M constraints, deadlines, cost, epsilon-constraint) independently.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import scheduler as sc


@pytest.fixture(autouse=True)
def exact_solver(monkeypatch):
    monkeypatch.setattr(config, "MIP_GAP", 0.0)       # tiny instances: demand proven optimality


def tiny_jobs(seed, n=5):
    rng = np.random.default_rng(seed)
    p = rng.integers(1, 4, n).astype(float)
    d = p + rng.integers(2, 12, n)                     # deadline between p+2 and p+11
    return pd.DataFrame({"engine": np.arange(1, n + 1), "predicted_rul": d, "usable_rul": d, "deadline": d.astype(float),
                         "duration": p, "fixed_cost": 10.0 * p, "unused_life_cost": rng.choice([5.0, 10.0, 20.0], n)})


def brute_force(jobs, K, objective, cost_limit=None):
    """Optimum over all (assignment, order) choices; timing of each choice solved by an LP.
    Returns None if no schedule meets all deadlines."""
    n = len(jobs)
    p, d = jobs["duration"].to_numpy(), jobs["deadline"].to_numpy()
    m, e = jobs["fixed_cost"].to_numpy(), jobs["unused_life_cost"].to_numpy()
    best = None
    for assign in itertools.product(range(K), repeat=n):
        groups = [[i for i in range(n) if assign[i] == k] for k in range(K)]
        for orders in itertools.product(*[itertools.permutations(g) for g in groups]):
            # variables: s_0..s_{n-1}, Cmax.   cost = sum(m + e*(d - s - p)) is linear in s
            cost_coef = np.append(-e, 0.0)
            cost_const = float(np.sum(m + e * (d - p)))
            A, b = [], []
            for order in orders:
                for a, c in zip(order[:-1], order[1:]):          # s_a + p_a <= s_c
                    row = np.zeros(n + 1); row[a], row[c] = 1, -1; A.append(row); b.append(-p[a])
            for i in range(n):                                    # Cmax >= s_i + p_i
                row = np.zeros(n + 1); row[i], row[n] = 1, -1; A.append(row); b.append(-p[i])
            if cost_limit is not None:                            # cost <= epsilon
                A.append(cost_coef); b.append(cost_limit - cost_const)
            c_obj = np.append(np.zeros(n), 1.0) if objective == "makespan" else cost_coef
            bounds = [(0, d[i] - p[i]) for i in range(n)] + [(0, None)]    # s_i >= 0 and c_i <= d_i
            res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
            if res.status == 0:
                value = res.fun if objective == "makespan" else res.fun + cost_const
                best = value if best is None else min(best, value)
    return best


def close(a, b):
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))


# ----------------------------------------------------------------- deadline rule (5.5)
def test_deadline_rule():
    jobs = sc.make_jobs([1, 2, 3], [50, 3, 20], buffer=5, alpha=2.0)
    assert jobs["usable_rul"].tolist() == [45.0, 0.0, 15.0]       # max(0, r - b)
    assert jobs["deadline"].tolist() == [90.0, 0.0, 30.0]         # d = alpha * usable (t0 = 0)


def test_durations_do_not_depend_on_predictions():
    a = sc.make_jobs(range(1, 6), [10, 20, 30, 40, 50])
    b = sc.make_jobs(range(1, 6), [90, 80, 70, 60, 50])
    assert a["duration"].tolist() == b["duration"].tolist()       # same fleet, same assumed durations


# ----------------------------------------------------------------- infeasibility is reported, not hidden
def test_deadline_shorter_than_duration_is_reported():
    jobs = sc.make_jobs([1, 2, 3], [3, 60, 70], buffer=5)         # engine 1: usable RUL 0 -> d = 0
    front, info = sc.pareto_front(jobs, 3)
    assert front.empty and info["status"].startswith("infeasible") and info["infeasible_engines"] == [1]


def test_not_enough_resources_is_infeasible():
    jobs = tiny_jobs(0, 3)
    jobs["duration"], jobs["deadline"] = 3.0, 3.0                 # three 3-unit jobs, all due at time 3, K = 2
    assert sc.solve_milp(jobs, 2, "makespan")["status"] == "infeasible"
    front, info = sc.pareto_front(jobs, 2)
    assert front.empty and info["status"] == "infeasible"


# ----------------------------------------------------------------- the checker catches violations
def test_checker_catches_each_constraint():
    jobs = tiny_jobs(1, 3)
    jobs["duration"], jobs["deadline"] = 2.0, 10.0
    good = pd.DataFrame({"engine": [1, 2, 3], "resource": [0, 0, 1], "start": [0.0, 2.0, 0.0], "finish": [2.0, 4.0, 2.0]})
    assert sc.check_schedule(jobs, 2, good) == []
    overlap = good.assign(start=[0.0, 1.0, 0.0], finish=[2.0, 3.0, 2.0])
    assert any("C3" in msg for msg in sc.check_schedule(jobs, 2, overlap))
    late = good.assign(start=[9.0, 2.0, 0.0], finish=[11.0, 4.0, 2.0])
    assert any("C4" in msg for msg in sc.check_schedule(jobs, 2, late))
    wrong_duration = good.assign(finish=[3.0, 4.0, 2.0])
    assert any("C2" in msg for msg in sc.check_schedule(jobs, 2, wrong_duration))
    assert any("C1" in msg for msg in sc.check_schedule(jobs, 2, good.iloc[:2]))      # engine 3 missing
    bad_resource = good.assign(resource=[0, 0, 5])
    assert any("C1" in msg for msg in sc.check_schedule(jobs, 2, bad_resource))


# ----------------------------------------------------------------- MILP vs brute force
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_milp_matches_brute_force(seed):
    jobs, K = tiny_jobs(seed, 5), 2
    for objective in ["makespan", "cost"]:
        expected = brute_force(jobs, K, objective)
        result = sc.solve_milp(jobs, K, objective)
        if expected is None:
            assert result["status"] == "infeasible"
            continue
        assert result["status"] == "optimal"
        assert sc.check_schedule(jobs, K, result["schedule"]) == []
        assert close(result[objective], expected), (objective, result[objective], expected)


@pytest.mark.parametrize("seed", [0, 1])
def test_epsilon_constraint_matches_brute_force(seed):
    jobs, K = tiny_jobs(seed, 5), 2
    low, high = brute_force(jobs, K, "cost"), sc.solve_milp(jobs, K, "makespan")["cost"]
    for eps in np.linspace(low, high, 5):
        expected = brute_force(jobs, K, "makespan", cost_limit=eps)
        result = sc.solve_milp(jobs, K, "makespan", cost_limit=eps)
        assert close(result["makespan"], expected), (eps, result["makespan"], expected)
        assert result["cost"] <= eps + 1e-4                       # the budget is respected (cost recomputed from the schedule)


def test_symmetry_breaking_does_not_change_optimum():
    jobs, K = tiny_jobs(3, 5), 3
    for objective in ["makespan", "cost"]:
        with_sb = sc.solve_milp(jobs, K, objective, symmetry_breaking=True)
        without = sc.solve_milp(jobs, K, objective, symmetry_breaking=False)
        assert close(with_sb[objective], without[objective])


# ----------------------------------------------------------------- Pareto front
def test_pareto_front_is_valid_and_non_dominated():
    jobs, K = tiny_jobs(4, 6), 2
    front, info = sc.pareto_front(jobs, K, n_points=4)
    assert info["status"] == "ok" and len(front) >= 2
    for _, point in front.iterrows():
        assert sc.check_schedule(jobs, K, point["schedule"]) == []
        recomputed = sc.schedule_objectives(jobs, point["schedule"])
        assert close(point["makespan"], recomputed["makespan"]) and close(point["cost"], recomputed["cost"])
    assert (np.diff(front["makespan"]) > 0).all() and (np.diff(front["cost"]) < 0).all()   # trade-off
    assert close(front["makespan"].iloc[0], brute_force(jobs, K, "makespan"))              # left end = min makespan
    assert close(front["cost"].iloc[-1], brute_force(jobs, K, "cost"))                     # right end = min cost
