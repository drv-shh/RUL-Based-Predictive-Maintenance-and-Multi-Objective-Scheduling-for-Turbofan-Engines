# Review of the formulation and paper, and project decisions

Written before any code. Every item says whether it is a **finding** (checked against the files),
a **decision** (my choice, documented) or an **assumption** (not from the paper or NASA).

## A. The attached paper is not the paper the formulation cites

| | Formulation (Step 5) | Attached PDF |
|---|---|---|
| Authors | Wang, Li & Zhao (2024), Comput. & Ind. Eng. 197 | Xue, Jin, Tan, Zhang & Yu (2025) |
| Status | Journal article | **Research Square preprint, not peer reviewed** |
| RUL model | CNN + BiLSTM + attention + Bayesian opt. | Transformer + LSTM (Trans-LSTM) + Bayesian opt. |
| Scheduling | Multi-objective MILP + iterative epsilon-constraint | **No MILP.** Threshold policy delta, scored by TCF / PCF / MA |

Consequences:

1. The PDF contains no scheduling equations, so the MILP in Step 5 cannot be checked against it.
   I validate the MILP independently instead (constraint checker + brute force, see `tests/`).
2. CNN-BiLSTM-Attention is not described in the PDF. I follow Step 5, section 5.4.3.
3. I have not read Wang, Li & Zhao (2024). I make no statement about its results
   (including the ">40% reduction" quoted in 5.8) and do not use it as an expected outcome.
4. The PDF's own ref. 24 is a different paper (Wang, Zhu & Zhao, RESS 2024), so a citation mix-up is possible.
   Please confirm which paper is the intended primary reference.

What the PDF *is* useful for: C-MAPSS preprocessing choices (constant-sensor removal, operating-condition
clustering), the PHM08 score definition (Eq. 28, matches Step 5), and a cost/availability policy view
(TCF/PCF/MA) that is related to, but not the same as, our scheduling problem.

## B. Reliability problems inside the PDF (findings)

- Table 5 is internally inconsistent: d_model = 2 with n_head = 4, 20, 12, 56. A Transformer needs
  d_model divisible by n_head, and Table 3 says n_head is searched in (2, 8).
- Fig. 6 plots "corrected RUL" with a ceiling near 125, so the paper probably scores against **capped**
  test labels. Step 5.4.2 (correctly) scores against official uncapped labels, so the paper's RMSE values
  are likely **not comparable** to ours. I report both (uncapped = primary).
- In Table 4 the paper's FD002 RMSE (11.80) is far below every other method in the same table (next best 16.90).
  Treat Table 4 as unverified claims, not as targets to match.
- "Sensors 1, 5, 6, 10, 16, 18, 19 are constant" matches **FD001 only** (checked on the data: my rule drops exactly
  those 7 sensors plus setting 3 on FD001). In FD003 sensor 6 varies; in FD002/FD004 only sensors 16 and 19 are constant.
  My code drops near-constant columns found in the training data instead of using a hard-coded list.

## C. Issues and gaps in the Step 5 formulation

1. **Deadline can make the problem infeasible by construction (5.5 + 5.6).**
   If r_i <= b_i then d_i = 0, but c_i >= p_i > 0, so no schedule exists. More generally any engine with
   alpha*max(0, r_i - b_i) < p_i is infeasible on its own, however many resources exist.
   Step 5 says to report infeasibility, not relax it. I do that, and add a pre-check that names the offending engines.
2. **q_i is only tight when cost is minimised (5.6.4).** In the epsilon-constraint model
   (min Cmax s.t. cost <= eps) nothing pushes q_i down to max(0, d_i - c_i), so the solver may return a larger
   q_i and a wrongly reported cost. It also returns weakly-Pareto solutions. Fix (implementation detail, formulation
   unchanged): after each solve, a second solve minimises cost with Cmax fixed; costs are always recomputed from
   the final schedule.
3. **Epsilon bounds are not unique (5.7).** The min-Cmax schedule is rarely unique, so "the cost at min Cmax" is
   ambiguous. I use lexicographic solves for both extreme points.
4. **The cost-optimal end of the front schedules every job to finish exactly at its deadline**, i.e. zero margin against
   RUL error. The buffer b_i is the only protection. The cost objective rewards trusting predictions fully.
5. **c_i <= d_i is conservative.** An engine under maintenance is not degrading, so s_i <= d_i would also be defensible.
   Kept as written in Step 5.
6. **Big-M and symmetry (5.6.5).** M = max_i d_i is a valid tight bound (all times lie in [0, max d]).
   Resources are identical, so solutions are K!-fold symmetric. Option `symmetry_breaking` forbids job i
   on resources k > i. It removes only relabelled copies; I check it gives identical optima to the plain model.
7. **Unspecified inputs (5.8):** alpha, b, p_i, m_i, e_i, K, solver, fleet selection, epsilon grid size, window padding.
   Defaults are in `config.py` and are all **assumptions**.
8. **Fleet selection:** 20 engines drawn at random (seed 42) from the 100 FD001 test engines.
9. **"Predicted vs actual RUL where valid":** for test engines only the final cycle has a label. Per-cycle
   comparisons are valid only on **validation engines held out from the training set** (not in Step 5, added so
   model selection does not touch the test set).
10. PHM08 score in 5.4.5 matches the paper's Eq. 28 and the standard definition (h = pred - true; /13 for h < 0, /10 for h >= 0). OK.

## D. Decisions and assumptions

| Item | Value | Type |
|---|---|---|
| Primary dataset | FD001 (code also loads FD002-4) | decision |
| Train/validation split | 80/20 **by engine**, seed 42 | decision |
| Scaling | Min-max, fitted on training-split engines only | decision (no leakage) |
| Sequence length L | chosen by validation sweep (see results) | decision |
| Short histories | front-padded with the first observation | decision |
| RUL cap R_max | 125 for training; capped vs uncapped compared on validation | decision (common in literature) |
| Test metric target | official uncapped RUL (primary), capped (secondary) | per Step 5 |
| Attention | additive attention pooling over time steps (not multi-head self-attention) | simplification |
| Bayesian optimisation | **not implemented** (not required by Step 5) | scope |
| Time unit, alpha | 1 scheduling unit = 1 engine cycle, alpha = 1 | assumption |
| Buffer b, durations p_i, costs m_i, e_i, resources K | see `config.py` | assumptions |

Nothing here supports a claim of aviation readiness: C-MAPSS is simulated, and maintenance inputs are invented.

## E. Added after running the system (findings from real runs)

1. **Solver strength.** The plain big-M model (one global M) could not prove optimality on a 20-job, 3-resource fleet.
   I use per-pair M_ij = d_i (still valid) and the valid cut Cmax >= sum(p)/K. Neither removes a feasible schedule.
   Min-makespan and min-cost solve in about a second; the epsilon-constraint solves and the "min cost at fixed
   makespan" stage often hit the 20 s limit with gaps of roughly 2-17%. Gaps are recorded; only the min-cost end of each
   front is proven optimal. The MODEL is verified by brute force on small instances (`tests/test_scheduler.py`);
   large-instance optimality is NOT proven.
2. **Urgent engines.** In the real FD001 fleet, engine 76 (true RUL 10, predicted 6.7) has d < p, so strict Step 5 is
   infeasible for every model-based source. Pipeline default `--on-infeasible exclude_urgent` flags such engines and schedules the rest.
   This is **our addition**, not Step 5. Strict results are kept in `scheduling_summary_strict_step5.csv`.
3. **Window length.** The best validation window was L=40, the largest value in the sweep (20/30/40), so a longer window might
   be better still. Not explored. Test engines shorter than 40 cycles are front-padded.
4. **Fleet-level comparison caveat.** Sources that exclude an urgent engine schedule 19 jobs, the oracle schedules 20, so
   their makespan/cost values are not strictly comparable.
