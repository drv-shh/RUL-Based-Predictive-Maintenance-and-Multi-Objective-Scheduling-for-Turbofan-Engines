# RUL-Based Predictive Maintenance and Multi-Objective Scheduling (C-MAPSS)

Simulated NASA C-MAPSS data. Maintenance inputs are invented assumptions. **Not aviation-ready.**
Read `docs/review_and_decisions.md` first: it lists errors in the formulation/paper and every assumption.

## Folder layout
```
config.py                 all settings (assumptions marked)
src/download_data.py      fetch + verify the 12 C-MAPSS files into data/raw/
src/data_prep.py          load, label, drop constant columns, engine-wise split, train-only scaling, windows
src/metrics.py            MAE, RMSE, PHM08 score
src/models.py             LSTM and CNN-BiLSTM-Attention (PyTorch)
src/train_models.py       sweeps (window, cap), baselines + deep models, saves models/predictions/metrics
src/scheduler.py          deadlines (5.5), MILP (5.6), epsilon-constraint (5.7), constraint checker
src/pipeline.py           predictions -> deadlines -> schedules, evaluated offline against true labels
dashboard/app.py          Streamlit dashboard
tests/                    24 tests (leakage, metrics, MILP vs brute force, checker)
results/FD001/            metrics, predictions, scheduling outputs   models/FD001/  saved weights
```

## Run (in this order)
```
pip install -r requirements.txt
python src/download_data.py          # once
python -m pytest tests -q            # ~40 s
python src/train_models.py           # ~25 min on 2 CPU cores (add --quick for a 1-minute smoke test)
python src/pipeline.py               # ~12 min (the Pareto fronts hit solver time limits)
streamlit run dashboard/app.py
```

## Results (FD001, test set, official uncapped RUL, last cycle of each engine; deep models: mean ± std over 3 seeds)
| Model | MAE | RMSE | PHM08 |
|---|---|---|---|
| Ridge (window flattened) | 13.19 | 16.10 | 425 |
| Random forest | 13.67 | 18.06 | 804 |
| LSTM | 10.30 ± 0.06 | 14.38 ± 0.15 | 332 ± 14 |
| CNN-BiLSTM-Attention | 10.37 ± 0.17 | 14.51 ± 0.18 | 351 ± 44 |

- The CNN-BiLSTM-Attention model is **not better** than the plain LSTM here; the difference is within seed noise.
- Baselines are single runs. Window L=40 and a 125-cycle training cap were chosen on validation engines only
  (the uncapped target was clearly worse: validation RMSE 21.5 vs 11.2). L=40 was the edge of the sweep.
- Metrics against capped labels are also saved; they are lower and are **not** comparable with uncapped numbers.
- No result from the attached paper is reproduced or used as a target (see review document, section B).

## Scheduling findings (20 random test engines, K=3, buffer 5, all assumptions)
- Strict Step 5: INFEASIBLE for model-based deadlines, because engine 76 (true RUL 10) has d < p. The pipeline flags it
  as urgent and schedules the other 19 (our addition, clearly labelled).
- The cheapest schedule finishes each job at its deadline. Built from model predictions, 5-9 of 19 engines would finish
  maintenance after their true end of life (oracle labels: 0). Cost-optimal here means no safety margin.
- Only the min-cost end of each Pareto front is proven optimal; interior points carry solver gaps (status column).
- The MILP model itself is checked against brute-force enumeration on small instances and against deliberately broken models.

## Honest limits
Simulated data; single dataset trained (FD001; code loads FD002-4, tested for data prep only); point predictions
without uncertainty; assumed maintenance parameters; no Bayesian optimisation; attention is simple additive pooling.
