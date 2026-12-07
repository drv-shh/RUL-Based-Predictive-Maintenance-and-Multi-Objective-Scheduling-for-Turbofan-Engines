"""Train and evaluate all RUL models, then save models, predictions and metrics.

Steps
  1. choose window length L and RUL cap using VALIDATION engines only (LSTM, seed 0)
  2. train Ridge, Random Forest (baselines), LSTM and CNN-BiLSTM-Attention (several seeds)
  3. evaluate on validation engines and on the official test labels (last cycle of each engine)
  4. save everything to results/<dataset>/ and models/<dataset>/

Run:   python src/train_models.py            (full run)
       python src/train_models.py --quick    (tiny smoke test, writes to results/quick/)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import data_prep
import metrics
from models import MODEL_CLASSES

torch.set_num_threads(config.TORCH_THREADS)


# ----------------------------------------------------------------- helpers
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def target_column(use_cap):
    return "rul_capped" if use_cap else "rul"


def predict_deep(model, X):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), 2048):
            outputs.append(model(torch.from_numpy(X[start:start + 2048])).numpy())
    return np.clip(np.concatenate(outputs), 0, None)      # RUL cannot be negative


def train_deep(name, data, seed, use_cap, max_epochs):
    """Train one neural model with MSE loss and early stopping on validation RMSE.
    Returns (best model, best validation RMSE in the training-target space)."""
    set_seed(seed)
    col = target_column(use_cap)
    X = torch.from_numpy(data["train_X"])
    y = torch.from_numpy(data["train_meta"][col].to_numpy(dtype=np.float32))
    model = MODEL_CLASSES[name](X.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()

    best_rmse, best_state, epochs_without_gain = np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(X))
        for start in range(0, len(X), config.BATCH_SIZE):
            batch = order[start:start + config.BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(X[batch]), y[batch])
            loss.backward()
            optimizer.step()
        val_pred = predict_deep(model, data["val_X"])
        val_rmse = metrics.rmse(data["val_meta"][col].to_numpy(), val_pred)
        if val_rmse < best_rmse - 1e-4:
            best_rmse, epochs_without_gain = val_rmse, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= config.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best_rmse


def val_rmse_comparable(data, pred):
    """Validation yardstick used to COMPARE settings (window length, capped vs uncapped target):
    RMSE against the true uncapped RUL, on windows whose true RUL <= RUL_CAP. Early-life windows
    (RUL above the cap) are excluded, because a capped model cannot predict them by design."""
    keep = (data["val_meta"]["rul"] <= config.RUL_CAP).to_numpy()
    return metrics.rmse(data["val_meta"]["rul"].to_numpy()[keep], pred[keep])


def flatten(X):
    return X.reshape(len(X), -1)


def fit_baseline(name, data, use_cap):
    y = data["train_meta"][target_column(use_cap)].to_numpy()
    if name == "ridge":
        model = Ridge(alpha=1.0)
    else:
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features="sqrt",
                                      n_jobs=2, random_state=config.SEED)
    model.fit(flatten(data["train_X"]), y)
    return model


def predict_any(name, model, X):
    if name in MODEL_CLASSES:
        return predict_deep(model, X)
    return np.clip(model.predict(flatten(X)), 0, None)


# ----------------------------------------------------------------- evaluation
def evaluate(name, model, data, seed, cap):
    """Metrics rows: validation (all windows) and test (last cycle). Truth is UNCAPPED
    (primary, Step 5 5.4.2); a capped-truth row is added for comparison with papers that cap."""
    rows = []
    val_pred = predict_any(name, model, data["val_X"])
    keep = (data["val_meta"]["rul"] <= config.RUL_CAP).to_numpy()       # same windows as the yardstick
    rows.append({"model": name, "seed": seed, "split": "validation", "truth": f"uncapped, windows with RUL<={config.RUL_CAP}",
                 **metrics.all_metrics(data["val_meta"]["rul"].to_numpy()[keep], val_pred[keep])})
    test_pred = predict_any(name, model, data["test_X_last"])
    truth = data["test_meta_last"]["rul_true"].to_numpy()
    rows.append({"model": name, "seed": seed, "split": "test", "truth": "uncapped",
                 **metrics.all_metrics(truth, test_pred)})
    rows.append({"model": name, "seed": seed, "split": "test", "truth": f"capped_{cap}",
                 **metrics.all_metrics(np.minimum(truth, cap), test_pred)})
    return rows, test_pred


# ----------------------------------------------------------------- main
def main(quick):
    out_dir = config.RESULTS_DIR / ("quick" if quick else config.DATASET)
    model_dir = config.MODEL_DIR / ("quick" if quick else config.DATASET)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = 3 if quick else config.MAX_EPOCHS
    seeds = config.DEEP_SEEDS[:1] if quick else config.DEEP_SEEDS
    start_time = time.time()

    # ---- 1. choose L and cap on validation data (LSTM, seed 0). Yardstick: val_rmse_comparable().
    candidate_lengths = [config.WINDOW_LENGTH] if quick else [20, 30, 40]
    sweep = []
    for L in candidate_lengths:
        d = data_prep.prepare(window_length=L)
        model, _ = train_deep("lstm", d, seed=0, use_cap=True, max_epochs=max_epochs)
        rmse = val_rmse_comparable(d, predict_deep(model, d["val_X"]))
        sweep.append({"window_length": L, "val_rmse": rmse})
        print(f"[sweep] L={L}  val RMSE={rmse:.2f}  ({time.time() - start_time:.0f}s)", flush=True)
    pd.DataFrame(sweep).to_csv(out_dir / "window_sweep.csv", index=False)
    best_L = min(sweep, key=lambda r: r["val_rmse"])["window_length"]

    d = data_prep.prepare(window_length=best_L)
    cap_rows = []
    for use_cap in [True, False]:
        model, _ = train_deep("lstm", d, seed=0, use_cap=use_cap, max_epochs=max_epochs)
        rmse = val_rmse_comparable(d, predict_deep(model, d["val_X"]))
        cap_rows.append({"window_length": best_L, "target": f"capped_{config.RUL_CAP}" if use_cap else "uncapped",
                         "val_rmse": rmse, "use_cap": use_cap})
        print(f"[cap]   {cap_rows[-1]['target']}  val RMSE={rmse:.2f}  ({time.time() - start_time:.0f}s)", flush=True)
    pd.DataFrame(cap_rows).to_csv(out_dir / "cap_comparison.csv", index=False)
    use_cap = min(cap_rows, key=lambda r: r["val_rmse"])["use_cap"]

    # ---- 2/3. final models
    all_rows, test_preds, cycle_preds, selected = [], {}, {}, {}
    test_meta_last = d["test_meta_last"]
    for name in ["ridge", "random_forest"]:
        model = fit_baseline(name, d, use_cap)
        joblib.dump(model, model_dir / f"{name}.joblib")
        rows, test_preds[name] = evaluate(name, model, d, 0, config.RUL_CAP)
        all_rows += rows
        cycle_preds[name] = (predict_any(name, model, d["val_X"]), predict_any(name, model, d["test_X_all"]))
        print(f"[final] {name} done ({time.time() - start_time:.0f}s)", flush=True)

    for name in MODEL_CLASSES:
        best = None
        for seed in seeds:
            model, val_rmse = train_deep(name, d, seed, use_cap, max_epochs)
            torch.save(model.state_dict(), model_dir / f"{name}_seed{seed}.pt")
            rows, test_pred = evaluate(name, model, d, seed, config.RUL_CAP)
            all_rows += rows
            print(f"[final] {name} seed={seed} val(train-space) RMSE={val_rmse:.2f}  "
                  f"test RMSE={rows[1]['RMSE']:.2f}  ({time.time() - start_time:.0f}s)", flush=True)
            if best is None or val_rmse < best["val_rmse"]:       # pick the seed by VALIDATION, never by test
                best = {"seed": seed, "val_rmse": val_rmse, "test_pred": test_pred,
                        "cycle": (predict_any(name, model, d["val_X"]), predict_any(name, model, d["test_X_all"]))}
        test_preds[name], cycle_preds[name], selected[name] = best["test_pred"], best["cycle"], best["seed"]

    # ---- 4. save
    by_run = pd.DataFrame(all_rows)
    by_run.to_csv(out_dir / "metrics_by_run.csv", index=False)
    summary = (by_run.groupby(["model", "split", "truth"])[["MAE", "RMSE", "PHM08"]]
               .agg(["mean", "std"]).round(3))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(out_dir / "metrics_summary.csv", index=False)

    last = test_meta_last[["unit", "cycle", "rul_true"]].copy()
    for name, pred in test_preds.items():
        last[f"pred_{name}"] = pred
    last.to_csv(out_dir / "predictions_test_last.csv", index=False)

    val_part = d["val_meta"][["unit", "cycle", "rul"]].rename(columns={"rul": "rul_true"})
    val_part.insert(0, "split", "validation")
    test_part = d["test_meta_all"][["unit", "cycle"]].copy()
    test_part.insert(0, "split", "test")
    test_part["rul_true"] = np.nan                                   # NO ground truth before the last cycle
    final_rows = test_part.index.isin(d["test_meta_all"].groupby("unit")["cycle"].idxmax())
    test_part.loc[final_rows, "rul_true"] = last["rul_true"].to_numpy()  # official label, last cycle only
    per_cycle = pd.concat([val_part, test_part], ignore_index=True)
    for name, (val_pred, test_pred_all) in cycle_preds.items():
        per_cycle[f"pred_{name}"] = np.concatenate([val_pred, test_pred_all])
    per_cycle.to_csv(out_dir / "predictions_per_cycle.csv", index=False)

    info = {"dataset": config.DATASET, "window_length": best_L, "rul_cap_used_for_training": config.RUL_CAP if use_cap else None,
            "feature_cols": d["feature_cols"], "dropped_cols": d["dropped_cols"], "train_engine_ids": d["train_ids"],
            "val_engine_ids": d["val_ids"], "seeds": seeds, "selected_seed_by_validation": selected,
            "split_seed": config.SEED, "max_epochs": max_epochs, "quick_mode": quick,
            "torch_version": torch.__version__, "runtime_seconds": round(time.time() - start_time)}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved results to {out_dir}  (total {time.time() - start_time:.0f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny smoke test")
    main(parser.parse_args().quick)
