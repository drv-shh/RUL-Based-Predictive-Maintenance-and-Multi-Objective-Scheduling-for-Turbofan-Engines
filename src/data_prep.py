"""Load and prepare NASA C-MAPSS data for RUL prediction.

What this file does (in order):
  1. load train / test / official test-RUL files
  2. label training engines:  RUL = T_i - t        (Step 5, 5.4.1)
  3. drop constant columns (decided from TRAINING data only)
  4. split the training ENGINES into train / validation (no engine appears in both)
  5. fit the min-max scaler on the train-split engines ONLY (no leakage)
  6. cut sliding windows; the window at cycle t only uses cycles <= t

Run a quick self-check:   python src/data_prep.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

SETTING_COLS = ["set1", "set2", "set3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMN_NAMES = ["unit", "cycle"] + SETTING_COLS + SENSOR_COLS


# ----------------------------------------------------------------- loading
def load_raw(dataset, split):
    """split is 'train' or 'test'. Returns one row per (engine, cycle)."""
    path = config.RAW_DIR / f"{split}_{dataset}.txt"
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)


def load_test_rul(dataset):
    """Official RUL at the LAST observed cycle of each test engine (index = engine id)."""
    values = pd.read_csv(config.RAW_DIR / f"RUL_{dataset}.txt", header=None)[0].to_numpy()
    test_units = sorted(load_raw(dataset, "test")["unit"].unique())
    assert len(values) == len(test_units), "RUL file and test file disagree on engine count"
    return pd.Series(values, index=test_units, name="rul_true")  # row k <-> k-th engine


def add_rul_labels(train_df, cap):
    """RUL = T_i - t (T_i = last cycle of the engine). Also adds the capped target."""
    out = train_df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last_cycle - out["cycle"]
    out["rul_capped"] = out["rul"].clip(upper=cap)
    return out


# ----------------------------------------------------------------- feature choice
def find_constant_columns(train_df, max_unique):
    """Columns with (almost) no distinct values carry no degradation information."""
    candidates = SETTING_COLS + SENSOR_COLS
    unique_counts = train_df[candidates].nunique()
    return list(unique_counts[unique_counts <= max_unique].index)


def split_engines(engine_ids, val_fraction, seed):
    """Random split of engine ids (not rows) into train and validation lists."""
    ids = np.array(sorted(engine_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = int(round(len(ids) * val_fraction))
    return sorted(ids[n_val:].tolist()), sorted(ids[:n_val].tolist())


# ----------------------------------------------------------------- scaling
def fit_scaler(train_split_df, feature_cols, n_conditions, seed):
    """Min-max scaler fitted on the train-split engines only.

    n_conditions == 1 (FD001, FD003): one min/max per feature.
    n_conditions  > 1 (FD002, FD004): sensors are scaled separately inside each
    operating condition (found with k-means on the 3 settings), as the paper does.
    """
    scaler = {"features": feature_cols, "n_conditions": n_conditions, "kmeans": None}
    if n_conditions > 1:
        scaler["kmeans"] = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed)
        scaler["kmeans"].fit(train_split_df[SETTING_COLS])
    labels = _condition_labels(train_split_df, scaler)
    mins, maxs = {}, {}
    for c in range(max(n_conditions, 1)):
        part = train_split_df.loc[labels == c, feature_cols]
        mins[c], maxs[c] = part.min(), part.max()
    scaler["min"], scaler["max"] = mins, maxs
    return scaler


def _condition_labels(df, scaler):
    if scaler["kmeans"] is None:
        return np.zeros(len(df), dtype=int)
    return scaler["kmeans"].predict(df[SETTING_COLS])


def apply_scaler(df, scaler):
    """Return a copy of df with the scaler's feature columns scaled to ~[0, 1]."""
    out = df.copy()
    labels = _condition_labels(df, scaler)
    feats = scaler["features"]
    out[feats] = out[feats].astype(float)   # some raw columns are integers
    for c in range(max(scaler["n_conditions"], 1)):
        rows = labels == c
        span = (scaler["max"][c] - scaler["min"][c]).replace(0, 1.0)
        out.loc[rows, feats] = (df.loc[rows, feats] - scaler["min"][c]) / span
    return out


# ----------------------------------------------------------------- windows
def windows_for_engine(values, window_length):
    """All windows of one engine. Window t covers cycles t-L+1..t (front-padded
    with the first row when t < L-1). Shape: (n_cycles, L, n_features)."""
    first_rows = np.repeat(values[:1], window_length - 1, axis=0)
    padded = np.vstack([first_rows, values])
    index = np.arange(len(values))[:, None] + np.arange(window_length)[None, :]
    return padded[index]


def make_windows(scaled_df, feature_cols, window_length, label_cols=()):
    """Windows for every cycle of every engine in scaled_df.

    Returns X (n, L, F), meta (unit, cycle, plus any label columns) as a DataFrame.
    """
    x_parts, meta_parts = [], []
    for unit, engine_df in scaled_df.groupby("unit"):
        engine_df = engine_df.sort_values("cycle")
        x_parts.append(windows_for_engine(engine_df[feature_cols].to_numpy(dtype=np.float32), window_length))
        meta_parts.append(engine_df[["unit", "cycle", *label_cols]])
    return np.concatenate(x_parts), pd.concat(meta_parts, ignore_index=True)


# ----------------------------------------------------------------- one-call preparation
def prepare(dataset=None, window_length=None, cap=None, seed=None):
    """Everything the models need. Nothing here looks at test labels except to store them."""
    dataset = dataset or config.DATASET
    window_length = window_length or config.WINDOW_LENGTH
    cap = cap or config.RUL_CAP
    seed = config.SEED if seed is None else seed

    train_raw = add_rul_labels(load_raw(dataset, "train"), cap)
    test_raw = load_raw(dataset, "test")
    test_rul = load_test_rul(dataset)

    train_ids, val_ids = split_engines(train_raw["unit"].unique(), config.VAL_FRACTION, seed)
    train_split = train_raw[train_raw["unit"].isin(train_ids)]
    val_split = train_raw[train_raw["unit"].isin(val_ids)]

    # feature choice and scaler: TRAIN-SPLIT engines only
    constant_cols = find_constant_columns(train_split, config.CONSTANT_FEATURE_MAX_UNIQUE)
    feature_cols = [c for c in SETTING_COLS + SENSOR_COLS if c not in constant_cols]
    scaler = fit_scaler(train_split, feature_cols, config.N_OPERATING_CONDITIONS[dataset], seed)

    labels = ["rul", "rul_capped"]
    data = {"dataset": dataset, "window_length": window_length, "cap": cap,
            "feature_cols": feature_cols, "dropped_cols": constant_cols, "scaler": scaler,
            "train_ids": train_ids, "val_ids": val_ids, "test_rul": test_rul}
    data["train_X"], data["train_meta"] = make_windows(apply_scaler(train_split, scaler), feature_cols, window_length, labels)
    data["val_X"], data["val_meta"] = make_windows(apply_scaler(val_split, scaler), feature_cols, window_length, labels)
    # test: windows at EVERY cycle (for trend plots); the official label belongs to the LAST cycle only
    data["test_X_all"], data["test_meta_all"] = make_windows(apply_scaler(test_raw, scaler), feature_cols, window_length)
    last_rows = data["test_meta_all"].groupby("unit")["cycle"].idxmax().to_numpy()
    data["test_X_last"] = data["test_X_all"][last_rows]
    data["test_meta_last"] = data["test_meta_all"].loc[last_rows].reset_index(drop=True)
    data["test_meta_last"]["rul_true"] = test_rul.loc[data["test_meta_last"]["unit"]].to_numpy()
    return data


if __name__ == "__main__":
    d = prepare()
    print(f"{d['dataset']}: kept {len(d['feature_cols'])} features, dropped {d['dropped_cols']}")
    print("train/val/test engines:", len(d["train_ids"]), len(d["val_ids"]), len(d["test_meta_last"]))
    print("window shapes  train:", d["train_X"].shape, " val:", d["val_X"].shape, " test(last):", d["test_X_last"].shape)
