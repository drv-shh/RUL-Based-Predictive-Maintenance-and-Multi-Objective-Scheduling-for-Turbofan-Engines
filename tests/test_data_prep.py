"""Tests for src/data_prep.py.   Run:  python -m pytest tests/test_data_prep.py -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_prep as dp
import config


def test_engine_counts_match_paper_table1():
    # Table 1 of the paper: train / test engines per sub-dataset
    expected = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}
    for name, (n_train, n_test) in expected.items():
        assert dp.load_raw(name, "train")["unit"].nunique() == n_train
        assert dp.load_raw(name, "test")["unit"].nunique() == n_test
        assert len(dp.load_test_rul(name)) == n_test


def test_rul_labels_follow_T_minus_t():
    df = dp.add_rul_labels(dp.load_raw("FD001", "train"), cap=125)
    engine = df[df["unit"] == 1]
    assert engine["rul"].iloc[-1] == 0                                  # failure cycle
    assert engine["rul"].iloc[0] == engine["cycle"].max() - 1           # first cycle t=1
    assert (engine["rul_capped"] <= 125).all() and engine["rul"].max() > 125  # cap only on the capped column


def test_split_is_by_engine_and_disjoint():
    d = dp.prepare()
    assert set(d["train_ids"]).isdisjoint(d["val_ids"])
    assert set(d["train_meta"]["unit"]) == set(d["train_ids"])
    assert set(d["val_meta"]["unit"]) == set(d["val_ids"])
    assert len(d["train_ids"]) + len(d["val_ids"]) == 100


def test_scaler_uses_train_split_only():
    d = dp.prepare()
    raw = dp.load_raw("FD001", "train")
    train_rows = raw[raw["unit"].isin(d["train_ids"])]
    # the stored min/max must equal the train-split min/max, and differ from the all-engine max somewhere
    assert np.allclose(d["scaler"]["min"][0], train_rows[d["feature_cols"]].min())
    assert np.allclose(d["scaler"]["max"][0], train_rows[d["feature_cols"]].max())
    all_max = raw[d["feature_cols"]].max()
    assert (all_max > d["scaler"]["max"][0] + 1e-9).any(), "split too lucky: val engines add no new extremes"
    # train windows are inside [0,1]; validation/test may legitimately fall outside
    assert d["train_X"].min() >= -1e-6 and d["train_X"].max() <= 1 + 1e-6


def test_window_never_uses_future_cycles():
    values = np.arange(10 * 2, dtype=np.float32).reshape(10, 2)      # 10 cycles, 2 features
    windows = dp.windows_for_engine(values, window_length=4)
    changed = values.copy()
    changed[6:] += 1000                                              # corrupt cycles 7..10 (0-based 6..9)
    windows_changed = dp.windows_for_engine(changed, window_length=4)
    # windows ending at cycles 0..5 must be identical
    assert np.array_equal(windows[:6], windows_changed[:6])
    # the last row of each window is the current cycle; padding repeats the first row
    assert np.array_equal(windows[5, -1], values[5])
    assert np.array_equal(windows[0], np.repeat(values[:1], 4, axis=0))


def test_test_set_uses_final_window_and_official_label():
    d = dp.prepare()
    last = d["test_meta_last"]
    test_raw = dp.load_raw("FD001", "test")
    assert (last["cycle"].to_numpy() == test_raw.groupby("unit")["cycle"].max().to_numpy()).all()
    # engine 1's label must be the first line of RUL_FD001.txt
    first_line = int(open(config.RAW_DIR / "RUL_FD001.txt").readline())
    assert int(last.loc[last["unit"] == 1, "rul_true"].iloc[0]) == first_line
    assert d["test_X_last"].shape == (100, config.WINDOW_LENGTH, len(d["feature_cols"]))


def test_constant_columns_fd001_are_papers_list_plus_setting3():
    d = dp.prepare("FD001")
    assert set(d["dropped_cols"]) == {"set3", "s1", "s5", "s6", "s10", "s16", "s18", "s19"}


def test_multi_condition_dataset_prepares():
    d = dp.prepare("FD002")                       # 6 operating conditions -> condition-wise scaling
    assert d["scaler"]["n_conditions"] == 6
    assert d["train_X"].min() >= -1e-6 and d["train_X"].max() <= 1 + 1e-6
    assert d["test_X_last"].shape[0] == 259       # short test histories were padded, none dropped


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
