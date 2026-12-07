"""RUL evaluation metrics from Step 5, section 5.4.5.  All inputs are numpy arrays of cycles."""
import numpy as np


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def phm08_score(y_true, y_pred):
    """NASA PHM08 asymmetric score. h = predicted - true.
    h < 0 (predicted too early): exp(-h/13) - 1      h >= 0 (too late): exp(h/10) - 1
    Late predictions are punished harder. Lower is better."""
    h = y_pred - y_true
    return float(np.sum(np.where(h < 0, np.exp(-h / 13.0) - 1.0, np.exp(h / 10.0) - 1.0)))


def all_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "PHM08": phm08_score(y_true, y_pred)}
