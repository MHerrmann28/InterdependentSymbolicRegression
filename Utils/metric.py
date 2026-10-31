from dataclasses import dataclass
import numpy as np


@dataclass
class Metrics:
    nrmse: float
    is_close_95: float
    is_close_mean: float
    mse: float
    r2: float


def calc_is_close(y_true, y_pred):
    is_close = np.isclose(y_true, y_pred, rtol=0.05, atol=1e-3)
    is_close_95 = float((is_close.sum() / len(is_close)) >= 0.95)
    return is_close_95, is_close.mean()


def calc_mse(y_true, y_pred):
    return np.mean(np.square(y_true - y_pred))


def calc_nrmse(y_true, y_pred):
    # from paper arxiv.org 1912.04871 & arxiv.org 2401.14424v3
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    std_val = np.std(y_true)
    return rmse / (std_val + 1e-12)


def calc_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return r2