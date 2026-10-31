from dataclasses import dataclass
import numpy as np
import math
from Utils.metric import calc_r2, calc_nrmse, calc_mse, calc_is_close
from Utils.metric import Metrics


def calc_shaped_reward(solo_reward, pair_reward, alpha=0.5):
    return alpha * solo_reward + (1 - alpha) * pair_reward


def calc_shared_reward(reward_ind, reward_dep, gamma=0.5):
    return gamma * reward_ind * reward_dep + (1 - gamma) * (reward_ind + reward_dep) / 2


def share_shaped_reward(reward_ind, reward_dep, alpha_1=0.5, alpha_2=0.5, gamma=0.5):
    reward_pair = calc_shared_reward(reward_ind, reward_dep, gamma)
    reward_ind = calc_shaped_reward(reward_ind, reward_pair, alpha_1)
    reward_dep = calc_shaped_reward(reward_dep, reward_pair, alpha_2)
    return reward_ind, reward_dep


def calc_reward(y_pred, contain_var, x, y_true):
    invalid = Metrics(nrmse=1e999, is_close_95=0.0, is_close_mean=0.0, mse=1e999, r2=-1e999)
    if np.isnan(y_pred).any() or np.isinf(y_pred).any():
        return 0.0, invalid

    # from paper arxiv.org 1912.04871 & arxiv.org 2401.14424v3
    NRMSE_val = calc_nrmse(y_true, y_pred)

    # from paper arxiv.org 2401.14424v3
    var = x if contain_var else np.zeros(x.shape)
    RMSE_var = np.sqrt(np.mean((x - var) ** 2))
    range_var = np.max(x) - np.min(x)
    NRMSE_var = RMSE_var / (range_var + 1e-12)

    reward = 1.0 / (1.0 + NRMSE_val + NRMSE_var)

    if math.isnan(reward) or math.isinf(reward):
        return 0.0, invalid

    is_close_95, is_close_mean = calc_is_close(y_true, y_pred)
    mse = calc_mse(y_true, y_pred)
    r2 = calc_r2(y_true, y_pred)

    return reward, Metrics(nrmse=NRMSE_val, is_close_95=is_close_95, is_close_mean=is_close_mean, mse=mse, r2=r2)


def apply_complexity_penalty(reward, n_c, lam, use_complexity, max_expr_len):
    if not use_complexity:
        return reward
    return (reward + lam * np.exp(-n_c / max_expr_len)) / (1 + lam)


@dataclass
class RewardMetrics:
    reward: float
    reward_c: float
    metrics: Metrics
