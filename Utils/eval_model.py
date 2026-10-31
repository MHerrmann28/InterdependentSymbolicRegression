from Utils.expr.expr import expr_dict
from Utils.nesymres.data.data import sample_support, sample_support_dep, sample_constants
import torch as T
from copy import deepcopy
import numpy as np
import math
from Utils.metric import calc_r2
from Utils.utils import print_final_solution


def evaluate_best_model(cfg, data, best_model, mode='iid'):
    N = 10_000
    eval_points_ind, eval_points_dep = generate_test_points(cfg, data, N, mode)

    support_ind_dep = T.cat([eval_points_ind, eval_points_dep[1:2]], dim=1)
    ind_const = sample_constants(data[3][0][0], 2 * N, cfg.ind.dataset_val)
    dep_const = sample_constants(data[3][0][1], N, cfg.dep.dataset_val)

    input_lambdi_ind = T.cat([support_ind_dep, ind_const], dim=0)
    true_vals_ind_dep = data[3][0][0].code(*input_lambdi_ind)
    true_vals_ind = true_vals_ind_dep[:N].squeeze()
    true_vals_ind_dep = true_vals_ind_dep[N:]

    support_dep = T.cat([T.unsqueeze(true_vals_ind_dep, dim=0), support_ind_dep[:, N:]],
                        dim=0)
    input_lambdi_dep = T.cat([support_dep, dep_const], dim=0)
    true_vals_dep = data[3][0][1].code(*input_lambdi_dep).squeeze()

    if isinstance(best_model[0], str) and isinstance(best_model[1], str):
        c_ind, r2_ind = calc_evaluation_values(best_model[0], true_vals_ind.numpy(),
                                               eval_points_ind.squeeze().numpy())
        c_dep, r2_dep = calc_evaluation_values(best_model[1], true_vals_dep.numpy(),
                                               support_ind_dep[:, N:].squeeze().numpy(),
                                               ind_expr=best_model[0])
    else:
        c_ind, r2_ind = calc_evaluation_values(best_model[0].eval_expr, true_vals_ind.numpy(),
                                                    eval_points_ind.squeeze().numpy())
        c_dep, r2_dep = calc_evaluation_values(best_model[1].eval_expr, true_vals_dep.numpy(),
                                               support_ind_dep[:, N:].squeeze().numpy(),
                                               ind_expr=best_model[0].eval_expr)

    if r2_ind < -1.0:
        r2_ind = -1.0
    if r2_dep < -1.0:
        r2_dep = -1.0

    return {"C": c_ind, "R2": r2_ind}, {"C": c_dep, "R2": r2_dep}


def generate_test_points(cfg, data, N, mode):
    if mode == 'iid':
        eval_points_ind = sample_support(data[3][0][0], N, cfg.ind.dataset_val)
        eval_points_dep = sample_support_dep(data[3][0][1], N, cfg.dep.dataset_val)
    else:
        lo_ind = data[3][0][0].support[0]
        hi_ind = data[3][0][0].support[1]
        lo_dep = data[3][0][1].support[0]
        hi_dep = data[3][0][1].support[1]

        ind_len = hi_ind - lo_ind
        dep_len = hi_dep - lo_dep

        new_lo_ind = lo_ind - ind_len
        new_hi_ind = hi_ind + ind_len
        new_lo_dep = lo_dep - dep_len
        new_hi_dep = hi_dep + dep_len

        tmp_ind_eq = deepcopy(data[3][0][0])
        tmp_dep_eq = deepcopy(data[3][0][1])
        tmp_ind_eq.support = (new_lo_ind, new_hi_ind)
        tmp_dep_eq.support = (new_lo_dep, new_hi_dep)

        eval_points_ind = sample_support(tmp_ind_eq, N, cfg.ind.dataset_val)
        eval_points_dep = sample_support_dep(tmp_dep_eq, N, cfg.dep.dataset_val)

    return eval_points_ind, eval_points_dep


def calc_evaluation_values(expr_pred, true_vals, points, ind_expr=None):
    if ind_expr is not None:
        expr_pred = expr_pred.replace("x_0", f'({ind_expr})')

    local_dict = expr_dict(points)

    pred_vals = eval(expr_pred, {"np": np, "math": math, "__builtins__": {}}, local_dict)

    pred_vals = pred_vals.astype(np.float64)
    true_vals = true_vals.astype(np.float64)

    is_close = np.isclose(true_vals, pred_vals, rtol=0.05, atol=1e-3, equal_nan=True).mean()

    mask = ~np.isnan(true_vals) & ~np.isinf(true_vals)
    y_true, y_pred = true_vals[mask], pred_vals[mask]
    replace_prediction_idxs = np.isnan(y_pred) | np.isinf(y_pred)
    y_pred[replace_prediction_idxs] = 0.0

    R2 = calc_r2(y_true, y_pred)
    return is_close, R2


def get_best_model(all_models):
    best_model = None
    all_models = dict(sorted(all_models.items(), key=lambda item: item[1][3]['nrmse']))
    if len(all_models) > 0:
        best_model = all_models[list(all_models.keys())[0]]
    return all_models, best_model


def eval_print_iid_ood(cfg, data, best_model, name, mode='both'):
    ind_iid = dep_iid = ind_ood = dep_ood = {"C": 0.0, "R2": 0.0}
    if best_model is not None:
        if mode == "both" or mode == "iid":
            ind_iid, dep_iid = evaluate_best_model(cfg, data, best_model, mode='iid')
            print_final_solution(ind_iid, dep_iid, best_model, name)
        if mode == "both" or mode == "ood":
            ind_ood, dep_ood = evaluate_best_model(cfg, data, best_model, mode='ood')
            print_final_solution(ind_ood, dep_ood, best_model, name)
    return {"iid": {"ind": ind_iid, "dep": dep_iid}, "ood": {"ind": ind_ood, "dep": dep_ood}}


def eval_print_final_solutions(cfg, data, mode, best_model_combined, best_model_mcts, best_model_rollout):
    if mode == "test":
        bmc_iid_ood = eval_print_iid_ood(cfg, data, best_model_combined, "Combined")
        bmm_iid_ood = eval_print_iid_ood(cfg, data, best_model_mcts, "MCTS")
        bmr_iid_ood = eval_print_iid_ood(cfg, data, best_model_rollout, "Rollout")
        return bmc_iid_ood, bmm_iid_ood, bmr_iid_ood
    elif mode == "eval":
        bmc_iid = eval_print_iid_ood(cfg, data, best_model_combined, "Combined", "iid")
        bmm_iid = eval_print_iid_ood(cfg, data, best_model_mcts, "MCTS", "iid")
        bmr_iid = eval_print_iid_ood(cfg, data, best_model_rollout, "Rollout", "iid")
        return bmc_iid, bmm_iid, bmr_iid
    else:
        if best_model_combined is not None:
            print_final_solution(None, None, best_model_combined, "Combined")
        if best_model_mcts is not None:
            print_final_solution(None, None, best_model_mcts, "MCTS")
        if best_model_rollout is not None:
            print_final_solution(None, None, best_model_rollout, "Rollout")
        return None, None, None
