import time
from Utils.cache import EvalCacheEntry, EvalCache, GlobalExpressionEvaluationCache
from Utils.reward import calc_reward, calc_shared_reward, RewardMetrics
from Utils.expr.expr import optimize_coeffs, process_expression_with_C
import numpy as np
import hashlib
from scipy.optimize import minimize
from Utils.expr.expr import expr_dict
import math
from Utils.metric import Metrics


class ExprEvaluator:
    def __init__(self, tol, max_expr_len_ind, max_expr_len_dep, gamma, save_to_file, load_from_file):
        self.start_time = time.monotonic()
        self.eval_cache = EvalCache(save_to_file, load_from_file)
        self.glob_eval_cache = GlobalExpressionEvaluationCache(100000)
        self.train_points_ind = None
        self.train_points_dep = None
        self.eval_points_ind = None
        self.eval_points_dep = None
        self.max_expr_len_ind = max_expr_len_ind
        self.max_expr_len_dep = max_expr_len_dep
        self.gamma = gamma
        self.tol = tol

    def update_data(self, train_points_ind, eval_points_ind, train_points_dep, eval_points_dep):
        self.start_time = time.monotonic()
        self.train_points_ind = train_points_ind
        self.train_points_dep = train_points_dep
        self.eval_points_ind = eval_points_ind
        self.eval_points_dep = eval_points_dep
        self.eval_cache.clear()

    def evaluate_expr(self, expr_str, n_c, c_hash, ind_expr=None, use_complexity=True, lam=0.1):
        """
        Evaluates the expression and solving for unknown coefficients
        :param tree: current tree
        :param ind_expr: None if independent mcts, else expression of independent mcts
        :return: reward, final_expr, pred_vals, rmse
        """
        expr_str_or = expr_str
        ind_expr_str = None
        ind_eval_expr = None
        if ind_expr is not None:
            ind_expr_str = ind_expr.expr
            ind_eval_expr = ind_expr.eval_expr

        if not ('zoo' in expr_str or 'nan' in expr_str):
            x, y = self._set_target(ind_expr)
            c_len = expr_str.count("Coeff")
            contain_var = self._check_contain_var(expr_str, ind_expr)

            if ind_expr is not None:
                expr_str = expr_str.replace("x_0", f'({ind_eval_expr})')
                if 'zoo' in expr_str or 'nan' in expr_str:
                    return self._invalid_eval_result(c_hash, expr_str_or, ind_expr_str)

            if c_len == 0:
                f, _ = self.glob_eval_cache.get_callable(expr_str)
                pred_vals = f(x, [])

                if not self._check_predictions(pred_vals):
                    rew_met = self._calc_metrics(pred_vals, x, y, contain_var, n_c, lam, use_complexity)
                    self.eval_cache.set(c_hash, expr_str_or, expr_str_or, rew_met, contain_var, n_c, self.start_time, ind_expr_str)
                    return EvalCacheEntry(expr_str_or, expr_str_or, rew_met, contain_var, n_c, time.monotonic() - self.start_time)
            else:
                expr_str = expr_str.replace('Coeff', 'PPP')
                symbols = {}
                for i in range(1, c_len + 1):
                    expr_str = expr_str.replace('PPP', f'Coeff{i}', 1)
                    symbols[i] = f'Coeff{i}'

                f, coeff_names = self.glob_eval_cache.get_callable(expr_str)
                x0 = np.random.randn(c_len)
                initial_error = optimize_coeffs(f, coeff_names, x, y, x0)
                if initial_error <= 1e900:
                    best_result = self._solve_coeffs(expr_str, c_len, f, coeff_names, x, y)

                    if best_result is not None:
                        optimized_c = best_result.x
                        final_expr, _ = process_expression_with_C(expr_str, optimized_c)

                        f, coeff_names = self.glob_eval_cache.get_callable(expr_str)
                        pred_vals = f(x, optimized_c)

                        if not self._check_predictions(pred_vals):
                            rew_met = self._calc_metrics(pred_vals, x, y, contain_var, n_c, lam, use_complexity)

                            if np.isfinite(rew_met.reward_c):
                                expr_str_or_copy = expr_str_or
                                if ind_expr is not None:
                                    expr_str_or_copy = expr_str_or_copy.replace('Coeff', 'PPP')
                                    for i in range(1, c_len + 1):
                                        expr_str_or_copy = expr_str_or_copy.replace('PPP', f'Coeff{i}', 1)
                                    final_expr, _ = process_expression_with_C(expr_str_or_copy, optimized_c)

                                self.eval_cache.set(c_hash, expr_str_or, final_expr, rew_met, contain_var, n_c, self.start_time, ind_expr_str)
                                return EvalCacheEntry(expr_str_or, final_expr, rew_met, contain_var, n_c, time.monotonic() - self.start_time)

        return self._invalid_eval_result(c_hash, expr_str_or, ind_expr_str)

    def _invalid_eval_result(self, c_hash, expr_str, ind_expr_str):
        rew_met = RewardMetrics(reward=0.0, reward_c=0.0, metrics=Metrics(nrmse=1e999, mse=1e999, r2=-1e999, is_close_95=0, is_close_mean=0.0))
        self.eval_cache.set_encountered_invalid(
            c_hash, expr_str, self.start_time, ind_expr_str
        )
        return EvalCacheEntry(expr_str, expr_str, rew_met, False, 0, time.monotonic() - self.start_time)

    def _check_contain_var(self, expr_str, ind_expr):
        if ind_expr is not None:
            f_len = expr_str.count("x_0")
            if f_len > 0:
                return True
            return False
        else:
            x_len = expr_str.count("x_1")
            if x_len > 0:
                return True
            return False

    def _set_target(self, ind_expr):
        if ind_expr is None:
            x = self.train_points_ind[0].cpu().numpy()
            y = self.train_points_ind[1].cpu().numpy()
        else:
            x = self.train_points_dep[0].cpu().numpy()
            y = self.train_points_dep[1].cpu().numpy()
        return x, y

    def _set_target_eval(self, ind_expr):
        if ind_expr is None:
            x = self.eval_points_ind[0].cpu().numpy()
            y = self.eval_points_ind[1].cpu().numpy()
        else:
            x = self.eval_points_dep[0].cpu().numpy()
            y = self.eval_points_dep[1].cpu().numpy()
        return x, y

    def _calc_metrics(self, pred_vals, x, y, contain_var, n_c, lam, use_complexity):
        pred_vals = pred_vals.astype(np.float32)
        reward, metrics = calc_reward(pred_vals, contain_var, x, y)
        reward_c = self.apply_complexity_penalty(reward, n_c, lam, use_complexity)
        return RewardMetrics(reward=reward, reward_c=reward_c, metrics=metrics)

    def _check_predictions(self, pred_vals):
        if np.iscomplexobj(pred_vals):
            return True

        if pred_vals is None or not isinstance(pred_vals, np.ndarray):
            return True

        return False

    def _solve_coeffs(self, expr_str, c_len, f, coeff_names, x, y):
        best_error = float("inf")
        all_results = []
        best_result = None

        rand_seed_hash = int(hashlib.sha256(expr_str.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(rand_seed_hash)

        for _ in range(4):
            #x0 = np.random.randn(c_len)
            x0 = rng.standard_normal(c_len)
            try:
                result = minimize(lambda c: optimize_coeffs(f, coeff_names, x, y, c),
                                  x0=x0, method='Powell', tol=self.tol)
            except RuntimeError:
                continue

            all_results.append(result)
            if result.fun < best_error:
                best_error = result.fun
                best_result = result

        if best_result is None:
            best_result = all_results[0] if all_results else None

        return best_result

    def apply_complexity_penalty(self, reward, n_c, lam, use_complexity, is_dep=False):
        if not use_complexity:
            return reward

        max_expr_len = self.max_expr_len_ind if is_dep else self.max_expr_len_dep

        return (reward + lam * np.exp(-n_c / max_expr_len)) / (1 + lam)

    def calc_test_values(self, exprs):
        hit_ind = set()
        hit_count_dep = 0
        test_rewards = {}
        for e in exprs.cache:
            ind = exprs.cache[e][0]
            dep = exprs.cache[e][1]
            if 'Coeff' not in ind.eval_expr and 'Coeff' not in dep.eval_expr:
                self.calc_test_values_per_sample(ind)
                self.calc_test_values_per_sample(dep, ind)

                shared_train = {
                    'reward': calc_shared_reward(ind.train.reward_c, dep.train.reward_c, gamma=self.gamma),
                    'nrmse': calc_shared_reward(ind.train.metrics.nrmse, dep.train.metrics.nrmse, gamma=0.5),
                    'mse': calc_shared_reward(ind.train.metrics.mse, dep.train.metrics.mse, gamma=self.gamma),
                    'is_close_95': (ind.train.metrics.is_close_95 + dep.train.metrics.is_close_95) / 2
                }

                shared_test = {
                    'reward': calc_shared_reward(ind.test.reward_c, dep.test.reward_c, gamma=self.gamma),
                    'nrmse': calc_shared_reward(ind.test.metrics.nrmse, dep.test.metrics.nrmse, gamma=0.5),
                    'mse': calc_shared_reward(ind.test.metrics.mse, dep.test.metrics.mse, gamma=self.gamma),
                    'is_close_95': (ind.test.metrics.is_close_95 + dep.test.metrics.is_close_95) / 2
                }

                if ind.test.metrics.is_close_95:
                    hit_ind.add(ind.expr)
                if dep.test.metrics.is_close_95:
                    hit_count_dep += 1

                test_rewards[e] = [ind, dep, shared_train, shared_test]
        return test_rewards, len(hit_ind), hit_count_dep

    def calc_test_values_per_sample(self, final_expr, ind_expr=None):
        x, y = self._set_target_eval(ind_expr)

        expr = final_expr.eval_expr
        contain_var = final_expr.contain_var
        n_c = final_expr.nc

        if ind_expr is not None:
            expr = expr.replace("x_0", f'({ind_expr.eval_expr})')

        local_dict = expr_dict(x)

        pred_vals = eval(expr, {"np": np, "math": math, "__builtins__": {}}, local_dict)
        if not self._check_predictions(pred_vals):
            rew_met = self._calc_metrics(pred_vals, x, y, contain_var, n_c, 0.1, True)

            if np.isfinite(rew_met.reward):
                rew_met.metrics.mse += (final_expr.nc * 1e-14)
                rew_met.metrics.nrmse += (final_expr.nc * 1e-14)
                final_expr.set_test_values(rew_met)
                return
        final_expr.set_test_values(RewardMetrics(reward=0.0,
                                                 reward_c=0.0,
                                                 metrics=Metrics(nrmse=1e999,
                                                                 mse=1e999,
                                                                 is_close_95=0,
                                                                 is_close_mean=0.0,
                                                                 r2=-1e999)))
