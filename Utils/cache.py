import math
import re
import time
from Utils.expr.expr import prune_coeffs
import numpy as np
import h5py
import pickle
from Utils.expr.expr import cot, coth
from Utils.reward import RewardMetrics
from Utils.metric import Metrics


class EvalCache:
    def __init__(self, save_to_file=False, load_from_file=False):
        self.eec = EvalExprCache()
        self.ehc = EvalHashCache(save_to_file, load_from_file)

    def open_file(self, file_path=None):
        self.ehc.open_file(file_path)

    def get(self, c_hash, expr, ind_expr=None):
        ans = self.ehc.get(c_hash)
        if ans[0]:
            return ans
        expr_str = str(expr)

        if 'zoo' in expr_str or 'nan' in expr_str or 'oo' in expr_str:
            return self.set_encountered_invalid(c_hash, expr_str, 0.0, ind_expr)

        expr_str_prune = prune_coeffs(expr_str)
        if expr_str_prune is None:
            return self.set_encountered_invalid(c_hash, expr_str, 0.0, ind_expr)

        if ind_expr is not None:
            ans = self.eec.get(expr_str_prune + " " + str(ind_expr))
        else:
            ans = self.eec.get(expr_str_prune)

        if ans[0]:
            return ans

        return False, None

    def set(self, c_hash, expr_str, eval_expr, rew_met, contain_var, nc, discover_time, ind_expr=None):
        self.ehc.set(c_hash, expr_str, eval_expr, rew_met, contain_var, nc, time.monotonic() - discover_time)

        if ind_expr is not None:
            self.eec.set(expr_str + " " + str(ind_expr), expr_str, eval_expr, rew_met, contain_var, nc, time.monotonic() - discover_time)
        else:
            self.eec.set(expr_str, expr_str, eval_expr, rew_met, contain_var, nc, time.monotonic() - discover_time)

    def set_encountered_invalid(self, c_hash, expr_str, discover_time, ind_expr=None):
        rew_met = RewardMetrics(reward=0.0, reward_c=0.0, metrics=Metrics(nrmse=1e999, mse=1e999, r2=-1e999, is_close_95=0, is_close_mean=0.0))
        if ind_expr is not None:
            self.eec.set(expr_str + " " + str(ind_expr), expr_str, None, rew_met, False, 0, time.monotonic() - discover_time)
        else:
            self.eec.set(expr_str, expr_str, None, rew_met, False, 0, time.monotonic() - discover_time)

        self.ehc.set(c_hash, expr_str, None, rew_met, False, 0, time.monotonic() - discover_time)
        return self.ehc.get(c_hash)

    def clear(self):
        self.eec.clear()
        self.ehc.clear()


class EvalExprCache:
    def __init__(self):
        self.cache = {}

    def set(self, expr_str_k, expr_str_v, eval_expr, rew_met, contain_var, nc, discover_time):
        self.cache[expr_str_k] = EvalCacheEntry(expr_str_v, eval_expr, rew_met, contain_var, nc, time.monotonic() - discover_time)

    def get(self, expr_str):
        ans = self.cache.get(expr_str, -1)
        if ans != -1:
            return True, ans
        else:
            return False, None

    def clear(self):
        self.cache.clear()


class EvalHashCache:
    def __init__(self, save_to_file=False, load_from_file=False):
        self.cache = {}
        self.save_to_file = save_to_file
        self.load_from_file = load_from_file
        self.file = None

    def open_file(self, file_path):
        if file_path:
            self.file = h5py.File(file_path, "a")

    def get(self, c_hash):
        ans = self.cache.get(c_hash, -1)
        if ans != -1:
            return True, ans
        else:
            if self.load_from_file:
                if str(c_hash) in self.file:
                    blob = self.file[str(c_hash)][()].tobytes()
                    content = pickle.loads(blob)
                    self.cache[c_hash] = content
                    return True, content
            return False, None

    def set(self, c_hash, expr_str, eval_expr, rew_met, contain_var, nc, discover_time):
        content = EvalCacheEntry(expr_str, eval_expr, rew_met, contain_var, nc, time.monotonic() - discover_time)
        self.cache[c_hash] = content
        if self.save_to_file:
            blob = pickle.dumps(content)
            self.file.create_dataset(str(c_hash), data=np.void(blob))

    def clear(self):
        self.cache.clear()
        if self.file:
            self.file.close()


class EvalCacheEntry:
    def __init__(self, expr, eval_expr, rew_met, contain_var, nc, time_discovered):
        self.expr = expr
        self.eval_expr = eval_expr
        self.contain_var = contain_var
        self.nc = nc

        self.train = rew_met
        self.test = None
        self.time_discovered = time_discovered

    def set_test_values(self, rew_met):
        self.test = rew_met


class FoundExprCache:
    def __init__(self):
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def set(self, expr_ind, expr_dep, graph):
        self.cache[(expr_ind.expr, expr_dep.expr)] = (expr_ind, expr_dep, graph)


class SampleCache:
    def __init__(self, mode, tdq, max_samples=0):
        self.cache = {}
        self.mode = mode
        self.tdq = tdq
        self.max_samples = max_samples

    def clear(self):
        self.cache.clear()

    def add(self, expr_pair, points_ind, points_dep, graph, reward, n_c):
        if len(self.cache) < self.max_samples:
            self.cache[expr_pair] = [points_ind, points_dep, graph, reward, n_c]
        if self.max_samples == 0:
            self.cache[expr_pair] = [points_ind, points_dep, graph, reward, n_c]

    def submit_samples(self, out_dim):
        if self.tdq is not None:
            data = {}
            data['type'] = self.mode
            data['sub_type'] = 'reward'
            data['data'] = []
            dummy_actions = [np.ones(out_dim + 1)]

            if self.mode == 'eval':
                for _, state in self.cache.items():
                    data['data'].append({'points_ind': state[0], 'points_dep': state[1], 'graph': state[2], 'reward': state[3],
                                         'n_c': state[4]})
            else:
                for _, state in self.cache.items():
                    data['data'].append({'points_ind': state[0], 'points_dep': state[1], 'graph': state[2], 'reward': state[3],
                                         'actions': state[4] * dummy_actions})

            if len(data['data']) > 0:
                self.tdq.put(data)


class RewardTrainSample:
    def __init__(self, points_ind, points_dep, graph, action, mask, len, reward):
        self.points_ind = points_ind
        self.points_dep = points_dep
        self.graph = graph
        self.action = action
        self.mask = mask
        self.len = len
        self.reward = reward


class RewardEvalSample:
    def __init__(self, points_ind, points_dep, graph, reward, nc):
        self.points_ind = points_ind
        self.points_dep = points_dep
        self.graph = graph
        self.nc = nc
        self.reward = reward


class GlobalExpressionEvaluationCache:
    def __init__(self, mem_size):
        self.func_cache = {}
        self.usage_count = {}
        self.local_cache = {}
        self.mem_size = mem_size
        self.base_env = {
            'sqrt': np.sqrt, 'exp': np.exp, 'log': np.log,
            'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'Abs': np.abs,
            'abs': np.abs, 'asin': np.arcsin, 'acos': np.arccos, 'atan': np.arctan,
            'pi': np.pi, 'e': np.e, 'PI': np.pi, 'E': np.e, 'cot': cot, 'coth': coth,
            'pow': np.power, 'zoo': float('inf'), 'I': 1j, 'cosh': np.cosh, 'sinh': np.sinh,
            'tanh': np.tanh, 'inf': float('inf')
        }

    def make_callable(self, expr_str, coeff_names):
        """
        Compile expr_str into a specialized Python function once,
        avoiding eval/local_dict overhead during repeated calls.
        """

        # Build argument list: f(X, Coeff1, Coeff2, ...)
        arglist = ",".join(["x_1"] + coeff_names)

        # Generate function source
        # We keep np and math in the namespace so things like np.sin work
        src = f"def f({arglist}):\n    return {expr_str}"

        # Compile once into a namespace
        ns = {"np": np, "math": math}
        ns.update(self.base_env)

        exec(src, ns)

        # Grab the compiled function
        f_raw = ns["f"]

        # Wrap so we can still call with (X, coeff_array)
        def f(X, coeffs):
            try:
                return f_raw(X, *coeffs)
            except Exception:
                return None

        return f

    def get_callable(self, expr_str):
        coeff_names = sorted(set(re.findall(r'Coeff\d+', expr_str)))
        key = (expr_str, tuple(coeff_names))
        if key in self.func_cache:
            self.usage_count[key] += 1
        else:
            if len(self.func_cache) >= self.mem_size:
                lfu_key = min(self.usage_count, key=self.usage_count.get)
                del self.func_cache[lfu_key]
                del self.usage_count[lfu_key]

            self.func_cache[key] = self.make_callable(expr_str, coeff_names)
            self.usage_count[key] = 1

        return self.func_cache[key], coeff_names


class StateIdHashCache:
    def __init__(self):
        self.hash_id_table = {}
        self.next_id = 0

    def get_id_from_hash(self, state_hash):
        if state_hash not in self.hash_id_table:
            self.hash_id_table[state_hash] = self.next_id
            self.next_id += 1
        return self.hash_id_table[state_hash]

    def get_exists_from_hash(self, state_hash):
        if state_hash not in self.hash_id_table:
            return False
        return True

    def get_ids_from_hashes(self, state_hashes):
        state_ids = [(i, k, self.hash_id_table[k]) for i, k in enumerate(state_hashes) if k in self.hash_id_table]
        return state_ids

    def reset(self):
        self.hash_id_table.clear()
        self.next_id = 0


class NNCache:
    def __init__(self, save_to_file=False, load_from_file=False):
        self.inference_state_memory = StateIdHashCache()
        self.expand_state_memory = StateIdHashCache()
        self.inference_buffer = []
        self.expand_buffer_priors = []
        self.expand_buffer_result = []
        self.save_to_file = save_to_file
        self.load_from_file = load_from_file
        self.inference_file = None
        self.expand_file = None

    def open_file(self, file_path_inference=None, file_path_expand=None):
        if file_path_inference:
            self.inference_file = h5py.File(file_path_inference, "a")
        if file_path_expand:
            self.expand_file = h5py.File(file_path_expand, "a")

    def get_inference_from_hash(self, state_hash):
        exists = True
        state_id = self.inference_state_memory.get_id_from_hash(state_hash)
        if len(self.inference_buffer) <= state_id:
            if self.load_from_file:
                if str(state_hash) in self.inference_file:
                    blob = self.inference_file[str(state_hash)][()].tobytes()
                    content = pickle.loads(blob)
                    self.inference_buffer.append(content)
                    return state_id,  self.inference_buffer[state_id], True
            self.inference_buffer.append(None)
            exists = False
        return state_id, self.inference_buffer[state_id], exists

    def set_inference_from_hash(self, state_hash, reward):
        state_id = self.inference_state_memory.get_id_from_hash(state_hash)
        self.inference_buffer[state_id] = reward
        if self.save_to_file and str(state_hash) not in self.inference_file:
            blob = pickle.dumps(reward)
            self.inference_file.create_dataset(str(state_hash), data=np.void(blob))

    def get_inference_exists_from_hash(self, state_hash):
        return self.inference_state_memory.get_exists_from_hash(state_hash)

    def get_expand_from_hash(self, state_hash):
        exists = True
        state_id = self.expand_state_memory.get_id_from_hash(state_hash)
        if len(self.expand_buffer_priors) <= state_id:
            if self.load_from_file:
                if str(state_hash) in self.expand_file:
                    blob = self.expand_file[str(state_hash)][()].tobytes()
                    content = pickle.loads(blob)
                    self.expand_buffer_priors.append(content)
                    self.expand_buffer_result.append(None)
                    return state_id, self.expand_buffer_priors[state_id], None, True
            self.expand_buffer_priors.append(None)
            self.expand_buffer_result.append(None)
            exists = False
        return state_id, self.expand_buffer_priors[state_id], self.expand_buffer_result[state_id], exists

    def set_expand_from_hash(self, state_hash, priors):
        state_id = self.expand_state_memory.get_id_from_hash(state_hash)
        self.expand_buffer_priors[state_id] = priors
        if self.save_to_file and str(state_hash) not in self.expand_file:
            blob = pickle.dumps(priors)
            self.expand_file.create_dataset(str(state_hash), data=np.void(blob))

    def reset(self):
        self.inference_state_memory.reset()
        self.expand_state_memory.reset()
        self.inference_buffer.clear()
        self.expand_buffer_priors.clear()
        self.expand_buffer_result.clear()
        if self.inference_file:
            self.inference_file.close()
        if self.expand_file:
            self.expand_file.close()


class MCTSStateMemory:
    def __init__(self):
        # Axis 0: State
        # Axis 1: Type
        # Axis 3: Operator

        self.int_memory_l = []
        self.float_memory_l = []

    def get_state(self, state_id):
        return self.int_memory_l[state_id], self.float_memory_l[state_id]

    def get_visits(self, state_id=None):
        if state_id is None:
            return np.stack([mem[0] for mem in self.int_memory_l], axis=0)
        return self.int_memory_l[state_id][0]

    def get_untried_ops(self, state_id=None):
        if state_id is None:
            return np.stack([mem[1] for mem in self.int_memory_l], axis=0)
        return self.int_memory_l[state_id][1]

    def get_blocked_ops(self, state_id=None):
        if state_id is None:
            return np.stack([mem[2] for mem in self.int_memory_l], axis=0)
        return self.int_memory_l[state_id][2]

    def get_available_ops(self, state_id=None):
        if state_id is None:
            return np.stack([mem[3] for mem in self.int_memory_l], axis=0)
        return self.int_memory_l[state_id][3]

    def get_policy(self, state_id=None):
        if state_id is None:
            return np.stack([mem[0] for mem in self.float_memory_l], axis=0).copy()
        return self.float_memory_l[state_id][0].copy()

    def get_max_rewards(self, state_id=None):
        if state_id is None:
            return np.stack([mem[1] for mem in self.float_memory_l], axis=0)
        return self.float_memory_l[state_id][1]

    def get_mean_rewards(self, state_id=None, op=None):
        if state_id is None:
            return np.stack([mem[2] for mem in self.float_memory_l], axis=0)
        if op is None:
            return self.float_memory_l[state_id][2]
        return self.float_memory_l[state_id][2, op]

    def create_new_state(self, state_id, avail_ops):
        ops = np.asarray(avail_ops, dtype=np.int32)
        n_ops = ops.shape[0]

        int_mem = np.zeros((4, n_ops), dtype=np.int32)
        float_mem = np.zeros((3, n_ops), dtype=np.float32)
        int_mem[1:4] = ops

        if state_id == len(self.int_memory_l):
            self.int_memory_l.append(int_mem)
            self.float_memory_l.append(float_mem)
        else:
            self.int_memory_l[state_id] = int_mem
            self.float_memory_l[state_id] = float_mem

    def add_visits(self, state_id, op, value):
        self.int_memory_l[state_id][0, op] += value

    def set_untried_ops(self, state_id, value, op=None):
        if op is not None:
            self.int_memory_l[state_id][1, op] = value
        else:
            self.int_memory_l[state_id][1] = value

    def set_blocked_ops(self, state_id, op, value):
        if op is not None:
            self.int_memory_l[state_id][2, op] = value
        else:
            self.int_memory_l[state_id][2] = value

    def set_avail_ops(self, state_id, value):
        self.int_memory_l[state_id][3] = value

    def set_policy(self, state_id, value):
        self.float_memory_l[state_id][0] = value

    def set_max_reward(self, state_id, op, value):
        self.float_memory_l[state_id][1, op] = max(self.float_memory_l[state_id][1, op], value)

    def set_mean_reward(self, state_id, op, value):
        self.float_memory_l[state_id][2, op] = value

    def update_mean_reward(self, state_id, op, reward):
        visits = self.int_memory_l[state_id][0, op]
        mean = self.float_memory_l[state_id][2, op]

        self.float_memory_l[state_id][2, op] += (reward - mean) / visits

    def reset(self):
        self.int_memory_l.clear()
        self.float_memory_l.clear()