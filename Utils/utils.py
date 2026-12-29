import copy
import os
import glob
import shutil
from collections import OrderedDict
import numpy as np
import sympy as sp
import torch as T
import re
import time
import functools


def get_operator_arity(operator, nesyrem=False):
    if nesyrem:
        if operator in {"sqrt", "sin", "cos", "tan", "log", "exp", "abs", "acos", "asin", "atan", "cosh", "coth",
                                "ln", "sinh", "tanh"}:
            return 1
        if operator in {"add", "sub", "div", "mul", "pow"}:
            return 2
        return 0
    else:
        if operator in ['sin', 'cos', 'sqrt', 'log', 'exp', 'pow2', 'pow3', 'pow4', 'pow5', 'neg']:
            return 1
        if operator in ['+', '*', '-', '/']:
            return 2
        return 0


def save_model_by_loss(model, path, name, val_loss, stage, workers):
    os.makedirs(path, exist_ok=True)
    prefix = path

    tmp_filename = f"{prefix}/{name}_{val_loss:.6f}.tmp"
    tmp_path = tmp_filename
    filename = f"{prefix}/{name}_{val_loss:.6f}.pth"
    save_path = filename
    pattern = f"{prefix}/{name}_*.pth"
    for file_path in glob.glob(pattern):
        if os.path.exists(file_path):
            os.remove(file_path)

    T.save({
        'stage': stage,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': model.optimizer.state_dict()
    }, tmp_path)
    os.replace(tmp_path, save_path)

    for worker in workers:
        pattern = f"{prefix}/{name}_{worker}_*.pth"
        pth_files = glob.glob(pattern)
        pth_files.sort(key=os.path.getmtime)
        while len(pth_files) > 3:
            to_delete = pth_files.pop(0)
            os.remove(to_delete)

        proc_model_path = f"{prefix}/{name}_{worker}_{val_loss:.6f}.pth"
        shutil.copy(save_path, proc_model_path)


def save_model_by_count(model, path, name, n_saves, save_c, stage, workers):
    os.makedirs(path, exist_ok=True)
    prefix = path

    tmp_filename = f"{prefix}/{name}_last_{save_c}.tmp"
    tmp_path = tmp_filename
    filename = f"{prefix}/{name}_last_{save_c}.pth"
    save_path = filename
    filename_old = f"{prefix}/{name}_last_{save_c - n_saves}.pth"
    if os.path.exists(filename_old):
        os.remove(filename_old)

    T.save({
        'stage': stage,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': model.optimizer.state_dict()
    }, tmp_path)
    os.replace(tmp_path, save_path)

    for worker in workers:
        pattern = f"{prefix}/{name}_{worker}_*.pth"
        pth_files = glob.glob(pattern)
        pth_files.sort(key=os.path.getmtime)
        while len(pth_files) > 3:
            to_delete = pth_files.pop(0)
            os.remove(to_delete)

        proc_model_path = f"{prefix}/{name}_{worker}_{save_c}.pth"
        shutil.copy(save_path, proc_model_path)


def load_model(path, name):
    if path.endswith(".pth"):
        checkpoint = T.load(path, weights_only=True, map_location="cpu")
        return checkpoint
    else:
        try:
            directory = os.path.dirname(path + '/')
            prefix = os.path.basename(path + '/') + f'{name}'
            pth_files = [f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith(".pth")]
            if not pth_files:
                return False
        except:
            return False

        def extract_number(filename):
            match = re.search(r"(\d+)(?=\.pth$)", filename)
            return int(match.group(1)) if match else -1

        #best_file = max(pth_files, key=extract_number)
        pth_files.sort(key=extract_number, reverse=True)
        for fname in pth_files:
            candidate = os.path.join(directory, fname)
            if not os.path.exists(candidate):
                continue
            try:
                return T.load(candidate, weights_only=True, map_location="cpu")
            except Exception as e:
                print(f"Failed to load {candidate}: {e}")
                continue

            # nothing could be loaded
        return False


def create_virtual_policy(N, noise_lvl=0.01):
    policy = np.full(N, 1.0 / N, dtype=np.float32)
    noise = np.random.uniform(-noise_lvl, noise_lvl, size=N)
    policy += noise
    policy = np.clip(policy, 0, None)
    policy /= policy.sum()

    return policy


def log_timing(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        self = args[0]
        logger = getattr(self, "logger", None)

        start = time.perf_counter()

        if logger is not None:
            logger.info(f"-> Entering {func.__name__}")

        result = func(*args, **kwargs)
        duration = time.perf_counter() - start

        if logger is not None:
            logger.info(f"<- Exiting {func.__name__} (Duration: {duration:.4f} seconds)")

        return result
    return wrapper


def generate_word2id_id2word(cfg, is_interdependent):
    SYMPY_OPERATORS = {
        # Elementary functions
        sp.Add: "add",
        sp.Mul: "mul",
        sp.Pow: "pow",
        sp.exp: "exp",
        sp.log: "ln",
        sp.Abs: "abs",

        # Trigonometric Functions
        sp.sin: "sin",
        sp.cos: "cos",
        sp.tan: "tan",

        # Trigonometric Inverses
        sp.asin: "asin",
        sp.acos: "acos",
        sp.atan: "atan",

        # Hyperbolic Functions
        sp.sinh: "sinh",
        sp.cosh: "cosh",
        sp.tanh: "tanh",

    }

    OPERATORS = {
        # Elementary functions
        "add": 2,
        "sub": 2,
        "mul": 2,
        "div": 2,
        "pow": 2,
        "inv": 1,
        "pow2": 1,
        "pow3": 1,
        "pow4": 1,
        "pow5": 1,
        "sqrt": 1,
        "exp": 1,
        "ln": 1,
        "abs": 1,

        # Trigonometric Functions
        "sin": 1,
        "cos": 1,
        "tan": 1,

        # Trigonometric Inverses
        "asin": 1,
        "acos": 1,
        "atan": 1,

        # Hyperbolic Functions
        "sinh": 1,
        "cosh": 1,
        "tanh": 1,
        "coth": 1,
    }
    operators = sorted(list(OPERATORS.keys()))

    # symbols / elements
    variables = OrderedDict({})
    for var in cfg.variables:
        variables[str(var)] = sp.Symbol(str(var), real=True, nonzero=True)
    assert 1 <= len(variables)
    assert all(v in OPERATORS for v in SYMPY_OPERATORS.values())

    # SymPy elements
    local_dict = {}
    for k, v in list(variables.items()):
        assert k not in local_dict
        local_dict[k] = v

    digits = [str(i) for i in range(-3, abs(6))]
    words = (list(variables.keys()) + [x for x in operators if x not in ("pow2", "pow3", "pow4", "pow5", "sub", "inv")]
             + digits)

    if is_interdependent:
        id2word = {i: s for i, s in enumerate(words, 6)}
        word2id = {s: i for i, s in id2word.items()}
        # ADD Start and Finish
        word2id["P"] = 0
        word2id["S"] = 1
        word2id["F"] = 2
        word2id["FI"] = 3
        word2id["FD"] = 4
        id2word[1] = "S"
        id2word[2] = "F"
        id2word[3] = "FI"
        id2word[4] = "FD"

        # ADD Constant Placeholder
        word2id["c"] = 5
        id2word[5] = "c"
    else:
        id2word = {i: s for i, s in enumerate(words, 4)}
        word2id = {s: i for i, s in id2word.items()}
        # ADD Start and Finish
        word2id["P"] = 0
        word2id["S"] = 1
        word2id["F"] = 2
        id2word[1] = "S"
        id2word[2] = "F"

        # ADD Constant Placeholder
        word2id["c"] = 3
        id2word[3] = "c"

    assert len(set(word2id.values())) == len(word2id.values())
    assert len(set(id2word.values())) == len(id2word.values())

    return word2id, id2word


def generate_train_cfg(cfg):
    cfg_train = copy.deepcopy(cfg)

    episodes = cfg.mcts.train.episodes
    simulations_per_node = cfg.mcts.train.simulations_per_node

    cfg_train.mcts.mode = "train"
    cfg_train.mcts.episodes = episodes
    cfg_train.mcts.simulations_per_node = simulations_per_node

    return cfg_train

def generate_interd_train_cfg(cfg):
    cfg_train = copy.deepcopy(cfg)

    cfg_train.ind.mcts = cfg.mcts
    cfg_train.dep.mcts = cfg.mcts

    episodes = cfg.mcts.train.episodes
    simulations_per_node = cfg.mcts.train.simulations_per_node

    cfg_train.ind.mcts.mode = "train"
    cfg_train.dep.mcts.mode = "train"
    cfg_train.mcts.mode = "train"

    cfg_train.ind.mcts.episodes = episodes
    cfg_train.dep.mcts.episodes = episodes
    cfg_train.mcts.episodes = episodes

    cfg_train.ind.mcts.simulations_per_node = simulations_per_node
    cfg_train.dep.mcts.simulations_per_node = simulations_per_node
    cfg_train.mcts.simulations_per_node = simulations_per_node

    return cfg_train


def generate_eval_cfg(cfg, indices):
    cfg_eval = copy.deepcopy(cfg)

    simulations_per_node = cfg.mcts.eval.simulations_per_node

    cfg_eval.mcts.mode = "eval"
    cfg_eval.mcts.episodes = len(indices)
    cfg_eval.mcts.simulations_per_node = simulations_per_node
    cfg_eval.mcts.eval.dataset_indices = indices

    return cfg_eval

def generate_interd_eval_cfg(cfg, indices):
    cfg_eval = copy.deepcopy(cfg)

    cfg_eval.ind.mcts = cfg.mcts
    cfg_eval.dep.mcts = cfg.mcts

    simulations_per_node = cfg.mcts.eval.simulations_per_node

    cfg_eval.ind.mcts.mode = "eval"
    cfg_eval.dep.mcts.mode = "eval"
    cfg_eval.mcts.mode = "eval"

    cfg_eval.ind.mcts.episodes = len(indices)
    cfg_eval.dep.mcts.episodes = len(indices)
    cfg_eval.mcts.episodes = len(indices)

    cfg_eval.ind.mcts.simulations_per_node = simulations_per_node
    cfg_eval.dep.mcts.simulations_per_node = simulations_per_node
    cfg_eval.mcts.simulations_per_node = simulations_per_node

    cfg_eval.ind.mcts.eval.dataset_indices = indices
    cfg_eval.dep.mcts.eval.dataset_indices = indices
    cfg_eval.mcts.eval.dataset_indices = indices

    return cfg_eval


def generate_interd_test_cfg(cfg, indices):
    cfg_eval = copy.deepcopy(cfg)

    cfg_eval.ind.mcts = cfg.mcts
    cfg_eval.dep.mcts = cfg.mcts

    simulations_per_node = cfg.mcts.eval.simulations_per_node

    cfg_eval.ind.mcts.mode = "test"
    cfg_eval.dep.mcts.mode = "test"
    cfg_eval.mcts.mode = "test"

    cfg_eval.ind.mcts.episodes = len(indices)
    cfg_eval.dep.mcts.episodes = len(indices)
    cfg_eval.mcts.episodes = len(indices)

    cfg_eval.ind.mcts.simulations_per_node = simulations_per_node
    cfg_eval.dep.mcts.simulations_per_node = simulations_per_node
    cfg_eval.mcts.simulations_per_node = simulations_per_node

    cfg_eval.ind.mcts.eval.dataset_indices = indices
    cfg_eval.dep.mcts.eval.dataset_indices = indices
    cfg_eval.mcts.eval.dataset_indices = indices

    return cfg_eval


def generate_interd_fit_cfg(cfg):
    cfg_eval = copy.deepcopy(cfg)

    cfg_eval.ind.mcts = cfg.mcts
    cfg_eval.dep.mcts = cfg.mcts

    simulations_per_node = cfg.mcts.eval.simulations_per_node

    cfg_eval.ind.mcts.mode = "fit"
    cfg_eval.dep.mcts.mode = "fit"
    cfg_eval.mcts.mode = "fit"

    cfg_eval.ind.mcts.episodes = 1
    cfg_eval.dep.mcts.episodes = 1
    cfg_eval.mcts.episodes = 1

    cfg_eval.ind.mcts.simulations_per_node = simulations_per_node
    cfg_eval.dep.mcts.simulations_per_node = simulations_per_node
    cfg_eval.mcts.simulations_per_node = simulations_per_node

    return cfg_eval


def generate_test_cfg(cfg, indices):
    cfg_eval = copy.deepcopy(cfg)

    simulations_per_node = cfg.mcts.test.simulations_per_node

    cfg_eval.mcts.mode = "test"
    cfg_eval.mcts.episodes = len(indices)
    cfg_eval.mcts.simulations_per_node = simulations_per_node
    cfg_eval.mcts.test.dataset_indices = indices

    return cfg_eval


def print_final_solution(ind, dep, best_model, type):
    if ind is None:
        ind = {"C": 0.0, "R2": 0.0}
    if dep is None:
        dep = {"C": 0.0, "R2": 0.0}

    print(f'{type}: \n'
          f'Expressions: f(x)={best_model[0].eval_expr} | g(x, f(x))={best_model[1].eval_expr}\n'
          f'R2: f(x): {ind["R2"]} | g(x, f(x)): {dep["R2"]}, C: f(x): {ind["C"]} | g(x, f(x)):{dep["C"]}'
          )


