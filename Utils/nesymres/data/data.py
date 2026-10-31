import os
import h5py
import numpy as np
import warnings
import torch
from torch.utils import data
import math
from Utils.nesymres.data.utils import load_metadata_hdf5, load_eq, load_lo_hi_hdf5, load_complist_hdf5
from sympy.core.rules import Transform
from sympy import sympify, Float, Symbol
from Utils.mathTree import MCTSTree
from torch_geometric.data import Batch
from multiprocessing import Manager
import itertools
from numpy import (
    log,
    cosh,
    sinh,
    exp,
    cos,
    tanh,
    sqrt,
    sin,
    tan,
    arctan,
    nan,
    pi,
    e,
    arcsin,
    arccos,
)

import types
from typing import List, Tuple
import random
from torch.distributions.uniform import Uniform
from Utils.nesymres.data.dataset.data_utils import sample_symbolic_constants
from Utils.nesymres.data.dataset.generator import Generator, UnknownSymPyOperator
import pytorch_lightning as pl
from Utils.nesymres.data.dclasses import DatasetDetails, Equation
from functools import partial
from pathlib import Path
import hydra
import pickle
import warnings
from Utils.graph import combine_graphs
warnings.filterwarnings("ignore", category=FutureWarning)


class InterdependentNesymresDataset(data.Dataset):
    def __init__(self, data_path_ind: Path, data_path_dep: Path, cfg_ind, cfg_dep):
        #rewrite_metadata_hdf5(hydra.utils.to_absolute_path(data_path_dep))

        metadata_ind = load_metadata_hdf5(hydra.utils.to_absolute_path(data_path_ind))
        cfg_ind.total_variables = metadata_ind.total_variables
        cfg_ind.total_coefficients = metadata_ind.total_coefficients
        cfg_ind.word2id = metadata_ind.word2id
        self.len_ind = metadata_ind.total_number_of_eqs
        self.eqs_per_hdf_ind = metadata_ind.eqs_per_hdf
        self.word2id_ind = metadata_ind.word2id
        self.data_path_ind = data_path_ind
        self.cfg_ind = cfg_ind

        metadata_dep = load_metadata_hdf5(hydra.utils.to_absolute_path(data_path_dep))
        cfg_dep.total_variables = metadata_dep.total_variables
        cfg_dep.total_coefficients = metadata_dep.total_coefficients
        cfg_dep.word2id = metadata_dep.word2id
        self.len_dep = metadata_dep.total_number_of_eqs
        self.eqs_per_hdf_dep = metadata_dep.eqs_per_hdf
        self.word2id_dep = metadata_dep.word2id
        self.data_path_dep = data_path_dep
        self.cfg_dep = cfg_dep

        self.len = self.len_dep

    def __getitem__(self, index):
        name_dict = {
            "log": np.log,
            "ln": np.log,
            "abs": np.abs,
            "Abs": np.abs
        }

        if not self.cfg_ind.shuffle:
            random.seed(index)
            np.random.seed(index)
            torch.manual_seed(index)

        global_dict = {**globals(), **name_dict}
        #idx_ind = random.randint(0, self.len_ind - 1)

        comp_100, comp_75, comp_50 = load_complist_hdf5(self.data_path_dep, index)
        if len(comp_100) != 0:
            idx_ind = np.random.choice(comp_100)
        elif len(comp_75) != 0:
            idx_ind = np.random.choice(comp_75)
        elif len(comp_50) != 0:
            idx_ind = np.random.choice(comp_50)
        else:
            idx_ind = random.randint(0, self.len_ind - 1)
        #idx_ind = index

        if "domain_mode" in self.cfg_dep:
            lo_hi_dep = load_lo_hi_hdf5(self.data_path_dep, index)
            idx_ind = random.choice(list(lo_hi_dep.keys()))
            lo_dep, hi_dep, _, _, = lo_hi_dep[idx_ind]
            lo_hi_ind = load_lo_hi_hdf5(self.data_path_ind, idx_ind)
            lo_ind, hi_ind, _ = lo_hi_ind
            p = random.random()
            if self.cfg_dep.domain_mode == "same":
                lo_ind = lo_dep = max(lo_ind, lo_dep)
                hi_ind = hi_dep = min(hi_ind, hi_dep)
            elif self.cfg_dep.domain_mode == "overlap":
                lo = max(lo_ind, lo_dep)
                hi = min(hi_ind, hi_dep)
                width = hi - lo
                lo_ind = lo
                hi_ind = lo + 0.6 * width
                lo_dep = hi - 0.6 * width
                hi_dep = hi

                if p < 0.5:
                    lo_ind, hi_ind, lo_dep, hi_dep = lo_dep, hi_dep, lo_ind, hi_ind

            elif self.cfg_dep.domain_mode == "disjoint":
                lo = max(lo_ind, lo_dep)
                hi = min(hi_ind, hi_dep)
                mid = (lo + hi) / 2
                width = hi - lo
                gap = 0.2 * width
                lo_ind = lo
                hi_ind = mid - gap / 2
                lo_dep = mid + gap / 2
                hi_dep = hi

                if p < 0.5:
                    lo_ind, hi_ind, lo_dep, hi_dep = lo_dep, hi_dep, lo_ind, hi_ind
        #else:
        #    idx_ind = random.randint(0, self.len_ind - 1)

        curr_ind = None
        curr_dep = None
        t_ind_dep = []

        eq_ind = load_eq(self.data_path_ind, idx_ind, self.eqs_per_hdf_ind)
        code_ind = types.FunctionType(eq_ind.code, globals=global_dict, name="f")
        consts_ind, initial_consts_ind = sample_symbolic_constants(eq_ind, self.cfg_ind.constants, idx_ind)
        if self.cfg_ind.predict_c:
            eq_string_ind = eq_ind.expr.format(**consts_ind)
        else:
            eq_string_ind = eq_ind.expr.format(**initial_consts_ind)

        try:
            eq_sympy_infix_ind = constants_to_placeholder(eq_string_ind)
            eq_sympy_prefix_ind = Generator.sympy_to_prefix(eq_sympy_infix_ind)
        except UnknownSymPyOperator as e:
            print(e)
            curr_ind = Equation(code=code_ind, expr=[], coeff_dict=consts_ind, variables=eq_ind.variables, support=eq_ind.support,
                            valid=False, index=idx_ind)
        except RecursionError as e:
            print(e)
            curr_ind = Equation(code=code_ind, expr=[], coeff_dict=consts_ind, variables=eq_ind.variables, support=eq_ind.support,
                            valid=False, index=idx_ind)

        if curr_ind is None:
            try:
                t_ind = tokenize(eq_sympy_prefix_ind, self.word2id_ind)
                t_ind_dep = tokenize(eq_sympy_prefix_ind, self.word2id_dep)
                curr_ind = Equation(code=code_ind, expr=eq_sympy_infix_ind, coeff_dict=consts_ind, variables=eq_ind.variables,
                                support=eq_ind.support, tokenized=t_ind, tokenized_interdep=t_ind_dep, valid=True, index=idx_ind)
            except:
                t_ind = []
                curr_ind = Equation(code=code_ind, expr=eq_sympy_infix_ind, coeff_dict=consts_ind, variables=eq_ind.variables,
                                support=eq_ind.support, valid=False, index=idx_ind)

        # ---------------- Dependent Expression
        eq_dep = load_eq(self.data_path_dep, index, self.eqs_per_hdf_dep)
        code_dep = types.FunctionType(eq_dep.code, globals=global_dict, name="f")
        consts_dep, initial_consts_dep = sample_symbolic_constants(eq_dep, self.cfg_dep.constants, index)
        if self.cfg_dep.predict_c:
            eq_string_dep = eq_dep.expr.format(**consts_dep)
        else:
            eq_string_dep = eq_dep.expr.format(**initial_consts_dep)

        try:
            eq_sympy_infix_dep = constants_to_placeholder(eq_string_dep)
            eq_sympy_prefix_dep = Generator.sympy_to_prefix(eq_sympy_infix_dep)
        except UnknownSymPyOperator as e:
            print(e)
            curr_dep = Equation(code=code_dep, expr=[], coeff_dict=consts_dep, variables=eq_dep.variables,
                            support=eq_dep.support,
                            valid=False, index=index)
        except RecursionError as e:
            print(e)
            curr_dep = Equation(code=code_dep, expr=[], coeff_dict=consts_dep, variables=eq_dep.variables,
                            support=eq_dep.support,
                            valid=False, index=index)

        if curr_dep is None:
            try:
                t_dep = tokenize(eq_sympy_prefix_dep, self.word2id_dep)

                t_ind_dep[-1] = self.word2id_dep["FI"]
                t_dep[-1] = self.word2id_dep["FD"]
                t_interdep = interleave_lists(t_ind_dep, t_dep, self.word2id_dep, True)

                curr_dep = Equation(code=code_dep, expr=eq_sympy_infix_dep, coeff_dict=consts_dep,
                                    variables=eq_dep.variables,
                                    support=eq_dep.support, tokenized=t_dep, tokenized_interdep=t_interdep, valid=True, index=index)
            except:
                t_dep = []
                curr_dep = Equation(code=code_dep, expr=eq_sympy_infix_dep, coeff_dict=consts_dep,
                                    variables=eq_dep.variables,
                                    support=eq_dep.support, valid=False, index=index)

        if "domain_mode" in self.cfg_dep:
            curr_ind.support = (lo_ind, hi_ind)
            curr_dep.support = (lo_dep, hi_dep)
        return (curr_ind, curr_dep)

    def __len__(self):
        return self.len

    def get_pair(self, index, idx_ind):
        name_dict = {
            "log": np.log,
            "ln": np.log,
            "abs": np.abs,
            "Abs": np.abs
        }

        global_dict = {**globals(), **name_dict}
        curr_ind = None
        curr_dep = None
        t_ind_dep = []

        eq_ind = load_eq(self.data_path_ind, idx_ind, self.eqs_per_hdf_ind)
        code_ind = types.FunctionType(eq_ind.code, globals=global_dict, name="f")
        consts_ind, initial_consts_ind = sample_symbolic_constants(eq_ind, self.cfg_ind.constants, idx_ind)
        if self.cfg_ind.predict_c:
            eq_string_ind = eq_ind.expr.format(**consts_ind)
        else:
            eq_string_ind = eq_ind.expr.format(**initial_consts_ind)

        try:
            eq_sympy_infix_ind = constants_to_placeholder(eq_string_ind)
            eq_sympy_prefix_ind = Generator.sympy_to_prefix(eq_sympy_infix_ind)
        except UnknownSymPyOperator as e:
            print(e)
            curr_ind = Equation(code=code_ind, expr=[], coeff_dict=consts_ind, variables=eq_ind.variables, support=eq_ind.support,
                            valid=False)
        except RecursionError as e:
            print(e)
            curr_ind = Equation(code=code_ind, expr=[], coeff_dict=consts_ind, variables=eq_ind.variables, support=eq_ind.support,
                            valid=False)

        if curr_ind is None:
            try:
                t_ind = tokenize(eq_sympy_prefix_ind, self.word2id_ind)
                t_ind_dep = tokenize(eq_sympy_prefix_ind, self.word2id_dep)
                curr_ind = Equation(code=code_ind, expr=eq_sympy_infix_ind, coeff_dict=consts_ind, variables=eq_ind.variables,
                                support=eq_ind.support, tokenized=t_ind, tokenized_interdep=t_ind_dep, valid=True)
            except:
                t_ind = []
                curr_ind = Equation(code=code_ind, expr=eq_sympy_infix_ind, coeff_dict=consts_ind, variables=eq_ind.variables,
                                support=eq_ind.support, valid=False)

        # ---------------- Dependent Expression
        eq_dep = load_eq(self.data_path_dep, index, self.eqs_per_hdf_dep)
        code_dep = types.FunctionType(eq_dep.code, globals=global_dict, name="f")
        consts_dep, initial_consts_dep = sample_symbolic_constants(eq_dep, self.cfg_dep.constants, index)
        if self.cfg_dep.predict_c:
            eq_string_dep = eq_dep.expr.format(**consts_dep)
        else:
            eq_string_dep = eq_dep.expr.format(**initial_consts_dep)

        try:
            eq_sympy_infix_dep = constants_to_placeholder(eq_string_dep)
            eq_sympy_prefix_dep = Generator.sympy_to_prefix(eq_sympy_infix_dep)
        except UnknownSymPyOperator as e:
            print(e)
            curr_dep = Equation(code=code_dep, expr=[], coeff_dict=consts_dep, variables=eq_dep.variables,
                            support=eq_dep.support,
                            valid=False)
        except RecursionError as e:
            print(e)
            curr_dep = Equation(code=code_dep, expr=[], coeff_dict=consts_dep, variables=eq_dep.variables,
                            support=eq_dep.support,
                            valid=False)

        if curr_dep is None:
            try:
                t_dep = tokenize(eq_sympy_prefix_dep, self.word2id_dep)

                t_ind_dep[-1] = self.word2id_dep["FI"]
                t_dep[-1] = self.word2id_dep["FD"]
                t_interdep = interleave_lists(t_ind_dep, t_dep, self.word2id_dep, True)

                curr_dep = Equation(code=code_dep, expr=eq_sympy_infix_dep, coeff_dict=consts_dep,
                                    variables=eq_dep.variables,
                                    support=eq_dep.support, tokenized=t_dep, tokenized_interdep=t_interdep, valid=True)
            except:
                t_dep = []
                curr_dep = Equation(code=code_dep, expr=eq_sympy_infix_dep, coeff_dict=consts_dep,
                                    variables=eq_dep.variables,
                                    support=eq_dep.support, valid=False)

        return (curr_ind, curr_dep)


class NesymresDataset(data.Dataset):
    def __init__(
        self,
        data_path: Path,
        cfg
    ):  
        #m = Manager()
        #self.eqs = m.dict({i:eq for i, eq in enumerate(data.eqs)})
        metadata = load_metadata_hdf5(hydra.utils.to_absolute_path(data_path))
        cfg.total_variables = metadata.total_variables
        cfg.total_coefficients = metadata.total_coefficients
        cfg.word2id = metadata.word2id
        self.len = metadata.total_number_of_eqs
        self.eqs_per_hdf = metadata.eqs_per_hdf
        self.word2id = metadata.word2id
        self.data_path = data_path
        self.cfg = cfg
        

    def __getitem__(self, index):
        name_dict = {
            "log": np.log,
            "ln": np.log,
            "abs": np.abs,
            "Abs": np.abs
        }

        global_dict = {**globals(), **name_dict}

        eq = load_eq(self.data_path, index, self.eqs_per_hdf)
        code = types.FunctionType(eq.code, globals=global_dict, name="f")
        consts, initial_consts = sample_symbolic_constants(eq, self.cfg.constants)
        if self.cfg.predict_c:
            eq_string = eq.expr.format(**consts)
        else:
            eq_string = eq.expr.format(**initial_consts)

        
        try:
            eq_sympy_infix = constants_to_placeholder(eq_string)
            eq_sympy_prefix = Generator.sympy_to_prefix(eq_sympy_infix)
        except UnknownSymPyOperator as e:
            print(e)
            return Equation(code=code,expr=[],coeff_dict=consts,variables=eq.variables,support=eq.support, valid=False)
        except RecursionError as e:
            print(e)
            return Equation(code=code,expr=[],coeff_dict=consts,variables=eq.variables,support=eq.support, valid=False)

        try:
            t = tokenize(eq_sympy_prefix,self.word2id)
            curr = Equation(code=code,expr=eq_sympy_infix,coeff_dict=consts,variables=eq.variables,support=eq.support, tokenized=t, valid=True)
        except:
            t = []
            curr = Equation(code=code,expr=eq_sympy_infix,coeff_dict=consts,variables=eq.variables,support=eq.support, valid=False)

        return curr

    def __len__(self):
        return self.len


class RewardDataset(data.Dataset):
    def __init__(
            self,
            data_path: Path
    ):

        self.data_path = data_path

        f = h5py.File(os.path.join(data_path, "meta.h5"), 'r')
        self.len = int(f['n_entries'][()])
        self.entries_per_file = int(f['entries_per_file'][()])
        f.close()

    def __getitem__(self, index):
        file_idx = str(int(index / self.entries_per_file))
        local_idx = str(int(index % self.entries_per_file))

        f = h5py.File(os.path.join(self.data_path, f"{file_idx}.h5"), 'r')
        dataset_raw = f[local_idx]
        raw_metadata = np.array(dataset_raw)
        metadata = pickle.loads(raw_metadata.tobytes())
        f.close()

        return metadata

    def __len__(self):
        return self.len


def reward_collate_fn(eqs, cfg, type):
    graphs = []
    masks = []
    ncs = []
    points_ind = []
    points_dep = []
    rewards = []
    min_points_ind = float('inf')
    min_points_dep = float('inf')
    max_len = float('-inf')
    for eq in eqs:
        graphs.append(eq.graph)
        rewards.append(eq.reward)
        points_ind.append(eq.points_ind)
        points_dep.append(eq.points_dep)

        min_points_ind = min(min_points_ind, eq.points_ind.shape[1])
        min_points_dep = min(min_points_dep, eq.points_dep.shape[1])

        if type == 'train':
            eq.mask[0] = 0
            masks.append(eq.mask)
            max_len = max(max_len, eq.len)
        else:
            ncs.append(eq.nc)

    curr_p_ind = number_of_support_points(min_points_ind, cfg.type_of_sampling_points)
    curr_p_dep = number_of_support_points(min_points_dep, cfg.type_of_sampling_points)

    points_ind_final = []
    for p in points_ind:
        p = torch.as_tensor(p, dtype=torch.float32)
        idx = torch.randperm(p.shape[1])[:curr_p_ind].sort().values
        points_ind_final.append(p[:, idx])

    points_dep_final = []
    for p in points_dep:
        p = torch.as_tensor(p, dtype=torch.float32)
        idx = torch.randperm(p.shape[1])[:curr_p_dep].sort().values
        points_dep_final.append(p[:, idx])

    points_ind = torch.stack(points_ind_final)
    points_dep = torch.stack(points_dep_final)
    graphs = Batch.from_data_list(graphs)
    ncs = torch.tensor(ncs, dtype=torch.int32)

    if type == 'train':
        masks = np.array(masks, dtype=np.float32)[:, :int(max_len)]
        masks = torch.from_numpy(masks)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).repeat(1, int(max_len))
    else:
        rewards = torch.tensor(rewards, dtype=torch.float32)

    return points_ind, points_dep, graphs, masks, rewards, ncs


def single_reward_collate_fn(eqs, cfg, type):
    graphs = []
    masks = []
    ncs = []
    points_ind = []
    points_dep = []
    rewards = []
    min_points_ind = float('inf')
    min_points_dep = float('inf')
    max_len = float('-inf')
    for eq in eqs:
        graphs.append(eq.graph)
        rewards.append(eq.reward)
        points_ind.append(eq.points_ind)

        min_points_ind = min(min_points_ind, eq.points_ind.shape[1])

        if type == 'train':
            eq.mask[0] = 0
            masks.append(eq.mask)
            max_len = max(max_len, eq.len)
        else:
            ncs.append(eq.nc)

    curr_p_ind = number_of_support_points(min_points_ind, cfg.type_of_sampling_points)

    points_ind_final = []
    for p in points_ind:
        p = torch.as_tensor(p, dtype=torch.float32)
        idx = torch.randperm(p.shape[1])[:curr_p_ind].sort().values
        points_ind_final.append(p[:, idx])

    points_ind = torch.stack(points_ind_final)
    graphs = Batch.from_data_list(graphs)
    ncs = torch.tensor(ncs, dtype=torch.int32)

    if type == 'train':
        masks = np.array(masks, dtype=np.float32)[:, :int(max_len)]
        masks = torch.from_numpy(masks)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).repeat(1, int(max_len))
    else:
        rewards = torch.tensor(rewards, dtype=torch.float32)

    return points_ind, None, graphs, masks, rewards, ncs


def custom_collate_fn(eqs: List[Equation], cfg, use_partial=False) -> List[torch.tensor]:
    filtered_eqs = [eq for eq in eqs if eq.valid]
    res, tokens, graphs = evaluate_and_wrap(filtered_eqs, cfg, use_partial)
    return res, tokens, [eq.expr for eq in filtered_eqs], graphs


def custom_interdep_collate_fn(eqs: List[Equation], cfg_ind, cfg_dep, use_partial=False, only_return_expr=False) -> List[torch.tensor]:
    filtered_eqs = [(eq1, eq2) for eq1, eq2 in eqs if eq1.valid and eq2.valid]
    res_ind, res_dep, tokens, graphs = evaluate_and_wrap_interdep(filtered_eqs, cfg_ind, cfg_dep, use_partial)
    if res_ind is None:
        return None
    if only_return_expr:
        return res_ind, res_dep, tokens, [(eq1.expr, eq2.expr) for eq1, eq2 in filtered_eqs], graphs
    return res_ind, res_dep, tokens, [(eq1, eq2) for eq1, eq2 in filtered_eqs], graphs


def custom_eval_collate_fn(eqs: List[Equation], cfg_ind, cfg_dep, use_partial=False) -> List[torch.tensor]:
    filtered_eqs = [(eq1, eq2) for eq1, eq2 in eqs if eq1.valid and eq2.valid]
    res_ind, res_dep, tokens, graphs = evaluate_and_wrap_eval(filtered_eqs, cfg_ind, cfg_dep, use_partial)
    if res_ind is None:
        return None
    return res_ind, res_dep, tokens, [(eq1, eq2) for eq1, eq2 in filtered_eqs], graphs


def constants_to_placeholder(s,symbol="c"):
    sympy_expr = sympify(s)  # self.infix_to_sympy("(" + s + ")")
    sympy_expr = sympy_expr.xreplace(
        Transform(
            lambda x: Symbol(symbol, real=True, nonzero=True),
            lambda x: isinstance(x, Float),
        )
    )
    return sympy_expr

def tokenize(prefix_expr:list, word2id:dict) -> list:
    tokenized_expr = []
    tokenized_expr.append(word2id["S"])
    for i in prefix_expr:
        tokenized_expr.append(word2id[i])
    tokenized_expr.append(word2id["F"])
    return tokenized_expr

def de_tokenize(tokenized_expr, id2word:dict):
    prefix_expr = []
    for i in tokenized_expr:
        if "F" == id2word[i]:
            break
        else:
            prefix_expr.append(id2word[i])
    return prefix_expr

def tokens_padding(tokens):
    max_len = max([len(y) for y in tokens])
    p_tokens = torch.zeros(len(tokens), max_len)
    for i, y in enumerate(tokens):
        y = torch.tensor(y).long()
        p_tokens[i, :] = torch.cat([y, torch.zeros(max_len - y.shape[0]).long()])
    return p_tokens

def number_of_support_points(p, type_of_sampling_points):
    if type_of_sampling_points == "constant":
        curr_p = p
    elif type_of_sampling_points == "logarithm":
        curr_p = int(10 ** Uniform(1, math.log10(p)).sample())
    else:
        raise NameError
    return curr_p

def sample_support(eq, curr_p, cfg):
    sym = []
    if not eq.support:
        distribution =  torch.distributions.Uniform(cfg.fun_support.min,cfg.fun_support.max) #torch.Uniform.distribution_support(cfg.fun_support[0],cfg.fun_support[1])
    else:
        distribution =  torch.distributions.Uniform(eq.support[0],eq.support[1])
    
    for sy in cfg.total_variables:
        if sy in eq.variables:
            curr = distribution.sample([int(curr_p)])
        else:
            curr = torch.zeros(int(curr_p))
        sym.append(curr)
    return torch.stack(sym)


def sample_support_dep(eq, curr_p, cfg):
    sym = []
    if not eq.support:
        distribution = torch.distributions.Uniform(cfg.fun_support.min,
                                                   cfg.fun_support.max)  # torch.Uniform.distribution_support(cfg.fun_support[0],cfg.fun_support[1])
    else:
        distribution =  torch.distributions.Uniform(eq.support[0],eq.support[1])

    for sy in cfg.total_variables:
        curr = distribution.sample([int(curr_p)])
        sym.append(curr)
    return torch.stack(sym)

def sample_constants(eq, curr_p, cfg):
    consts = []
    #eq_c = set(eq.coeff_dict.values())
    for c in cfg.total_coefficients:
        if c[:2] == "cm":
            if c in eq.coeff_dict:
                curr = torch.ones([int(curr_p)]) * eq.coeff_dict[c]
            else:
                curr = torch.ones([int(curr_p)])
        elif c[:2] == "ca":
            if c in eq.coeff_dict:
                curr = torch.ones([int(curr_p)]) * eq.coeff_dict[c]
            else:
                curr = torch.zeros([int(curr_p)])
        consts.append(curr)
    return torch.stack(consts)


def evaluate_and_wrap(eqs: List[Equation], cfg, use_partial=False, mask_causal=True):
    vals = []
    cond0 = []
    graphs = []
    tokens_eqs = [eq.tokenized for eq in eqs]
    #tokens_eqs = tokens_padding(tokens_eqs)
    curr_p = number_of_support_points(cfg.max_number_of_points, cfg.type_of_sampling_points)
    for eq in eqs:
        support = sample_support(eq, curr_p, cfg)
        consts = sample_constants(eq,curr_p,cfg)
        input_lambdi = torch.cat([support, consts], dim=0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aaaa = eq.code(*input_lambdi)
                if type(aaaa) == torch.Tensor and aaaa.dtype == torch.float32:
                    vals.append(
                        torch.cat(
                            [support, torch.unsqueeze(aaaa, dim=0)], dim=0
                        ).unsqueeze(0)
                    )
                    cond0.append(True)
                else:
                    cond0.append(False)
        except NameError as e:
            # print(e)
            cond0.append(False)
        except RuntimeError as e:
            cond0.append(False)

        tree = MCTSTree(cfg.word2id, prefix_tokens=eq.tokenized, shallow=True)
        graph = tree.to_graph_prefix(start_token=False).build_final_graph(is_undirected=False)
        graphs.append(graph)
        # except:
        #     breakpoint()

    tokens_eqs = [t for i, t in enumerate(tokens_eqs) if cond0[i]]
    num_tensors = torch.cat(vals, dim=0)
    graph_list = [g for i, g in enumerate(graphs) if cond0[i]]
    cond = (
        torch.sum(torch.count_nonzero(torch.isnan(num_tensors), dim=2), dim=1)
        < curr_p / 25
    )
    tokens_eqs = [t for i, t in enumerate(tokens_eqs) if cond[i]]
    num_fil_nan = num_tensors[cond]
    graph_list = [g for i, g in enumerate(graph_list) if cond[i]]
    cond2 = (
        torch.sum(
            torch.count_nonzero(torch.abs(num_fil_nan) > 5e4, dim=2), dim=1
        )
        < curr_p / 25
    )
    tokens_eqs = [t for i, t in enumerate(tokens_eqs) if cond2[i]]
    num_fil_nan_big = num_fil_nan[cond2]
    graph_list = [g for i, g in enumerate(graph_list) if cond2[i]]
    idx = torch.argsort(num_fil_nan_big[:, -1, :]).unsqueeze(1).repeat(1, num_fil_nan_big.shape[1], 1)
    res = torch.gather(num_fil_nan_big, 2, idx)

    res = res[:, :, torch.sum(torch.count_nonzero(torch.isnan(res), dim=1), dim=0) == 0]
    res = res[:, :, torch.sum(torch.count_nonzero(torch.abs(res) > 5e4, dim=1), dim=0) == 0]
    tokens_eqs = tokens_padding(tokens_eqs)

    if use_partial:
        flat_graphs = []
        flat_res = []
        flat_tokens = []
        for i in range(len(graph_list)):
            n = random.randrange(len(graph_list[i]))
            flat_graphs.append(graph_list[i][n])
            flat_res.append(res[i])
            if mask_causal:
                start_pad = len(tokens_eqs[i, :n + 1]) * [0]
                tokens = start_pad + [tokens_eqs[i, n + 1].tolist()]
                flat_tokens.append(tokens)
            else:
                flat_tokens.append(tokens_eqs[i, :n + 2].tolist())

        flat_res = torch.stack(flat_res, dim=0)
        flat_tokens = tokens_padding(flat_tokens)
        return flat_res, flat_tokens, Batch.from_data_list(flat_graphs)

    return res, tokens_eqs, Batch.from_data_list(graph_list)

def evaluate_and_wrap_interdep(eqs: List[Tuple[Equation]], cfg_ind, cfg_dep, use_partial=False, mask_causal=True):
    vals_ind = []
    vals_dep = []
    cond0 = []
    graphs = []
    tokens_eqs_ind, tokens_eqs_ind_dep, tokens_eqs_dep, tokens_eqs_inter = zip(*((eq1.tokenized, eq1.tokenized_interdep, eq2.tokenized, eq2.tokenized_interdep) for eq1, eq2 in eqs))
    curr_p_ind = number_of_support_points(cfg_ind.max_number_of_points, cfg_ind.type_of_sampling_points)
    curr_p_dep = number_of_support_points(cfg_dep.max_number_of_points, cfg_dep.type_of_sampling_points)
    min_p_len_dep = cfg_dep.max_number_of_points
    if "min_number_of_points" in cfg_dep:
        min_p_len_dep = cfg_dep.min_number_of_points

    min_abs_len = 10
    lenghts = []
    for eq_ind, eq_dep in eqs:
        support_ind = sample_support(eq_ind, curr_p_ind, cfg_ind)
        consts_ind = sample_constants(eq_ind, curr_p_ind + curr_p_dep, cfg_ind)

        support_dep = sample_support_dep(eq_dep, curr_p_dep, cfg_dep)
        support_ind_dep = torch.cat([support_ind, support_dep[1:2]], dim=1)
        input_lambdi_ind = torch.cat([support_ind_dep, consts_ind], dim=0)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aaaa = eq_ind.code(*input_lambdi_ind)
                if type(aaaa) == torch.Tensor and aaaa.dtype == torch.float32:
                    output_ind = aaaa[:curr_p_ind]
                    output_ind_dep = aaaa[curr_p_ind:]
                    vals_ind.append(torch.cat(
                            [support_ind, torch.unsqueeze(output_ind, dim=0)], dim=0
                        ).unsqueeze(0))
                    cond0.append(True)
                else:
                    cond0.append(False)
        except NameError as e:
            cond0.append(False)
        except RuntimeError as e:
            cond0.append(False)

        support_dep = torch.cat([torch.unsqueeze(output_ind_dep, dim=0), support_ind_dep[:, curr_p_ind:]], dim=0)
        consts_dep = sample_constants(eq_dep, curr_p_dep, cfg_dep)
        input_lambdi_dep = torch.cat([support_dep, consts_dep], dim=0)

        if cond0[-1]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    aaaa = eq_dep.code(*input_lambdi_dep)
                    if type(aaaa) == torch.Tensor and aaaa.dtype == torch.float32:
                        tmp_dep_vals = torch.cat([support_dep[1:2], torch.unsqueeze(aaaa, dim=0)], dim=0
                            ).unsqueeze(0)

                        filtered_nan_dep_vals = tmp_dep_vals[:, :, ~torch.isnan(tmp_dep_vals).any(dim=1)[0]]
                        filtered_nan_big_dep_vals = filtered_nan_dep_vals[:, :, ~(torch.abs(filtered_nan_dep_vals) > 5e4).any(dim=1)[0]]
                        if filtered_nan_big_dep_vals.shape[2] < min_abs_len:
                            cond0[-1] = False
                            vals_ind.pop()
                        else:
                            if filtered_nan_big_dep_vals.shape[2] < min_p_len_dep:
                                min_p_len_dep = filtered_nan_big_dep_vals.shape[2]

                            vals_dep.append(filtered_nan_big_dep_vals)
                            lenghts.append(filtered_nan_big_dep_vals.shape[2])
                            cond0[-1] = True
                    else:
                        cond0[-1] = False
                        vals_ind.pop()
            except NameError as e:
                cond0[-1] = False
                vals_ind.pop()
            except RuntimeError as e:
                cond0[-1] = False
                vals_ind.pop()

        if cond0[-1] == True:
            tree_ind = MCTSTree(cfg_dep.word2id, prefix_tokens=eq_ind.tokenized_interdep, shallow=True)
            tree_dep = MCTSTree(cfg_dep.word2id, prefix_tokens=eq_dep.tokenized, shallow=True)

            if not use_partial:
                graph_ind = tree_ind.to_graph_prefix(start_token=False)
                graph_dep = tree_dep.to_graph_prefix(start_token=False)
            else:
                graph_ind = tree_ind.to_graph_prefix(start_token=False)
                graph_dep = tree_dep.to_graph_prefix(start_token=False)
            combined_graph = combine_graphs(graph_ind, graph_dep, cfg_dep.word2id)
            graphs.append(combined_graph)

    filtered = [
        (t_ind, t_dep, t_inter)
        for i, (t_ind, t_dep, t_inter) in enumerate(zip(tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter))
        if cond0[i]
    ]

    if filtered:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = map(list, zip(*filtered))
    else:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = [], [], []

    if len(vals_ind) == 0:
        return None, None, None, None
    num_tensors_ind = torch.cat(vals_ind, dim=0)
    num_lenghts = torch.tensor(lenghts)
    cond = (
        torch.sum(torch.count_nonzero(torch.isnan(num_tensors_ind), dim=2), dim=1)
        < curr_p_ind / 25
    )

    filtered = [
        (t_ind, t_dep, t_inter)
        for i, (t_ind, t_dep, t_inter) in enumerate(zip(tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter))
        if cond[i]
    ]

    if filtered:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = map(list, zip(*filtered))
    else:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = [], [], []

    num_fil_nan_ind = num_tensors_ind[cond]
    num_fil_nan_dep = [x for x, c in zip(vals_dep, cond) if c]
    len_fil_nan = num_lenghts[cond]
    graph_list = [g for i, g in enumerate(graphs) if cond[i]]
    cond2 = (
        torch.sum(
            torch.count_nonzero(torch.abs(num_fil_nan_ind) > 5e4, dim=2), dim=1
        )
        < curr_p_ind / 25
    )

    filtered = [
        (t_ind, t_dep, t_inter)
        for i, (t_ind, t_dep, t_inter) in enumerate(zip(tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter))
        if cond2[i]
    ]

    if filtered:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = map(list, zip(*filtered))
    else:
        tokens_eqs_ind, tokens_eqs_dep, tokens_eqs_inter = [], [], []

    num_fil_nan_big_ind = num_fil_nan_ind[cond2]
    len_fil_nan_big = len_fil_nan[cond2]
    num_fil_nan_big_dep = [x for x, c in zip(num_fil_nan_dep, cond2) if c]
    graph_list = [g for i, g in enumerate(graph_list) if cond2[i]]
    idx_ind = torch.argsort(num_fil_nan_big_ind[:, -1, :]).unsqueeze(1).repeat(1, num_fil_nan_big_ind.shape[1], 1)
    res_ind = torch.gather(num_fil_nan_big_ind, 2, idx_ind)

    res_ind = res_ind[:, :, torch.sum(torch.count_nonzero(torch.isnan(res_ind), dim=1), dim=0) == 0]
    res_ind = res_ind[:, :, torch.sum(torch.count_nonzero(torch.abs(res_ind) > 5e4, dim=1), dim=0) == 0]

    min_p_len_dep = len_fil_nan_big.min()
    num_tensors_dep = downsample_even(num_fil_nan_big_dep, min_p_len_dep, cfg_ind.max_number_of_points)
    idx_dep = torch.argsort(num_tensors_dep[:, -1, :]).unsqueeze(1).repeat(1, num_tensors_dep.shape[1], 1)
    res_dep = torch.gather(num_tensors_dep, 2, idx_dep)
    res_dep = res_dep[:, :, torch.sum(torch.count_nonzero(torch.isnan(res_dep), dim=1), dim=0) == 0]
    res_dep = res_dep[:, :, torch.sum(torch.count_nonzero(torch.abs(res_dep) > 5e4, dim=1), dim=0) == 0]

    tokens_eqs_inter = tokens_padding(tokens_eqs_inter)[:, 1:]

    return res_ind, res_dep, tokens_eqs_inter, Batch.from_data_list(graph_list)


def evaluate_and_wrap_eval(eqs: List[Tuple[Equation]], cfg_ind, cfg_dep, use_partial=False, mask_causal=True):
    vals_ind = []
    vals_dep = []
    cond0 = []
    graphs = []
    tokens_eqs_ind, tokens_eqs_ind_dep, tokens_eqs_dep, tokens_eqs_inter = zip(*((eq1.tokenized, eq1.tokenized_interdep, eq2.tokenized, eq2.tokenized_interdep) for eq1, eq2 in eqs))
    curr_p_ind = number_of_support_points(cfg_ind.max_number_of_points, cfg_ind.type_of_sampling_points)
    curr_p_dep = number_of_support_points(cfg_dep.max_number_of_points, cfg_dep.type_of_sampling_points)
    min_p_len_dep = cfg_dep.max_number_of_points

    max_runs = 100
    lenghts = []

    for eq_ind, eq_dep in eqs:
        support_ind = sample_support(eq_ind, curr_p_ind, cfg_ind)
        consts_ind = sample_constants(eq_ind, curr_p_ind, cfg_ind)
        input_lambdi_ind = torch.cat([support_ind, consts_ind], dim=0)
        y_ind = eq_ind.code(*input_lambdi_ind)
        for i in range(max_runs):
            if torch.is_complex(y_ind):
                is_nan = torch.isnan(y_ind.real) | torch.isnan(y_ind.imag)
                is_complex = y_ind.imag != 0
            else:
                is_nan = torch.isnan(y_ind)
                is_complex = torch.zeros_like(y_ind, dtype=torch.bool)
            is_larger = y_ind.abs() > 5000
            to_replace = is_nan | is_complex | is_larger

            if not to_replace.any():
                break

            n_to_replace = to_replace.sum()
            support_ind[:, to_replace] = sample_support(eq_ind, n_to_replace, cfg_ind)
            input_lambdi_ind = torch.cat([support_ind, consts_ind], dim=0)
            y_ind[to_replace] = eq_ind.code(*input_lambdi_ind)[to_replace]

        ind_vals = torch.cat([support_ind, torch.unsqueeze(y_ind, dim=0)], dim=0).unsqueeze(0)

        support_ind = sample_support(eq_ind, curr_p_dep, cfg_ind)
        consts_ind = sample_constants(eq_ind, 2 * curr_p_dep, cfg_ind)
        support_dep = sample_support_dep(eq_dep, curr_p_dep, cfg_dep)
        support_ind_dep = torch.cat([support_ind, support_dep[1:2]], dim=1)
        input_lambdi_ind = torch.cat([support_ind_dep, consts_ind], dim=0)
        y_ind_dep = eq_ind.code(*input_lambdi_ind)[curr_p_dep:]
        support_dep = torch.cat([torch.unsqueeze(y_ind_dep, dim=0), support_ind_dep[:, curr_p_dep:]], dim=0)
        consts_dep = sample_constants(eq_dep, curr_p_dep, cfg_dep)
        input_lambdi_dep = torch.cat([support_dep, consts_dep], dim=0)
        y_dep = eq_dep.code(*input_lambdi_dep)
        for i in range(max_runs):
            if torch.is_complex(y_dep):
                is_nan = torch.isnan(y_dep.real) | torch.isnan(y_dep.imag)
                is_complex = y_dep.imag != 0
            else:
                is_nan = torch.isnan(y_dep)
                is_complex = torch.zeros_like(y_dep, dtype=torch.bool)
            is_larger = y_dep.abs() > 5000
            to_replace = is_nan | is_complex | is_larger

            if not to_replace.any():
                break

            n_to_replace = to_replace.sum()
            support_ind[:, to_replace] = sample_support(eq_ind, n_to_replace, cfg_ind)
            support_dep[:, to_replace] = sample_support_dep(eq_dep, n_to_replace, cfg_dep)
            support_ind_dep = torch.cat([support_ind, support_dep[1:2]], dim=1)
            input_lambdi_ind = torch.cat([support_ind_dep, consts_ind], dim=0)
            y_ind_dep = eq_ind.code(*input_lambdi_ind)[curr_p_dep:]
            new_support_dep = torch.cat([torch.unsqueeze(y_ind_dep, dim=0), support_ind_dep[:, curr_p_dep:]], dim=0)
            support_dep[:, to_replace] = new_support_dep[:, to_replace]
            input_lambdi_dep = torch.cat([support_dep, consts_dep], dim=0)
            y_dep[to_replace] = eq_dep.code(*input_lambdi_dep)[to_replace]

        dep_vals = torch.cat([support_dep[1:2], torch.unsqueeze(y_dep, dim=0)], dim=0).unsqueeze(0)

    return ind_vals, dep_vals, [], None


class DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_train_path,
        data_val_path,
        data_test_path,
        cfg
    ):
        super().__init__()
        self.cfg = cfg
        self.data_train_path = data_train_path
        self.data_val_path = data_val_path
        self.data_test_path = data_test_path


    def setup(self, stage=None):
        """called one ecah GPU separately - stage defines if we are at fit or test step"""
        # we set up only relevant datasets when stage is specified (automatically set by Pytorch-Lightning)
        if stage == "fit" or stage is None:
            if self.data_train_path:
                self.training_dataset = NesymresDataset(
                    self.data_train_path,
                    self.cfg.dataset_train,
                    mode="train"
                )
            
            if self.data_val_path:
                self.validation_dataset = NesymresDataset(
                    self.data_val_path,
                    self.cfg.dataset_val,
                    mode="val"
                )
            
            if self.data_test_path:
                self.test_dataset = NesymresDataset(
                    self.data_test_path, self.cfg.dataset_test,
                    mode="test"
                )

    def train_dataloader(self):
        """returns training dataloader"""
        trainloader = torch.utils.data.DataLoader(
            self.training_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=partial(custom_collate_fn,cfg= self.cfg.dataset_train),
            num_workers=self.cfg.num_of_workers,
            pin_memory=True
        )
        return trainloader

    def val_dataloader(self):
        """returns validation dataloader"""
        validloader = torch.utils.data.DataLoader(
            self.validation_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            collate_fn=partial(custom_collate_fn,cfg= self.cfg.dataset_val),
            num_workers=self.cfg.num_of_workers,
            pin_memory=True,
            drop_last=False
        )
        return validloader

    def test_dataloader(self):
        """returns validation dataloader"""
        testloader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=partial(custom_collate_fn,cfg=self.cfg.dataset_test),
            num_workers=self.cfg.num_of_workers,
            pin_memory=True,
            drop_last=False
        )

        return testloader


def interleave_lists(a, b, word2id, add_end=False):
    result = [x for pair in zip(a, b) for x in pair]
    result.extend(a[len(b):])
    result.extend(b[len(a):])
    if add_end:
        result[-1] = word2id["F"]
        #result.append(word2id["F"])

    return result


def downsample_even(arr_list, n_min, n_max):
    result = []

    if n_min > n_max:
        n_min = n_max

    for arr in arr_list:
        n = arr.shape[-1]

        if n == n_min:
            result.append(arr)
        else:
            idx = np.linspace(0, n - 1, n_min)
            idx = np.round(idx).astype(int)

            reduced = arr[:, :, idx]
            result.append(reduced)

    return torch.from_numpy(np.concatenate(result, axis=0))
