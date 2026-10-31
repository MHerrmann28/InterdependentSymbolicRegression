import hydra
import numpy as np
import torch as T
from Utils.nesymres.data.data import sample_support_dep, sample_support, sample_constants, InterdependentNesymresDataset, NesymresDataset
from pathlib import Path
from Utils.utils import generate_word2id_id2word
from copy import deepcopy
import h5py
import os
import pickle


@hydra.main(config_name="config_domain")
def find_domain_pairs(cfg):
    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, id2word_dep = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep

    path_ind = Path(hydra.utils.to_absolute_path(cfg.val_path_single))
    path_dep = Path(hydra.utils.to_absolute_path(cfg.val_path_dual))

    dataset = InterdependentNesymresDataset(path_ind, path_dep, cfg.ind.dataset_val, cfg.dep.dataset_val)
    dataset_ind = NesymresDataset(path_ind, cfg.ind.dataset_val)

    N = 10_000
    lo_hi_ind = {}
    lo_hi_dep = {}
    for i in range(dataset_ind.len):
        ind_expr = dataset_ind[i]
        eval_points_ind = sample_support(ind_expr, N, cfg.ind.dataset_val)
        ind_const = sample_constants(ind_expr, N, cfg.ind.dataset_val)

        input_lambdi_ind = T.cat([eval_points_ind, ind_const], dim=0)
        y = ind_expr.code(*input_lambdi_ind)

        mask = np.isfinite(y) & (np.abs(y) <= 5e4)
        if not mask.any():
            continue
        valid_x = eval_points_ind[mask.unsqueeze(dim=0).bool()]
        lo, hi = valid_x.min(), valid_x.max()
        coverage = mask.sum() / len(eval_points_ind[(eval_points_ind >= lo) & (eval_points_ind <= hi)])

        lo_hi_ind[i] = (float(lo), float(hi), float(coverage))

    for i in range(dataset.len):
        lo_hi_dep[i] = {}
        for j in lo_hi_ind.keys():
            expr_pair = dataset.get_pair(i, j)
            tmp_cfg = deepcopy(cfg.ind.dataset_val)
            tmp_cfg.fun_support.min = lo_hi_ind[j][0]
            tmp_cfg.fun_support.max = lo_hi_ind[j][1]

            eval_points_ind = sample_support(expr_pair[0], N, tmp_cfg)
            eval_points_dep = sample_support_dep(expr_pair[1], N, cfg.dep.dataset_val)
            support_ind_dep = T.cat([eval_points_ind, eval_points_dep[1:2]], dim=1)
            ind_const = sample_constants(expr_pair[0], 2 * N, cfg.ind.dataset_val)
            dep_const = sample_constants(expr_pair[1], N, cfg.dep.dataset_val)
            input_lambdi_ind = T.cat([support_ind_dep, ind_const], dim=0)
            true_vals_ind_dep = expr_pair[0].code(*input_lambdi_ind)
            true_vals_ind_dep = true_vals_ind_dep[N:]
            support_dep = T.cat([T.unsqueeze(true_vals_ind_dep, dim=0), support_ind_dep[:, N:]],
                                dim=0)
            input_lambdi_dep = T.cat([support_dep, dep_const], dim=0)
            y = expr_pair[1].code(*input_lambdi_dep).squeeze()

            mask = np.isfinite(y) & (np.abs(y) <= 5e4)
            if not mask.any():
                continue
            valid_x = eval_points_dep[1:2][mask.unsqueeze(dim=0).bool()]
            lo, hi = valid_x.min(), valid_x.max()
            coverage = mask.sum() / len(eval_points_dep[1:2][(eval_points_dep[1:2] >= lo) & (eval_points_dep[1:2] <= hi)])

            if lo_hi_ind[j][0] <= float(lo) and lo_hi_ind[j][1] >= float(hi):
                lo_hi_dep[i][j] = (float(lo), float(hi), float(coverage), 0)
            elif float(lo) <= lo_hi_ind[j][0] and float(hi) >= lo_hi_ind[j][1]:
                lo_hi_dep[i][j] = (float(lo), float(hi), float(coverage), 1)
            elif lo_hi_ind[j][1] < float(lo) or float(hi) < lo_hi_ind[j][0]:
                lo_hi_dep[i][j] = (float(lo), float(hi), float(coverage), 3)
            else:
                lo_hi_dep[i][j] = (float(lo), float(hi), float(coverage), 2)

    f = h5py.File(os.path.join(path_ind, "metadata.h5"), 'a')
    for i in lo_hi_ind.keys():
        curr = np.void(pickle.dumps(lo_hi_ind[i]))
        f.create_dataset(f"lo_hi/{i}", data=curr)
    f.close()
    f = h5py.File(os.path.join(path_dep, "metadata.h5"), 'a')

    dataset_metadata = f["other"]
    raw_metadata = np.array(dataset_metadata)
    metadata = pickle.loads(raw_metadata.tobytes())
    metadata.id2word = id2word_dep
    metadata.word2id = word2id_dep
    new_raw = np.frombuffer(pickle.dumps(metadata), dtype='uint8')
    if dataset_metadata.shape != new_raw.shape:
        del f["other"]
        f.create_dataset("other", data=new_raw)
    else:
        dataset_metadata[...] = new_raw

    for i in lo_hi_dep.keys():
        curr = np.void(pickle.dumps(lo_hi_dep[i]))
        f.create_dataset(f"lo_hi/{i}", data=curr)
    f.close()


if __name__ == "__main__":
    find_domain_pairs()