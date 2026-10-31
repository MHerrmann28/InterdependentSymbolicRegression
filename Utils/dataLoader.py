from pathlib import Path
import hydra
from Utils.nesymres.data.data import InterdependentNesymresDataset, NesymresDataset, custom_eval_collate_fn, custom_interdep_collate_fn, custom_collate_fn
from torch.utils.data import Subset, DataLoader
from functools import partial
import torch as T


class DualDataLoader:
    def __init__(self, cfg, mode, min_points_split_ind, min_points_split_dep):
        self.cfg = cfg
        self.mode = mode
        self.load_data = True
        self.data_loader = None
        self.data_iter = None
        self.dataset = None
        self.create_data()
        self.data = None
        self.min_points_split_ind = min_points_split_ind
        self.min_points_split_dep = min_points_split_dep

    def create_data(self):
        if self.mode == "train":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.train_path_ind))
            path_dep = Path(hydra.utils.to_absolute_path(self.cfg.train_path_dep))
            self.dataset = InterdependentNesymresDataset(path_ind, path_dep, self.cfg.ind.dataset_train, self.cfg.dep.dataset_train)
        elif self.mode == "eval":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.val_path_ind))
            path_dep = Path(hydra.utils.to_absolute_path(self.cfg.val_path_dep))
            dataset = InterdependentNesymresDataset(path_ind, path_dep, self.cfg.ind.dataset_val, self.cfg.dep.dataset_val)
            self.dataset = Subset(dataset, self.cfg.mcts.eval.dataset_indices)
        elif self.mode == "test":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.val_path_ind))
            path_dep = Path(hydra.utils.to_absolute_path(self.cfg.val_path_dep))
            dataset = InterdependentNesymresDataset(path_ind, path_dep, self.cfg.ind.dataset_val, self.cfg.dep.dataset_val)
            self.dataset = Subset(dataset, self.cfg.mcts.eval.dataset_indices)

    def init_data_iter(self):
        if self.mode == "train":
            cfg_ind = self.cfg.ind.dataset_train
            cfg_dep = self.cfg.dep.dataset_train
            shuffle = True
        elif self.mode == "eval":
            cfg_ind = self.cfg.ind.dataset_val
            cfg_dep = self.cfg.dep.dataset_val
            shuffle = False
        elif self.mode == "test":
            cfg_ind = self.cfg.ind.dataset_val
            cfg_dep = self.cfg.dep.dataset_val
            shuffle = False
        else:
            cfg_ind = None
            cfg_dep = None
            shuffle = None

        if self.mode == "test":
            self.data_loader = DataLoader(self.dataset,
                                          batch_size=1,
                                          shuffle=shuffle,
                                          drop_last=True,
                                          pin_memory=False,
                                          collate_fn=partial(custom_eval_collate_fn,
                                                             cfg_ind=cfg_ind,
                                                             cfg_dep=cfg_dep)
                                          )

        else:
            self.data_loader = DataLoader(self.dataset,
                                          batch_size=1,
                                          shuffle=shuffle,
                                          drop_last=True,
                                          pin_memory=False,
                                          collate_fn=partial(custom_interdep_collate_fn,
                                                             cfg_ind=cfg_ind,
                                                             cfg_dep=cfg_dep)
                                          )

        self.data_iter = iter(self.data_loader)

    def _prepare_individual(self, points, min_points_split):
        n_points = points.shape[1]
        n_eval = int(0.1 * n_points)

        perm = T.randperm(n_points)
        eval_idx = perm[:n_eval].sort().values
        train_idx = perm[n_eval:].sort().values

        if n_points > min_points_split:
            train_points = points[:, train_idx]
            eval_points = points[:, eval_idx]
        else:
            train_points = points
            eval_points = points
        return train_points, eval_points

    def prepare_data(self):
        while True:
            try:
                self.data = next(self.data_iter)

                points_ind = self.data[0][0].contiguous()
                train_points_ind, eval_points_ind = self._prepare_individual(points_ind, self.min_points_split_ind)

                points_dep = self.data[1][0].contiguous()
                train_points_dep, eval_points_dep = self._prepare_individual(points_dep, self.min_points_split_dep)
                break
            except StopIteration:
                self.data_iter = iter(self.data_loader)
            except:
                continue
        return {"ind": {"train": train_points_ind, "eval": eval_points_ind},
                "dep": {"train": train_points_dep, "eval": eval_points_dep}}

    def prepare_fit_data(self, d_ind, d_dep):
        #points_ind = T.from_numpy(d_ind).contiguous()
        points_ind = d_ind.contiguous()
        train_points_ind, eval_points_ind = self._prepare_individual(points_ind, self.min_points_split_ind)

        #points_dep = T.from_numpy(d_dep).contiguous()
        points_dep = d_dep.contiguous()
        train_points_dep, eval_points_dep = self._prepare_individual(points_dep, self.min_points_split_dep)

        return {"ind": {"train": train_points_ind, "eval": eval_points_ind},
                "dep": {"train": train_points_dep, "eval": eval_points_dep}}


class SingleDataLoader(DualDataLoader):
    def __init__(self, cfg, mode, min_points_split_ind, min_points_split_dep):
        super().__init__(cfg, mode, min_points_split_ind, min_points_split_dep)

    def create_data(self):
        if self.mode == "train":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.train_path_ind))
            self.dataset = NesymresDataset(path_ind, self.cfg.ind.dataset_train)
        elif self.mode == "eval":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.val_path_ind))
            dataset = NesymresDataset(path_ind, self.cfg.ind.dataset_val)
            self.dataset = Subset(dataset, self.cfg.mcts.eval.dataset_indices)
        elif self.mode == "test":
            path_ind = Path(hydra.utils.to_absolute_path(self.cfg.val_path_ind))
            dataset = NesymresDataset(path_ind, self.cfg.dataset_val_ind)
            self.dataset = Subset(dataset, self.cfg.mcts.test.dataset_indices)

    def init_data_iter(self):
        if self.mode == "train":
            cfg_ind = self.cfg.ind.dataset_train
            shuffle = True
        elif self.mode == "eval":
            cfg_ind = self.cfg.ind.dataset_val
            shuffle = False
        elif self.mode == "test":
            cfg_ind = self.cfg.ind.dataset_val
            shuffle = False
        else:
            cfg_ind = None
            shuffle = None

        self.data_loader = DataLoader(self.dataset, batch_size=1, shuffle=shuffle, drop_last=True,
                                      pin_memory=False, collate_fn=partial(custom_collate_fn,
                                                                           cfg=cfg_ind))

        self.data_iter = iter(self.data_loader)

    def prepare_data(self):
        while True:
            try:
                self.data = next(self.data_iter)

                points_ind = self.data[0][0].contiguous()
                train_points_ind, eval_points_ind = self._prepare_individual(points_ind, self.min_points_split_ind)

                break
            except StopIteration:
                self.data_iter = iter(self.data_loader)
            except:
                continue
        return {"ind": {"train": train_points_ind, "eval": eval_points_ind},
                "dep": {"train": T.tensor([]), "eval": T.tensor([])}}