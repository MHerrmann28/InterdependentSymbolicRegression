from multiprocessing import Process
import multiprocessing
import torch as T
from Utils.nesymres.architectures.model import Model
from Utils.nesymres.data.dclasses import FitParams, BFGSParams
from functools import partial
import torch
from sympy import lambdify
import json
import time
from Utils.comm import send_heartbeat, create_failed_payload, create_payload, send_final_payload
from Utils.eval_model import evaluate_best_model
from Utils.dataLoader import DualDataLoader
import hydra
from pathlib import Path


class NesyremWorker(Process):
    def __init__(self, cfg, result_q, heartbeat_q, beam_sizes):
        super().__init__()
        self.batch_size = cfg.mcts.eval_batch
        self.loader = DualDataLoader(cfg, "eval", cfg.ind.mcts.min_points_split,
                                     cfg.dep.mcts.min_points_split)
        self.loader.create_data()
        self.cfg = cfg
        self.result_q = result_q
        self.heartbeat_q = heartbeat_q
        self.beam_sizes = beam_sizes

        self.cfg_path = Path(hydra.utils.to_absolute_path(self.cfg.nesymres.cfg))
        self.eq_setting_path = Path(hydra.utils.to_absolute_path(self.cfg.nesymres.eq_setting))
        self.model_path = Path(hydra.utils.to_absolute_path(self.cfg.nesymres.model))

    def _prepare_data(self):
        data = self.loader.prepare_data()
        self.train_points_ind = data["ind"]["train"]
        self.train_points_dep = data["dep"]["train"]
        self.eval_points_ind = data["ind"]["eval"]
        self.eval_points_dep = data["dep"]["eval"]

    def run(self):
        """
        Run/main method for MCTS thread
        :return:
        """
        T.set_float32_matmul_precision('high')
        print(f"{self.name}: Current process PID: {multiprocessing.current_process().pid}")
        self.loader.init_data_iter()

        import warnings
        import numpy as np
        import omegaconf

        warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)

        with open(self.eq_setting_path, 'r') as json_file:
            eq_setting = json.load(json_file)

        cfg = omegaconf.OmegaConf.load(self.cfg_path)

        import warnings
        warnings.filterwarnings("ignore", category=UserWarning)
        import logging
        logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

        for i in range(self.cfg.mcts.episodes):
            print(f"Start next episode: {i}, {self.name}")
            send_heartbeat(self.heartbeat_q, "data", i)
            self._prepare_data()

            cfg.inference.beam_size = self.beam_sizes[0]
            bfgs_ind = BFGSParams(
                activated=cfg.inference.bfgs.activated,
                n_restarts=cfg.inference.bfgs.n_restarts,
                add_coefficients_if_not_existing=cfg.inference.bfgs.add_coefficients_if_not_existing,
                normalization_o=cfg.inference.bfgs.normalization_o,
                idx_remove=cfg.inference.bfgs.idx_remove,
                normalization_type=cfg.inference.bfgs.normalization_type,
                stop_time=cfg.inference.bfgs.stop_time,
            )

            params_fit_ind = FitParams(word2id=eq_setting["word2id"],
                                   id2word={int(k): v for k, v in eq_setting["id2word"].items()},
                                   una_ops=eq_setting["una_ops"],
                                   bin_ops=eq_setting["bin_ops"],
                                   total_variables=list(eq_setting["total_variables"]),
                                   total_coefficients=list(eq_setting["total_coefficients"]),
                                   rewrite_functions=list(eq_setting["rewrite_functions"]),
                                   bfgs=bfgs_ind,
                                   beam_size=cfg.inference.beam_size
                                   # This parameter is a tradeoff between accuracy and fitting time
                                   )

            cfg.inference.beam_size = self.beam_sizes[1]
            bfgs_dep = BFGSParams(
                activated=cfg.inference.bfgs.activated,
                n_restarts=cfg.inference.bfgs.n_restarts,
                add_coefficients_if_not_existing=cfg.inference.bfgs.add_coefficients_if_not_existing,
                normalization_o=cfg.inference.bfgs.normalization_o,
                idx_remove=cfg.inference.bfgs.idx_remove,
                normalization_type=cfg.inference.bfgs.normalization_type,
                stop_time=cfg.inference.bfgs.stop_time,
            )

            params_fit_dep = FitParams(word2id=eq_setting["word2id"],
                                       id2word={int(k): v for k, v in eq_setting["id2word"].items()},
                                       una_ops=eq_setting["una_ops"],
                                       bin_ops=eq_setting["bin_ops"],
                                       total_variables=list(eq_setting["total_variables"]),
                                       total_coefficients=list(eq_setting["total_coefficients"]),
                                       rewrite_functions=list(eq_setting["rewrite_functions"]),
                                       bfgs=bfgs_dep,
                                       beam_size=cfg.inference.beam_size
                                       # This parameter is a tradeoff between accuracy and fitting time
                                       )

            model = Model.load_from_checkpoint(self.model_path, cfg=cfg.architecture)
            model.eval()
            if torch.cuda.is_available():
                model.cuda()

            fitfunc = partial(model.fitfunc, cfg_params=params_fit_ind)

            X_1 = self.train_points_ind[0]
            X = torch.zeros(X_1.shape[0], 3, dtype=X_1.dtype, device=X_1.device)
            X[:, 0] = X_1
            y = self.train_points_ind[1]
            send_heartbeat(self.heartbeat_q, "start_ind", i)
            try:
                start = time.time()
                output_ind = fitfunc(X, y)
            except Exception as e:
                #self.send_failed_payload()
                send_final_payload(self.result_q, create_failed_payload(self.loader.data, 750.0))
                continue

            X_1 = self.train_points_dep[0]
            X = torch.zeros(X_1.shape[0], 3, dtype=X_1.dtype, device=X_1.device)
            X[:, 1] = X_1
            y = self.train_points_dep[1]

            found_ind_expr = output_ind['best_bfgs_preds'][0].replace("x_2", "0").replace("x_3", "0")
            found_ind_expr_tmp = output_ind['best_bfgs_preds'][0].replace("x_2", "0").replace("x_3", "0").replace("x_1", "x_2")
            X_dict = {x: X[:, idx].cpu() for idx, x in enumerate(eq_setting["total_variables"])}
            X_0 = lambdify(",".join(eq_setting["total_variables"]), found_ind_expr_tmp)(**X_dict)
            X[:, 0] = X_0

            fitfunc = partial(model.fitfunc, cfg_params=params_fit_dep)

            try:
                output_dep = fitfunc(X, y)
                final_time = time.time() - start
            except Exception as e:
                #self.send_failed_payload()
                send_final_payload(self.result_q, create_failed_payload(self.loader.data, 750.0))
                continue
            send_heartbeat(self.heartbeat_q, "start_eval", i)
            end_time = time.time()
            found_dep_expr = output_dep['best_bfgs_preds'][0].replace("x_1", "x_0").replace("x_2", "x_1").replace("x_3", "0")
            final_iid_ind, final_iid_dep = evaluate_best_model(self.cfg, self.loader.data, (found_ind_expr, found_dep_expr))
            final_ood_ind, final_ood_dep = evaluate_best_model(self.cfg, self.loader.data, (found_ind_expr, found_dep_expr), mode='ood')

            c_iid_ind = final_iid_ind["C"]
            c_ood_ind = final_ood_ind["C"]
            c_iid_dep = final_iid_dep["C"]
            c_ood_dep = final_ood_dep["C"]
            print(f"Finished sample {i}, {self.name} after {end_time - start}. f(x)_c_iid: {c_iid_ind}, g(x)_c_iid: {c_iid_dep}, f(x)_c_ood: {c_ood_ind}, g(x)_c_ood: {c_ood_dep}")
            #self.send_payload(final_time, final_iid, final_ood, 0.0, 0.0, 0.0, (found_ind_expr, found_dep_expr))

            final_iid_ood = {"iid": {"ind": final_iid_ind, "dep": final_iid_dep}, "ood": {"ind": final_ood_ind, "dep": final_ood_dep}}
            ind = dep = {"C": 0.0, "R2": -1}
            iid_ood = {"iid": {"ind": ind, "dep": dep}, "ood": {"ind": ind, "dep": dep}}
            ind_hc = dep_hc = 0.0
            send_final_payload(self.result_q, create_payload(final_iid_ood,
                                                             ind_hc,
                                                             dep_hc,
                                                             iid_ood,
                                                             ind_hc,
                                                             dep_hc,
                                                             iid_ood,
                                                             ind_hc,
                                                             dep_hc,
                                                             (found_ind_expr, found_dep_expr),
                                                             None,
                                                             None,
                                                             {},
                                                             final_time,
                                                             self.loader.data))

        send_heartbeat(self.heartbeat_q, "done", 0)
        time.sleep(10.0)
