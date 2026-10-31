from pathlib import Path
import optuna
import hydra
from functools import partial
import math
from Utils.utils import generate_word2id_id2word, generate_interd_eval_cfg
from src.dual_mcts import DualMCTSProcess
from src.inferenceServer import create_nn_processes
from multiprocessing import Queue, Event, set_start_method
import numpy as np
from Utils.nesymres.data.data import InterdependentNesymresDataset
import time
from src.validate_model import check_heartbeat, terminate_worker, restart_worker, new_dual_mcts_worker, add_failed_payload


@hydra.main(version_base="1.3", config_path="../../conf", config_name="finetune")
def main(cfg):
    n_trials = cfg.hp_tuning.n_trials
    directions = cfg.hp_tuning.directions
    n_workers = cfg.n_workers
    n_nns = cfg.n_nn

    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, _ = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep

    path_ind = Path(hydra.utils.to_absolute_path(cfg.val_path_ind))
    path_dep = Path(hydra.utils.to_absolute_path(cfg.val_path_dep))
    max_dataset_len = InterdependentNesymresDataset(path_ind, path_dep, cfg.ind.dataset_val, cfg.dep.dataset_val).len

    if cfg.hp_tuning.n_problems > max_dataset_len:
        dataset_len = max_dataset_len
    else:
        dataset_len = cfg.hp_tuning.n_problems

    split_size = math.ceil(dataset_len / cfg.n_workers)
    indices_split = [list(range(i * split_size, min((i + 1) * split_size, dataset_len))) for i in
                     range(n_workers)]

    sampler = optuna.samplers.TPESampler(
        seed=cfg.hp_tuning.sampler.seed,
        multivariate=cfg.hp_tuning.sampler.multivariate,
        n_startup_trials=cfg.hp_tuning.sampler.n_startup_trials
    )

    study = optuna.create_study(
        directions=directions,
        sampler=sampler,
        storage=f"sqlite:///{cfg.study_path}/my_study.db",
        study_name="mcts_tuning",
        load_if_exists=True,
    )

    results_queue = Queue()
    inference_task_queue_ind = Queue()
    inference_task_queue_dep = Queue()
    stop_event = Event()
    inference_result_queues = [Queue() for _ in range(n_workers)]

    ind_inf_servers, dep_inf_servers = create_nn_processes(n_nns,
                                                           cfg,
                                                           [inference_task_queue_ind],
                                                           [inference_task_queue_dep],
                                                           inference_result_queues,
                                                           stop_event)

    objective = partial(objective_fn,
                        cfg=cfg,
                        indices=indices_split,
                        stop_event=stop_event,
                        inference_task_queue_ind=inference_task_queue_ind,
                        inference_task_queue_dep=inference_task_queue_dep,
                        inference_result_queues=inference_result_queues,
                        result_q=results_queue)

    print(f"Starting Hyperparameter optimization with {n_trials} trails using {n_workers} MCTS workers.")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)


def objective_fn(trial, cfg, indices, stop_event, inference_task_queue_ind, inference_task_queue_dep,
                 inference_result_queues, result_q):
    n_workers = cfg.n_workers
    objectives = cfg.hp_tuning.objectives
    user_attribs = cfg.hp_tuning.user_attribs
    metric = cfg.hp_tuning.metric
    mcts_workers = []
    heartbeat_queues = [Queue() for _ in range(n_workers)]
    cfgs = []

    if cfg.hp_tuning.tune.alpha_I:
        alpha_I = trial.suggest_float("alphaI", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.alpha_D:
        alpha_D = trial.suggest_float("alphaD", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.beta:
        beta = trial.suggest_float("beta", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.gamma:
        gamma = trial.suggest_float("gamma", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.delta_I:
        delta_I = trial.suggest_float("deltaI", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.delta_D:
        delta_D = trial.suggest_float("deltaD", 0.0, 1.0, step=0.01)
    if cfg.hp_tuning.tune.epsilon_I:
        epsilon_I = trial.suggest_float("epsilonI", 0.005, 0.2, step=0.01)
    if cfg.hp_tuning.tune.epsilon_D:
        epsilon_D = trial.suggest_float("epsilonD", 0.005, 0.2, step=0.01)

    for i in range(n_workers):
        w_cfg = generate_interd_eval_cfg(cfg, indices[i])
        if cfg.hp_tuning.tune.alpha_I:
            w_cfg.mcts.alpha_I = alpha_I
        if cfg.hp_tuning.tune.alpha_D:
            w_cfg.mcts.alpha_D = alpha_D
        if cfg.hp_tuning.tune.beta:
            w_cfg.mcts.beta = beta
        if cfg.hp_tuning.tune.gamma:
            w_cfg.mcts.gamma = gamma
        if cfg.hp_tuning.tune.delta_I:
            w_cfg.mcts.delta_I = delta_I
        if cfg.hp_tuning.tune.delta_D:
            w_cfg.mcts.delta_D = delta_D
        if cfg.hp_tuning.tune.epsilon_I:
            w_cfg.mcts.epsilon_I = epsilon_I
        if cfg.hp_tuning.tune.epsilon_D:
            w_cfg.mcts.epsilon_D = epsilon_D

        w = DualMCTSProcess(w_cfg,
                            name=f'MCTSWorker{i}',
                            rq_idx=i,
                            global_stop_event=stop_event,
                            itqi=inference_task_queue_ind,
                            itqd=inference_task_queue_dep,
                            irq=inference_result_queues[i],
                            result_q=result_q,
                            heartbeat_q=heartbeat_queues[i])
        mcts_workers.append(w)
        cfgs.append(w_cfg)

    [w.start() for w in mcts_workers]
    last_start = [time.time()] * n_workers
    last_stage = [None] * n_workers
    last_sample = [0] * n_workers
    timeout = 300

    objs = {}
    for o in objectives:
        objs[o] = []

    attribs = {}
    for u in user_attribs:
        attribs[u] = []

    while True:
        while not result_q.empty():
            data = result_q.get()
            log_data(data, objs, attribs, metric)

        all_done = True
        now = time.time()

        for i, w in enumerate(mcts_workers):
            if w is None:
                continue
            if w.is_alive():
                all_done = False
                try:
                    elapsed = check_heartbeat(i, heartbeat_queues, last_start, last_stage, last_sample, now)
                    if last_start[i] == "done":
                        terminate_worker(w)
                        mcts_workers[i] = None
                except:
                    elapsed = now - last_start[i]

                if elapsed > timeout:
                    terminate_worker(w)
                    add_failed_payload(result_q)
                    new_worker_fn = new_dual_mcts_worker(i,
                                                         stop_event,
                                                         inference_task_queue_ind,
                                                         inference_task_queue_dep,
                                                         inference_result_queues[i],
                                                         result_q,
                                                         heartbeat_queues[i])
                    restart_worker(i, cfgs, last_sample, last_start, mcts_workers, new_worker_fn)

        if all_done:
            break
        time.sleep(0.01)

    while not result_q.empty():
        data = result_q.get()
        log_data(data, objs, attribs, metric)

    for o in objs.keys():
        objs[o] = np.array(objs[o]).mean()
    for u in attribs.keys():
        attribs[u] = np.array(attribs[u]).mean()
        trial.set_user_attr(u, attribs[u])
        print(f'{u}: {attribs[u]}')

    if "penalized_gap" in objectives and "f_gap" in user_attribs and "g_gap" in user_attribs:
        penalized_gap = max(0.0, attribs["f_gap"]) + max(0.0, attribs["g_gap"])
        objs["penalized_gap"] = penalized_gap

    return tuple(objs[o] for o in objectives)


def log_data(data, objs, attribs, metric):
    for o in objs.keys():
        if o in data.keys():
            if isinstance(data[o], dict):
                objs[o].append(data[o][metric])
            else:
                objs[o].append(data[o])
    for u in attribs.keys():
        if u in data.keys():
            if isinstance(data[u], dict):
                attribs[u].append(data[u][metric])
            else:
                attribs[u].append(data[u])
        elif u == "f_gap":
            attribs[u].append(data["f_score_rollout"][metric] - data["f_score"][metric])
        elif u == "g_gap":
            attribs[u].append(data["g_score_rollout"][metric] - data["g_score"][metric])


if __name__ == "__main__":
    set_start_method("spawn")
    main()