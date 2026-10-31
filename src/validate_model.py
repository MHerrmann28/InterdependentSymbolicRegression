from pathlib import Path
import hydra
from functools import partial
from Utils.nesymres.data.data import InterdependentNesymresDataset, Equation
import math
from Utils.utils import generate_word2id_id2word, generate_interd_test_cfg
from src.dual_mcts import DualMCTSProcess
from src.inferenceServer import create_nn_processes
from multiprocessing import Queue, Event, set_start_method
import numpy as np
import time
import json
from Utils.cache import EvalCacheEntry
from src.nesymresp import NesyremWorker
from copy import deepcopy
from Utils.reward import RewardMetrics
from Utils.comm import send_final_payload, create_failed_payload


@hydra.main(version_base="1.3", config_path="../conf", config_name="validation")
def main(cfg):
    n_workers = cfg.n_workers
    n_nns = cfg.n_nn

    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, _ = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep

    path_ind = Path(hydra.utils.to_absolute_path(cfg.val_path_ind))
    path_dep = Path(hydra.utils.to_absolute_path(cfg.val_path_dep))

    dataset_len = InterdependentNesymresDataset(path_ind, path_dep, cfg.ind.dataset_val, cfg.dep.dataset_val).len
    split_size = math.ceil(dataset_len / cfg.n_workers)
    indices_split = [list(range(i * split_size, min((i + 1) * split_size, dataset_len))) for i in
                     range(n_workers)]

    results_queue = Queue()
    inference_task_queue_ind = Queue()
    inference_task_queue_dep = Queue()
    stop_event = Event()
    inference_result_queues = [Queue() for _ in range(n_workers)]

    configs = [
        {"ind_samples": 20, "dep_samples": 20, "ind_bs": 128, "dep_bs": 128},
        {"ind_samples": 50, "dep_samples": 50, "ind_bs": 128, "dep_bs": 128},
        {"ind_samples": 100, "dep_samples": 100, "ind_bs": 128, "dep_bs": 128},
        {"ind_samples": 250, "dep_samples": 250, "ind_bs": 64, "dep_bs": 64},
        {"ind_samples": 500, "dep_samples": 500, "ind_bs": 32, "dep_bs": 32},
        {"ind_samples": 20, "dep_samples": 500, "ind_bs": 128, "dep_bs": 32},
        {"ind_samples": 500, "dep_samples": 20, "ind_bs": 32, "dep_bs": 128},
    ]

    if cfg.model == "dual_mcts":
        ind_nn, dep_nn = create_nn_processes(
            n_nns, cfg,
            [inference_task_queue_ind],
            [inference_task_queue_dep],
            inference_result_queues,
            stop_event
        )

        for i, config in enumerate(configs):
            print(f"Running configuration {i + 1}/{len(configs)}: {config}")

            objective_dual(
                config=config,
                cfg=cfg,
                indices=indices_split,
                stop_event=stop_event,
                inference_task_queue_ind=inference_task_queue_ind,
                inference_task_queue_dep=inference_task_queue_dep,
                inference_result_queues=inference_result_queues,
                result_q=results_queue
            )

    else:
        for i, config in enumerate(configs):
            print(f"Running configuration {i + 1}/{len(configs)}: {config}")

            objective_nesyrem(
                config=config,
                cfg=cfg,
                indices=indices_split,
                result_q=results_queue
            )


def objective_dual(config, cfg, indices, stop_event, inference_task_queue_ind, inference_task_queue_dep,
                 inference_result_queues, result_q):
    n_workers = cfg.n_workers
    mcts_workers = []
    heartbeat_queues = [Queue() for _ in range(n_workers)]
    cfgs = []

    for i in range(n_workers):
        w_cfg = generate_interd_test_cfg(cfg, indices[i])
        w_cfg.ind.dataset_val.max_number_of_points = config["ind_samples"]
        w_cfg.dep.dataset_val.max_number_of_points = config["dep_samples"]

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

    while True:
        while not result_q.empty():
            data = result_q.get()
            log_data(data, cfg, config)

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
                    add_failed_payload(result_q, cfgs[i].mcts.eval.dataset_indices[last_sample[i]])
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

    time.sleep(0.1)
    while not result_q.empty():
        data = result_q.get()
        log_data(data, cfg, config)


def objective_nesyrem(config, cfg, indices, result_q):
    n_workers = cfg.n_workers
    mcts_workers = []
    heartbeat_queues = [Queue() for _ in range(n_workers)]
    cfgs = []

    for i in range(n_workers):
        w_cfg = generate_interd_test_cfg(cfg, indices[i])
        w_cfg.ind.dataset_val.max_number_of_points = config["ind_samples"]
        w_cfg.dep.dataset_val.max_number_of_points = config["dep_samples"]

        w = NesyremWorker(cfg=w_cfg, result_q=result_q, heartbeat_q=heartbeat_queues[i],
                          beam_sizes=[config["ind_bs"], config["dep_bs"]])
        mcts_workers.append(w)
        cfgs.append(w_cfg)

    [w.start() for w in mcts_workers]
    last_start = [time.time()] * n_workers
    last_stage = [None] * n_workers
    last_sample = [0] * n_workers
    timeout = 1000

    while True:
        while not result_q.empty():
            data = result_q.get()
            log_data(data, cfg, config, nesyrem=True)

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
                    add_failed_payload(result_q, cfgs[i].mcts.eval.dataset_indices[last_sample[i]])
                    new_worker_fn = new_nesyrem_worker(result_q, heartbeat_queues[i], config)
                    restart_worker(i, cfgs, last_sample, last_start, mcts_workers, new_worker_fn)

        if all_done:
            break
        time.sleep(0.01)

    time.sleep(0.1)
    while not result_q.empty():
        data = result_q.get()
        log_data(data, cfg, config, nesyrem=True)


def new_nesyrem_worker(result_q, heartbeat_queue, config):
    return partial(NesyremWorker,
                   result_q=result_q,
                   heartbeat_q=heartbeat_queue,
                   beam_sizes=[config["ind_bs"], config["dep_bs"]])


def new_dual_mcts_worker(i, stop_event, itqi, itqd, irq, result_q, heartbeat_q):
    return partial(DualMCTSProcess,
                   name=f'MCTSWorker{i}',
                   rq_idx=i,
                   global_stop_event=stop_event,
                   itqi=itqi,
                   itqd=itqd,
                   irq=irq,
                   result_q=result_q,
                   heartbeat_q=heartbeat_q)


def restart_worker(i, cfgs, last_sample, last_start, mcts_workers, new_worker_fn):
    remaining = cfgs[i].mcts.eval.dataset_indices[last_sample[i] + 1:]
    if remaining:
        new_cfg = generate_interd_test_cfg(cfgs[i], remaining)
        cfgs[i] = deepcopy(new_cfg)
        new_w = new_worker_fn(cfg=cfgs[i])
        new_w.start()
        mcts_workers[i] = new_w
        last_start[i] = time.time()
    else:
        mcts_workers[i] = None


def check_heartbeat(i, hqs, last_start, last_stage, last_sample, now):
    heartbeat = hqs[i].get(block=False)
    last_start[i] = time.time()
    last_stage[i] = heartbeat["stage"]
    last_sample[i] = heartbeat["sample"]
    elapsed = now - last_start[i]

    return elapsed


def terminate_worker(w):
    w.terminate()
    w.join(timeout=5)


def add_failed_payload(result_q, index):
    tmp_data_ind = Equation(code=None,
                        expr="",
                        coeff_dict={},
                        variables=[],
                        support=(0.0, 0.0),
                        index=-1)
    tmp_data_dep = Equation(code=None,
                            expr="",
                            coeff_dict={},
                            variables=[],
                            support=(0.0, 0.0),
                            index=index)

    data = []
    data.append(None)
    data.append(None)
    data.append(None)
    data.append([(tmp_data_ind, tmp_data_dep)])

    payload = create_failed_payload(data, 750.0)
    send_final_payload(result_q, payload)


def log_data(data, cfg, config, nesyrem=False):
    ind_n = config["ind_samples"]
    dep_n = config["dep_samples"]
    index = data["index_dep"]
    path = Path(f"Evals/{cfg.dep.dataset_val.domain_mode}/{dep_n}/{ind_n}/eq_{index}.json")
    path.parent.mkdir(parents=True, exist_ok=True)

    if not nesyrem:
        data["solutions_combined"] = {i: value for i, value in enumerate(data["solutions_combined"].values())}
    f = open(path, "w")
    json.dump(data, f, indent=2, default=default_serializer)
    f.close()


def default_serializer(obj):
    if isinstance(obj, EvalCacheEntry):
        return {"expr": obj.eval_expr, "expr_skel": obj.expr, "test": obj.test, "train": obj.train}
    if isinstance(obj, RewardMetrics):
        return {"is_close_95": obj.metrics.is_close_95, "is_close": obj.metrics.is_close_mean, "r2": obj.metrics.r2, "mse": obj.metrics.mse, "nrmse": obj.metrics.nrmse, "reward": obj.reward, "reward_c": obj.reward_c}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


if __name__ == "__main__":
    set_start_method("spawn")
    main()