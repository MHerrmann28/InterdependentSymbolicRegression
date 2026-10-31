import time
import hydra
from src.pretrain.P2.generate_data.seq_bs import BeamSearchProcess
from src.pretrain.P2.generate_data.collectServer import CollectServer
from multiprocessing import Queue, Event, set_start_method
from src.inferenceServer import create_nn_processes
from Utils.utils import generate_word2id_id2word, generate_interd_eval_cfg, generate_interd_train_cfg
from pathlib import Path
from Utils.nesymres.data.data import InterdependentNesymresDataset, NesymresDataset
import math


@hydra.main(version_base="1.3", config_path="../../../../conf", config_name="training/p2/generate")
def main(cfg):
    n_workers_eval = cfg.n_workers
    n_workers_train = cfg.n_workers
    n_nns = cfg.n_nn

    assert(n_nns == n_workers_train)
    assert (n_nns == n_workers_eval)

    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, _ = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep

    path_ind = Path(hydra.utils.to_absolute_path(cfg.val_path_ind))
    path_dep = Path(hydra.utils.to_absolute_path(cfg.val_path_dep))

    if cfg.couple_mode == 'single':
        dataset_len = NesymresDataset(path_ind, cfg.ind.dataset_val).len
    else:
        dataset_len = InterdependentNesymresDataset(path_ind, path_dep, cfg.ind.dataset_val, cfg.dep.dataset_val).len
    split_size = math.ceil(dataset_len / n_workers_eval)
    indices_split = [list(range(i * split_size, min((i + 1) * split_size, dataset_len))) for i in
                     range(n_workers_eval)]

    results_queue = Queue()
    inference_task_queues_ind = [Queue() for _ in range(n_nns)]
    inference_task_queues_dep = [Queue() for _ in range(n_nns)]
    stop_event = Event()
    stop_event_eval = Event()
    inference_result_queues = [Queue() for _ in range(n_workers_eval + n_workers_train)]
    heartbeat_queues = [Queue() for _ in range(n_workers_eval + n_workers_train)]
    data_queue = Queue()

    ind_nn, dep_nn = create_nn_processes(
        n_nns, cfg,
        inference_task_queues_ind,
        inference_task_queues_dep,
        inference_result_queues,
        stop_event
    )
    workers_eval = []
    workers_train = []
    cs_eval = create_workers(cfg,
                   data_queue,
                   inference_task_queues_ind,
                   inference_task_queues_dep,
                   inference_result_queues,
                   results_queue,
                   heartbeat_queues,
                   stop_event_eval,
                   workers_eval,
                   n_workers_eval,
                   indices=indices_split)
    [w.join() for w in workers_eval]
    while not data_queue.empty():
        time.sleep(1)
    stop_event_eval.set()

    create_workers(cfg,
                   data_queue,
                   inference_task_queues_ind,
                   inference_task_queues_dep,
                   inference_result_queues,
                   results_queue,
                   heartbeat_queues,
                   stop_event,
                   workers_train,
                   n_workers_train,
                   offset=n_workers_eval,
                   mode='train')
    [w.join() for w in workers_train]
    while not data_queue.empty():
        time.sleep(1)
    stop_event.set()


def create_workers(cfg, dq, itqi, itqd, irqs, result_q, hqs, stop_event, worker_list, n, offset=0, indices=[], mode='eval'):
    cs = CollectServer(cfg, dq, stop_event, mode)
    cs.start()

    for i in range(n):
        if mode == 'eval':
            w_cfg = generate_interd_eval_cfg(cfg, indices[i])
        else:
            w_cfg = generate_interd_train_cfg(cfg)

        worker_list.append(BeamSearchProcess(w_cfg,
                                             name=f'BSWorker{i}',
                                             dq=dq,
                                             rq_idx=offset + i,
                                             itqi=itqi[i],
                                             itqd=itqd[i],
                                             irq=irqs[offset + i],
                                             result_q=result_q,
                                             global_stop_event=stop_event,
                                             heartbeat_q=hqs[offset + i]))

    [w.start() for w in worker_list]
    return cs


if __name__ == "__main__":
    set_start_method("spawn")
    main()