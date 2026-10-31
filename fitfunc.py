import hydra
from Utils.utils import generate_word2id_id2word, generate_interd_fit_cfg
from src.dual_mcts import DualMCTSProcess
from src.inferenceServer import create_nn_processes
from multiprocessing import Queue, Event, set_start_method
import torch as T


@hydra.main(version_base="1.3", config_path="conf", config_name="fitfunc")
def main(cfg):
    n_workers = cfg.n_workers
    n_nns = cfg.n_nn

    # generate word-id mappings for MCTS Process
    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, _ = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep
    w_cfg = generate_interd_fit_cfg(cfg)

    # example data
    # f(x) = x
    points_ind = T.tensor([[1.134537696838379, 1.6154308319091797, -3.6471080780029297, -5.971038818359375, 3.374603271484375, 5.4888916015625, -7.0255632400512695, -7.3541107177734375, 6.530481338500977, 2.405158042907715, -1.5688161849975586, 1.6104249954223633, -8.967226028442383, 6.767152786254883, 4.644321441650391, 1.8476924896240234, -3.613614082336426, 4.4721879959106445, -9.628639221191406, 7.824909210205078], [1.134537696838379, 1.6154308319091797, -3.6471080780029297, -5.971038818359375, 3.374603271484375, 5.4888916015625, -7.0255632400512695, -7.3541107177734375, 6.530481338500977, 2.405158042907715, -1.5688161849975586, 1.6104249954223633, -8.967226028442383, 6.767152786254883, 4.644321441650391, 1.8476924896240234, -3.613614082336426, 4.4721879959106445, -9.628639221191406, 7.824909210205078]])
    # h(x', f(x')) = c + f(x')
    points_dep = T.tensor([[3.8626346588134766, 1.7140731811523438, -6.68662691116333, 5.010497093200684, 6.497987747192383, 2.7238073348999023, -5.777041435241699, 9.984241485595703, -2.3428006172180176, -2.4745030403137207, -0.6619701385498047, 1.1098394393920898, -1.0679025650024414, -5.0903167724609375, -7.992122650146484, 4.881745338439941, -1.208578109741211, -8.247330665588379, 5.179553985595703, -1.7269773483276367], [12.76987075805664, 5.666726112365723, -22.10599136352539, 16.56470489501953, 21.482349395751953, 9.004907608032227, -19.098899841308594, 33.007904052734375, -7.745299816131592, -8.180707931518555, -2.1884734630584717, 3.6691293716430664, -3.5304861068725586, -16.828588485717773, -26.421958923339844, 16.139049530029297, -3.9955596923828125, -27.26567840576172, 17.123605728149414, -5.709387302398682]])

    # queue with findings:
    results_queue = Queue()

    # queue to send data to nns
    inference_task_queue_ind = Queue()
    inference_task_queue_dep = Queue()

    # nn answers
    inference_result_queues = [Queue() for _ in range(n_workers)]

    # stop processes if needed
    stop_event = Event()

    # start guiding nn processes
    ind_nn, dep_nn = create_nn_processes(n_nns, cfg, [inference_task_queue_ind], [inference_task_queue_dep], inference_result_queues, stop_event)

    w = DualMCTSProcess(w_cfg,
                        name=f'MCTSWorker',
                        rq_idx=0,
                        global_stop_event=stop_event,
                        itqi=inference_task_queue_ind,
                        itqd=inference_task_queue_dep,
                        irq=inference_result_queues[0],
                        result_q=results_queue)

    w.fit(points_ind, points_dep)
    stop_event.set()
    inference_task_queue_ind.put(None)
    inference_task_queue_dep.put(None)


if __name__ == '__main__':
    set_start_method("spawn")
    main()