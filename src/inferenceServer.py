import multiprocessing
import torch as T
import Utils.utils as myUtils
from torch import set_float32_matmul_precision
from src.architectures.pvgnn import PVGNN, PVGNND
import queue as q
import torch.nn.functional as F
from torch_geometric.data import Batch
import numpy as np
import time
from abc import ABC, abstractmethod


class InferenceServer(multiprocessing.Process, ABC):
    def __init__(self, name, cfg, tq, rqs, stop_event):
        super().__init__()

        self.name = name
        self.cfg = cfg
        self.tq = tq
        self.rqs = rqs
        self.stop_event = stop_event
        self.model = None
        self.loaded_checkpoint = multiprocessing.Event()

    def collect_batch(self, max_batch_size=256, max_wait_ms=5):
        first = self.tq.get()
        if first is None:
            return None

        batch = [first]
        deadline = time.monotonic() + max_wait_ms / 1000.0

        while len(batch) < max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                request = self.tq.get(timeout=remaining)
            except q.Empty:
                break

            if request is None:
                break

            batch.append(request)

        return batch

    def make_batch(self, requests):
        graphs = Batch.from_data_list([g for r in requests for g in r.graphs])
        ncs = T.tensor([n for r in requests for n in r.ncs], dtype=T.long)
        return graphs, ncs, self.make_point_batch(requests)

    @abstractmethod
    def make_point_batch(self, requests):
        pass

    @abstractmethod
    def create_model(self):
        pass

    @abstractmethod
    def checkpoint_path(self):
        pass

    def load_model(self):
        self.model = self.create_model()
        checkpoint = myUtils.load_model(self.checkpoint_path(), self.name)

        if checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            print('Checkpoint successfully loaded.')
        else:
            raise FileNotFoundError(f"{self.name}: no checkpoint found at {self.checkpoint_path()}")

    @abstractmethod
    def forward(self, graphs, points):
        pass

    def process_predictions(self, predictions, ncs):
        logits = predictions["policy"].cpu()
        values = predictions["value"].cpu()
        logits = logits.permute(1, 0, 2).contiguous()
        priors = F.softmax(logits, dim=2).numpy()
        log_priors = F.log_softmax(logits, dim=2).numpy()
        indices = np.arange(priors.shape[0])
        priors = priors[indices, ncs, :]
        log_priors = log_priors[indices, ncs, :]
        values = values.permute(1, 0, 2).contiguous()
        values = values.numpy()
        values = values[indices, ncs, :]

        return {"value": values, "action": priors, "log": log_priors}

    def send_results(self, requests, prediction):
        offset = 0
        for request in requests:
            end = offset + request.batch_size
            out_data = {"t_id": request.t_id,
                        "prediction": {
                            "value": prediction["value"][offset:end],
                            "action": prediction["action"][offset:end],
                            "log": prediction["log"][offset:end]}
                        }
            self.rqs[request.c_id].put(out_data)
            offset = end

    def run(self):
        print(f"{self.name}: Current process PID: {multiprocessing.current_process().pid}")
        set_float32_matmul_precision("high")

        self.load_model()
        self.loaded_checkpoint.set()

        while not self.stop_event.is_set():
            requests = self.collect_batch()

            if requests is None:
                break

            graphs, ncs, points = self.make_batch(requests)
            graphs = graphs.to(self.model.device, non_blocking=True)
            points = self.move_points_to_device(points)

            with T.inference_mode():
                predictions = self.forward(graphs, points)

            prediction = self.process_predictions(predictions, ncs)

            self.send_results(requests, prediction)

    def move_points_to_device(self, points):
        if isinstance(points, tuple):
            return tuple(p.to(self.model.device, non_blocking=True) for p in points)
        return points.to(self.model.device, non_blocking=True)


class IndInferenceServer(InferenceServer):

    def create_model(self):
        return PVGNN(self.cfg.ind.architecture)

    def checkpoint_path(self):
        return self.cfg.model_load_path_ind

    def make_point_batch(self, requests):
        return T.stack([p for r in requests for p in r.points_ind])

    def forward(self, graphs, points):
        return self.model(graphs, points)


class DepInferenceServer(InferenceServer):

    def create_model(self):
        return PVGNND(self.cfg.dep.architecture)

    def checkpoint_path(self):
        return self.cfg.model_load_path_dep

    def make_point_batch(self, requests):
        points_ind = T.stack([p for r in requests for p in r.points_ind])
        points_dep = T.stack([p for r in requests for p in r.points_dep])
        return points_ind, points_dep

    def forward(self, graphs, points):
        points_ind, points_dep = points
        return self.model(graphs, points_ind, points_dep)


def create_nn_processes(n_nns, cfg, inference_task_queue_ind, inference_task_queue_dep, inference_result_queues, stop_event):
    ind_inf_servers = []
    dep_inf_servers = []

    for i in range(n_nns):
        i_s = IndInferenceServer("InferenceServerInd",
                              cfg,
                              tq=inference_task_queue_ind[i],
                              rqs=inference_result_queues,
                              stop_event=stop_event)

        d_s = DepInferenceServer("InferenceServerDep",
                                 cfg,
                                 tq=inference_task_queue_dep[i],
                                 rqs=inference_result_queues,
                                 stop_event=stop_event)

        ind_inf_servers.append(i_s)
        dep_inf_servers.append(d_s)

    [w.start() for w in ind_inf_servers]
    [w.start() for w in dep_inf_servers]

    return ind_inf_servers, dep_inf_servers