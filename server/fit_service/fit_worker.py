import logging
import traceback
from multiprocessing import get_context
import time

import hydra
import torch as T

from server.fit_service.protocol import READY_MESSAGE_ID
from server.job.schemas import JobState
from server.logging_config import configure_logging
from src.dual_mcts import DualMCTSProcess
from src.inferenceServer import create_nn_processes
from Utils.utils import generate_interd_fit_cfg, generate_word2id_id2word

logger = logging.getLogger(__name__)

_NN_SHUTDOWN_TIMEOUT_SECS = 10


def load_cfg(overrides=()):
    # config_path is relative to THIS file: server/fit_service/ -> <repo root>/conf
    with hydra.initialize(version_base="1.3", config_path="../../conf"):
        cfg = hydra.compose(config_name="fitfunc", overrides=list(overrides))
    word2id_ind, _ = generate_word2id_id2word(cfg.ind, False)
    cfg.ind.word2id = word2id_ind
    word2id_dep, _ = generate_word2id_id2word(cfg.dep, True)
    cfg.dep.word2id = word2id_dep
    return cfg


def to_json(best):
    """Converts an internal best-model tuple into plain data matching `Solution`."""
    if best is None:
        return None
    return {
        "f": str(best[0].eval_expr),
        "g": str(best[1].eval_expr),
        "nrmse": float(best[3]["nrmse"]),
    }


def fit_worker(job_q, done_q, overrides=(), log_level="INFO"):
    """
    Entry point of the worker process (started with spawn by FitService).
    Loads config and models once, then processes jobs one after another.
    Protocol: see server/fit_service/protocol.py
    """
    configure_logging(log_level)  # spawned process: logging config is not inherited
    T.set_float32_matmul_precision("high")

    logger.info("Loading config (overrides: %s)", list(overrides) or "none")
    cfg = load_cfg(overrides)
    w_cfg = generate_interd_fit_cfg(cfg)

    ctx = get_context("spawn")
    inference_result_queues = [ctx.Queue()]
    inference_task_queue_ind = ctx.Queue()
    inference_task_queue_dep = ctx.Queue()
    nn_stop = ctx.Event()  # only for the NN servers, a finished job must not stop them
    ind_nn, dep_nn = create_nn_processes(1, cfg, [inference_task_queue_ind], [inference_task_queue_dep],
                                         inference_result_queues, nn_stop)
    logger.info("Inference servers started")

    try:
        servers = [*ind_nn, *dep_nn]
        while not all(s.loaded_checkpoint.is_set() for s in servers):
            if not all(s.is_alive() for s in servers):
                raise RuntimeError("Inference server failed to load its model (see log above)")
            time.sleep(0.5)

        done_q.put((READY_MESSAGE_ID, "ready", None))

        while True:
            job = job_q.get()
            if job is None:  # poison pill
                logger.info("Shutdown signal received")
                break

            job_id, points_ind, points_dep = job
            done_q.put((job_id, JobState.RUNNING.value, None))
            logger.info("Job %s started", job_id)
            try:
                # new instance per job: caches must not leak from one job into the next
                w = DualMCTSProcess(w_cfg,
                                    name="MCTSWorker",
                                    rq_idx=0,
                                    global_stop_event=None,
                                    itqi=inference_task_queue_ind,
                                    itqd=inference_task_queue_dep,
                                    irq=inference_result_queues[0])
                res = w.fit(T.tensor(points_ind), T.tensor(points_dep))
                if res is None:
                    done_q.put((job_id, JobState.FAILED.value, "fit returned no result"))
                else:
                    combined, mcts, rollout = res
                    done_q.put((job_id, JobState.DONE.value, {
                        "combined": to_json(combined),
                        "mcts": to_json(mcts),
                        "rollout": to_json(rollout),
                    }))
            except Exception:
                logger.exception("Job %s failed", job_id)
                done_q.put((job_id, JobState.FAILED.value, traceback.format_exc()))
    finally:
        nn_stop.set()
        inference_task_queue_ind.put(None)
        inference_task_queue_dep.put(None)
        for proc in [*ind_nn, *dep_nn]:
            proc.join(timeout=_NN_SHUTDOWN_TIMEOUT_SECS)
            if proc.is_alive():
                logger.warning("Inference server %s did not stop, terminating it", proc.name)
                proc.terminate()
        logger.info("Fit worker stopped")
