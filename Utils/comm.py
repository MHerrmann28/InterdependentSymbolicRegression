import time
from dataclasses import dataclass


@dataclass
class MCTSPayload:
    ind_combined_iid: dict
    dep_combined_iid: dict
    ind_combined_ood: dict
    dep_combined_ood: dict
    hit_count_ind_combined: int
    hit_count_dep_combined: int
    ind_mcts_iid: dict
    dep_mcts_iid: dict
    ind_mcts_ood: dict
    dep_mcts_ood: dict
    hit_count_ind_mcts: int
    hit_count_dep_mcts: int
    ind_rollout_iid: dict
    dep_rollout_iid: dict
    ind_rollout_ood: dict
    dep_rollout_ood: dict
    hit_count_ind_rollouts: int
    hit_count_dep_rollouts: int
    data: object


@dataclass
class RequestInd:
    c_id: int
    t_id: int
    task: str
    graphs: list
    ncs: list
    points_ind: object
    batch_size: int


@dataclass
class RequestDep(RequestInd):
    points_dep: object


def query_nn(consumer_id, task_id, itq, irq, net_type, task, batched, graph, points, nc):
    """
    Send data to NN server to be queried
    :param consumer_id: id of this process
    :param task_id: id of this task
    :param itq: target queue of nn
    :param irq: respond queue of the calling process
    :param net_type: type which NN should be used
    :param task: what should be predicted: actions, value or both (+ logits)
    :param batched: if data is already batched or not
    :param graph: graph for NN input
    :param points: sample oints for NN input
    :param nc: node count of graph
    :return: NN predictions
    """
    if net_type == "dep":
        payload = RequestDep(c_id=consumer_id, t_id=task_id, task=task, graphs=graph, ncs=nc, points_ind=points[0],
                             points_dep=points[1], batch_size=len(graph))
    else:
        payload = RequestInd(c_id=consumer_id, t_id=task_id, task=task, graphs=graph, ncs=nc, points_ind=points[0],
                             batch_size=len(graph))

    itq.put(payload)
    prediction = irq.get()

    if task == "action":
        priors = prediction["prediction"]
        return {"rewards": None, "priors": priors}
    elif task == "value":
        rewards = prediction["prediction"]
        return {"rewards": rewards, "priors": None}
    else:
        rewards = prediction["prediction"]["value"]
        priors = prediction["prediction"]["action"]
        log_priors = prediction["prediction"]["log"]
        return {"rewards": rewards, "priors": priors, "log": log_priors}


def send_heartbeat(queue, stage, sample):
    """
    Sends a heartbeat to the controlling process
    :param queue: queue the message is put into
    :param stage: current stage of MCTS
    :param sample: problem sample that is currently worked on
    :return:
    """
    if queue is not None:
        data = {"time": time.time(), "stage": stage, "sample": sample}
        queue.put(data)


def send_final_payload(queue, payload):
    if queue is not None:
        queue.put(payload)


def create_payload(bmc_iid_ood, hit_count_ind_combined, hit_count_dep_combined, bmm_iid_ood,
                   hit_count_ind_mcts, hit_count_dep_mcts, bmr_iid_ood, hit_count_ind_rollouts,
                   hit_count_dep_rollouts, best_model_combined, best_model_mcts, best_model_rollout,
                   test_rewards_combined, sample_time, data, failed=0):
    payload = {
        "f_score_combined_iid": bmc_iid_ood["iid"]["ind"],
        "g_score_combined_iid": bmc_iid_ood["iid"]["dep"],
        "f_score_combined_ood": bmc_iid_ood["ood"]["ind"],
        "g_score_combined_ood": bmc_iid_ood["ood"]["dep"],
        "f_hit_count_combined": hit_count_ind_combined,
        "g_hit_count_combined": hit_count_dep_combined,
        "f_score_mcts_iid": bmm_iid_ood["iid"]["ind"],
        "g_score_mcts_iid": bmm_iid_ood["iid"]["dep"],
        "f_score_mcts_ood": bmm_iid_ood["ood"]["ind"],
        "g_score_mcts_ood": bmm_iid_ood["ood"]["dep"],
        "f_hit_count_mcts": hit_count_ind_mcts,
        "g_hit_count_mcts": hit_count_dep_mcts,
        "f_score_rollout_iid": bmr_iid_ood["iid"]["ind"],
        "g_score_rollout_iid": bmr_iid_ood["iid"]["dep"],
        "f_score_rollout_ood": bmr_iid_ood["ood"]["ind"],
        "g_score_rollout_ood": bmr_iid_ood["ood"]["dep"],
        "f_hit_count_rollout": hit_count_ind_rollouts,
        "g_hit_count_rollout": hit_count_dep_rollouts,
        "best_model_combined": best_model_combined,
        "best_model_mcts": best_model_mcts,
        "best_model_rollout": best_model_rollout,
        "solutions_combined": test_rewards_combined,
        "index_ind": data[3][0][0].index,
        "index_dep": data[3][0][1].index,
        "support_ind": data[3][0][0].support,
        "support_dep": data[3][0][1].support,
        "failed": failed,
        "time": sample_time
    }

    return payload


def create_failed_payload(data, timeout=750.0):
    ind = dep = {"C": 0.0, "R2": -1}
    iid_ood = {"iid": {"ind": ind, "dep": dep}, "ood": {"ind": ind, "dep": dep}}
    ind_hc = dep_hc = 0.0
    return create_payload(iid_ood, ind_hc, dep_hc, iid_ood, ind_hc, dep_hc, iid_ood, ind_hc, dep_hc, None, None, None, {}, timeout, data, 1)