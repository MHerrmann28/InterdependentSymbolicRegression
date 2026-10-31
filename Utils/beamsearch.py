import numpy as np
import sympy as sp
from copy import deepcopy
import uuid
from Utils.graph import combine_graphs
from Utils.comm import query_nn
import h5py
import pickle


class BeamSearch:
    def __init__(self, beam_size, cfg, rq_idx,
                 mcts_data_ind, mcts_data_dep,
                 train_points_ind, train_points_dep,
                 ind_dep_map, save_to_file=False, load_from_file=False):
        self.beam_size = beam_size
        self.cfg = cfg
        self.rq_idx = rq_idx
        self.mcts_data_ind = mcts_data_ind
        self.mcts_data_dep = mcts_data_dep
        self.train_points_ind = train_points_ind
        self.train_points_dep = train_points_dep
        self.ind_dep_map = ind_dep_map
        self.encounters = {}
        self.encountered_start_configs = {}
        self.save_to_file = save_to_file
        self.load_from_file = load_from_file
        self.file = None

    def set_data(self, train_points_ind, train_points_dep, file_path=None):
        self.train_points_ind = train_points_ind
        self.train_points_dep = train_points_dep
        self.encounters.clear()
        self.encountered_start_configs.clear()

        if self.file is not None:
            self.close_file()

        if file_path is not None:
            self.file = h5py.File(file_path, "a")
            if self.load_from_file:
                if "0" in self.file:
                    blob = self.file["0"][()].tobytes()
                    content = pickle.loads(blob)
                    self.encounters = content

    def close_file(self):
        if self.file:
            if self.save_to_file:
                if "0" in self.file:
                    del self.file["0"]
                blob = pickle.dumps(self.encounters)
                self.file.create_dataset("0", data=np.void(blob))
            self.file.close()

    def search(self, expr_type, next='ind', ind_expr_graph=None, use_virt_node_init=False):
        beam_size = self.beam_size
        worst_score = 1e9
        finished = []
        ind_start_graph = deepcopy(self.mcts_data_ind.graph)
        steps = len(self.mcts_data_ind.graph.nodes)
        use_virt_node = use_virt_node_init

        # setup config per expr_type
        if expr_type == 'ind':
            irq = self.mcts_data_ind.irq
            itq = self.mcts_data_ind.itq
            id2word = self.mcts_data_ind.tree.id2word
            zero_out_idx = 3
            n_act = self.cfg.ind.architecture.out_dim
            max_expr_len = self.cfg.ind.max_expr_len
            max_depth = self.cfg.ind.architecture.graph_transformer.max_depth
        else:
            if next == 'ind':
                if len(ind_start_graph.next_node) > 0:
                    parent_idx = ind_start_graph.next_node[-1]
                    idx = ind_start_graph.add_node_by_parent(parent_idx, "")
                    ind_start_graph.update_node_by_idx(parent_idx, idx, ind_expr_graph.nodes[steps][0],
                                                       ind_start_graph.id2word[ind_expr_graph.nodes[steps][0]])
                    steps += 1

            irq = self.mcts_data_dep.irq
            itq = self.mcts_data_dep.itq
            id2word = self.mcts_data_dep.tree.id2word
            zero_out_idx = 5
            n_act = self.cfg.dep.architecture.out_dim
            max_expr_len = self.cfg.dep.max_expr_len + self.cfg.ind.max_expr_len
            max_depth = self.cfg.dep.architecture.graph_transformer.max_depth

        # initialize beam states
        beam_scores = np.zeros(beam_size, dtype=np.float32)
        beam_scores[1:] = -1e9

        if expr_type == 'ind':
            initial_graph = self.mcts_data_ind.graph
            initial_ncs = len(self.mcts_data_ind.graph.nodes)

            # add starter node on empty graph (only bs no mcts)
            if initial_ncs == 0:
                tmp_graph = deepcopy(self.mcts_data_ind.graph)
                tmp_graph.nodes.append([self.mcts_data_ind.word2id["S"], 0.0, 0.0, 0.0, -1.0])
                initial_build_graph = tmp_graph.build_final_graph()
            else:
                initial_build_graph = self.mcts_data_ind.graph.build_final_graph()

            initial_hash = self.mcts_data_ind.graph.get_prefix_hash()
            start_config_hash = initial_hash

            if start_config_hash in self.encountered_start_configs:
                return self.encountered_start_configs[start_config_hash]
        else:
            initial_graph = self.mcts_data_dep.graph
            initial_build_graph = combine_graphs(ind_start_graph,
                                                 self.mcts_data_dep.graph,
                                                 self.cfg.dep.word2id,
                                                 use_virt_node=use_virt_node_init,
                                                 update_ind_tokens_map=self.ind_dep_map)
            initial_ncs = len(initial_build_graph.x)
            initial_hash = self.mcts_data_dep.graph.get_prefix_hash(ind_start_graph.get_can_enc())

            start_config_hash = self.mcts_data_dep.graph.get_prefix_hash(ind_expr_graph.get_can_enc())
            if start_config_hash in self.encountered_start_configs:
                return self.encountered_start_configs[start_config_hash]

        # one BeamState per beam slot, all starting from the same initial state
        active_beams = [
            BeamState(
                expr=None,
                ncs=initial_ncs,
                c_hash=initial_hash,
                build_graph=initial_build_graph,
                score=beam_scores[i],
                graph=deepcopy(initial_graph)
            )
            for i in range(beam_size)
        ]

        if initial_graph.arity == 0:
            active_beams[0].expr = sp.sympify(active_beams[0].graph.to_sympy_expr(subs={"c": "Coeff"}))

            if expr_type == 'ind':
                active_beams[0].c_hash = active_beams[0].graph.get_prefix_hash()
            else:
                active_beams[0].build_graph = combine_graphs(ind_expr_graph,
                                                             active_beams[0].graph,
                                                             self.cfg.dep.word2id,
                                                             use_virt_node=True,
                                                             update_ind_tokens_map=self.ind_dep_map)
                active_beams[0].c_hash = active_beams[0].graph.get_prefix_hash(
                    ind_encoding=list(np.array(ind_expr_graph.nodes, dtype=int)[:, 0]))
            return [active_beams[0]]

        # main loop
        while active_beams and active_beams[0].ncs < max_expr_len:
            build_graphs = [b.build_graph for b in active_beams]
            ncs = [b.ncs for b in active_beams]
            hashes = [b.c_hash for b in active_beams]
            scores_arr = np.array([b.score for b in active_beams])
            n_active = len(active_beams)

            uncached_idx = [i for i, h in enumerate(hashes) if h not in self.encounters]
            # query NN
            if uncached_idx:
                sub_build_graphs = [build_graphs[i] for i in uncached_idx]
                sub_ncs = [ncs[i] for i in uncached_idx]
                n_sub = len(uncached_idx)
                if expr_type == 'ind':
                    sub_ans = query_nn(self.rq_idx, uuid.uuid4(),
                                   itq, irq,
                                   'ind', 'both', False,
                                   sub_build_graphs,
                                   [self.train_points_ind.unsqueeze(0).repeat(n_sub, 1, 1)],
                                   sub_ncs)
                else:
                    sub_ans = query_nn(self.rq_idx, uuid.uuid4(),
                                   itq, irq,
                                   'dep', 'both', False,
                                   sub_build_graphs,
                                   [self.train_points_ind.unsqueeze(0).repeat(n_sub, 1, 1),
                                    self.train_points_dep.unsqueeze(0).repeat(n_sub, 1, 1)],
                                   sub_ncs)

                log_full = np.empty((n_active, n_act), dtype=sub_ans["log"].dtype)

                for pos, orig_i in enumerate(uncached_idx):
                    log_full[orig_i] = sub_ans["log"][pos]
                    self.encounters[hashes[orig_i]] = sub_ans["log"][pos]
            else:
                log_full = np.empty((n_active, n_act), dtype=np.float32)

            for i, h in enumerate(hashes):
                if h in self.encounters:
                    log_full[i] = self.encounters[h]

            ans = {"log": log_full}

            ans["log"][:, :zero_out_idx] = float("-inf")
            if expr_type == 'dep' and ncs[0] == 1:
                ans["log"][:, 26:35] = float("-inf")

            # score and select top candidates
            priors = ans["log"] + np.broadcast_to(scores_arr[:, None], ans["log"].shape)
            priors = priors.reshape(n_active * n_act)

            actual_k = min(2 * beam_size, priors.size)
            flat_idx = np.argpartition(priors, -actual_k)[-actual_k:]
            flat_idx = flat_idx[np.argsort(priors[flat_idx])[::-1]]
            next_vals, next_acts = priors[flat_idx], flat_idx

            # expand candidates
            next_beams = []

            for n, v in zip(next_acts, next_vals):
                b = n // n_act
                o = n % n_act

                if o >= len(id2word):
                    o = o - len(id2word)
                    if o < zero_out_idx:
                        o += zero_out_idx

                graph = deepcopy(active_beams[b].graph)
                parent_idx = graph.next_node[-1] if graph.next_node else None
                idx = graph.add_node_by_parent(parent_idx, "")
                graph.update_node_by_idx(parent_idx, idx, o, id2word[o])

                # finished tree
                if graph.arity == 0:
                    expr = sp.sympify(graph.to_sympy_expr(subs={"c": "Coeff"}))
                    if expr_type == 'ind':
                        c_hash = graph.get_prefix_hash()
                        build_graph = graph.build_final_graph()
                    else:
                        c_hash = graph.get_prefix_hash(
                            ind_encoding=list(np.array(ind_expr_graph.nodes, dtype=int)[:, 0]))
                        build_graph = combine_graphs(ind_expr_graph,
                                                     graph,
                                                     self.cfg.dep.word2id,
                                                     use_virt_node=True,
                                                     update_ind_tokens_map=self.ind_dep_map)

                    v_ = v / active_beams[b].ncs
                    if len(finished) < beam_size or v_ > worst_score:
                        finished.append(BeamState(expr, active_beams[b].ncs + 1, c_hash, build_graph, v_, graph))
                        if len(finished) > beam_size:
                            sorted_scores = sorted([(s.score, i) for i, s in enumerate(finished)])
                            del finished[sorted_scores[0][1]]
                            worst_score = sorted_scores[1][0]
                        else:
                            worst_score = min(v_, worst_score)
                    continue

                # depth check
                if graph.nodes[idx][2] >= max_depth:
                    continue

                # build next graph
                if expr_type == 'ind':
                    build_graph = graph.build_final_graph()
                    c_hash = graph.get_prefix_hash()
                else:
                    cur_ind_graph = deepcopy(ind_start_graph)
                    if len(cur_ind_graph.next_node) > 0 and cur_ind_graph.next_node[-1] is not None:
                        parent_idx = cur_ind_graph.next_node[-1]
                        idx = cur_ind_graph.add_node_by_parent(parent_idx, "")
                        cur_ind_graph.update_node_by_idx(parent_idx, idx,
                                                         ind_expr_graph.nodes[steps][0],
                                                         ind_start_graph.id2word[ind_expr_graph.nodes[steps][0]])
                        loc_use_virt_node = False
                    else:
                        loc_use_virt_node = True
                    build_graph = combine_graphs(cur_ind_graph, graph,
                                                 self.cfg.dep.word2id,
                                                 use_virt_node=loc_use_virt_node or use_virt_node,
                                                 update_ind_tokens_map=self.ind_dep_map)
                    c_hash = graph.get_prefix_hash(cur_ind_graph.get_can_enc())

                next_beams.append(BeamState(
                    expr=None,
                    ncs=len(build_graph.x),
                    c_hash=c_hash,
                    build_graph=build_graph,
                    score=v,
                    graph=graph
                ))

                if len(next_beams) == beam_size:
                    break

            if expr_type == 'dep':
                if len(ind_start_graph.next_node) > 0 and ind_start_graph.next_node[-1] is not None:
                    parent_idx = ind_start_graph.next_node[-1]
                    idx = ind_start_graph.add_node_by_parent(parent_idx, "")
                    ind_start_graph.update_node_by_idx(parent_idx, idx,
                                                       ind_expr_graph.nodes[steps][0],
                                                       ind_start_graph.id2word[ind_expr_graph.nodes[steps][0]])
                    steps += 1
                else:
                    use_virt_node = True

            # pad if not enough beams
            if len(next_beams) == 0:
                break
            while len(next_beams) < beam_size:
                next_beams.append(deepcopy(next_beams[0]))

            active_beams = next_beams

        self.encountered_start_configs[start_config_hash] = finished

        return finished

    def add_gumbel_noise(self, log_probs, d):
        t = 3 * 0.75**d
        scaled_log_probs = log_probs / t
        u = np.random.uniform(low=1e-20, high=1.0, size=scaled_log_probs.shape)
        gumbel_noise = -np.log(-np.log(u))
        return scaled_log_probs + gumbel_noise

    def add_temp_noise(self, log_probs):
        scaled_log_probs = log_probs / 1.5
        noisy_log_probs = scaled_log_probs + np.random.normal(0, 1.0, size=scaled_log_probs.shape)
        return noisy_log_probs


class BeamState:
    def __init__(self, expr, ncs, c_hash, build_graph, score, graph):
        self.graph = graph
        self.build_graph = build_graph
        self.ncs = ncs
        self.real_ncs = len(graph.nodes)
        self.score = score
        self.c_hash = c_hash
        self.expr = expr
        self.expr_o = None