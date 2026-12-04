import uuid
import numpy as np
import torch as T
import time
import multiprocessing
from Utils.reward import share_shaped_reward
from Utils.graph import combine_graphs
from Utils.comm import query_nn, send_heartbeat, send_final_payload, create_failed_payload, create_payload
from copy import deepcopy
from Utils.mcts import MCTSData, MCTSSelection, MCTSParams
from Utils.beamsearch import BeamSearch
from Utils.cache import FoundExprCache, NNCache
from Utils.eval_model import get_best_model, eval_print_final_solutions
from Utils.expr.exprEvaluator import ExprEvaluator
from Utils.dataLoader import DualDataLoader


"""
Basic Rules for Selection, Expansion and Rollouts:

Left and Right Child with value Coefficient is not allowed
Child of Unary Operator cant be the same unary operator
"""

np.seterr(all='ignore')


class DualMCTSProcess(multiprocessing.Process):
    def __init__(self,
                 cfg,
                 rq_idx=0,
                 global_stop_event=None,
                 name='MCTS',
                 itqi=None,
                 itqd=None,
                 irq=None,
                 result_q=None,
                 heartbeat_q=None):

        """
        :param data: samples of the function
        :param tree: initialized mathtree
        :param simulations: number of simulations
        :param value_embedding_dim: dimension of the tree node embeddings
        :param policy_hidden_dim: hidden dimension of the policy value network
        :param memory_size: maximum number of sampled stored in replaybuffer
        :param memory_batch: batch size of replaybuffer to train network
        :param n_evals: number of simulations per tree
        :param num_candidates: max number of candidate expressions
        :param max_depth: max depth of the tree
        :param n_min: minimum visit count of a node to be fixed
        :param epsilon: minimum variance of the value of a node to be fixed
        :param timeout: maximum time (seconds) an evaluation can take
        :param verbose: show logging
        """
        super().__init__()
        self.cfg = cfg
        self.start_time = time.monotonic()

        self.mcts_data_ind = MCTSData(cfg.ind,
                                      rq_idx,
                                      name,
                                      itqi,
                                      irq)

        self.mcts_data_dep = MCTSData(cfg.dep,
                                      rq_idx,
                                      name,
                                      itqd,
                                      irq,
                                      is_dependent=True)

        self.mode = cfg.mcts.mode

        # Ind-Dep Mapping
        self.ind_dep_map = {cfg.ind.word2id[k]: cfg.dep.word2id[k] for k in cfg.ind.word2id if k in cfg.dep.word2id}
        self.dep_ind_lookup = np.zeros(cfg.dep.architecture.out_dim, dtype=int)
        for a, b in self.ind_dep_map.items():
            self.dep_ind_lookup[a] = b
        self.name = name

        # Simulations & Episodes
        self.ep = 0
        self.simulations_per_node = cfg.mcts.simulations_per_node
        self.episodes = cfg.mcts.episodes
        self.episodes_ps = cfg.mcts.episodes_per_sample

        # Queues
        self.result_q = result_q
        self.rq_idx = rq_idx
        self.heartbeat_q = heartbeat_q

        # Events
        self.global_stop_event = global_stop_event

        # File Caching
        self.file_paths = cfg.file_paths
        if not self.file_paths:
            self.file_paths = ""

        # Termination Conditions
        self.max_time = cfg.termination.max_time
        self.max_total_iterations = cfg.termination.max_total_iterations

        # Early Stopping
        self.early_stopping = cfg.termination.early_stopping
        self.found = None

        # Data
        self.loader = DualDataLoader(self.cfg, self.mode, self.mcts_data_ind.min_points_split, self.mcts_data_dep.min_points_split)
        self.loader.create_data()

        # GNN
        self.batch_size = cfg.mcts.eval_batch

        # Beam Search
        self.beam_size = cfg.mcts.beam_size
        self.beamsearch = BeamSearch(self.beam_size, self.cfg, self.rq_idx, self.mcts_data_ind, self.mcts_data_dep,
                                     None, None, self.ind_dep_map, self.cfg.save_nn_bs_to_file,
                                     self.cfg.load_nn_bs_from_file)

        # Hyperparameters
        self.params = MCTSParams(alpha_I=cfg.mcts.alpha_I,
                                 alpha_D=cfg.mcts.alpha_D,
                                 beta=cfg.mcts.beta,
                                 gamma=cfg.mcts.gamma,
                                 delta_I=cfg.mcts.delta_I,
                                 delta_D=cfg.mcts.delta_D,
                                 epsilonI=cfg.mcts.epsilon_I,
                                 epsilonD=cfg.mcts.epsilon_D)

        # Expr Handling
        self.evaluator = ExprEvaluator(cfg.tol, self.mcts_data_ind.max_expr_len, self.mcts_data_dep.max_expr_len, self.params.gamma,
                                       self.cfg.save_c_evaluations_to_file, self.cfg.load_c_evaluations_from_file)

        # Cache
        self.found_expr_mcts = FoundExprCache()
        self.found_expr_rollout = FoundExprCache()
        self.prediction_memory = NNCache(self.cfg.save_nn_mcts_to_file, self.cfg.load_nn_mcts_from_file)
        self.temporal_interdep_priors = {}

    def run(self):
        """
        Run/main method for MCTS thread
        :return:
        """
        T.set_float32_matmul_precision('high')
        print(f"{self.name}: Current process PID: {multiprocessing.current_process().pid}")

        self.loader.init_data_iter()
        # Prepare Graphs
        self.mcts_data_ind.init_graphs()
        self.mcts_data_dep.init_graphs()

        import warnings
        import numpy as np

        warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)

        if self.mode == 'train':
            self.main_loop()
        elif self.mode == 'eval':
            self.main_loop()
        elif self.mode == 'test':
            self.main_loop()
        else:
            return

    def _prepare_data(self, d_ind=None, d_dep=None):
        self.evaluator.eval_cache.open_file()
        self.prediction_memory.open_file()
        if self.loader.load_data:
            data = self.loader.prepare_data()
        else:
            data = self.loader.prepare_fit_data(d_ind, d_dep)
        self.train_points_ind = data["ind"]["train"]
        self.train_points_dep = data["dep"]["train"]
        self.eval_points_ind = data["ind"]["eval"]
        self.eval_points_dep = data["dep"]["eval"]
        self.beamsearch.set_data(self.train_points_ind, self.train_points_dep)
        self.evaluator.update_data(self.train_points_ind, self.eval_points_ind, self.train_points_dep,
                                   self.eval_points_dep)

    def fit(self, d_ind, d_dep):
        self.mcts_data_ind.init_graphs()
        self.mcts_data_dep.init_graphs()

        import warnings
        import numpy as np

        warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)

        self.loader.load_data = False
        self.mcts_data_ind.tree.reset_all_encodings(True)
        self.mcts_data_dep.tree.reset_all_encodings(True)
        return self.episode_loop(0, d_ind, d_dep)

    def main_loop(self):
        """
        MCTS Simulation loop for training
        :return:
        """
        self.mcts_data_ind.tree.reset_all_encodings(True)
        self.mcts_data_dep.tree.reset_all_encodings(True)

        for ep in range(self.episodes):
            try:
                self.episode_loop(ep)
            except Exception:
                print("Failed Expression")
                send_final_payload(self.result_q, create_failed_payload(self.loader.data, 750.0))
        send_heartbeat(self.heartbeat_q, "done", self.ep)
        time.sleep(10.0)

    def check_terminate_condition(self, start_time, ep_sims, curr_root_ind, curr_root_dep):
        if self.found is not None:
            return 1

        if time.time() - start_time > self.max_time:
            return 2

        if ep_sims >= self.max_total_iterations:
            return 2

        if curr_root_ind is None and curr_root_dep is None:
            return 3
        return 0

    def episode_loop(self, ep, d_ind=None, d_dep=None):
        print(f"Starting next training episode: {ep}, {self.name}")
        self.ep = ep
        # Reset mcts for next episode
        self.reset()
        # Load data of episode
        self._prepare_data(d_ind, d_dep)
        # Timer
        start_train_sample_time = time.time()
        self.start_time = time.monotonic()

        send_heartbeat(self.heartbeat_q, "greedy", ep)
        episode_simulations = 0
        for tep in range(self.episodes_ps):
            if self.global_stop_event is not None and self.global_stop_event.is_set():
                return

            timeout_reached = False
            root_is_none = False
            # full reset tree and graph
            self.episode_reset()
            # set new root state
            root_node_count_ind = 0
            root_node_count_dep = 0
            current_root_ind = self.mcts_data_ind.tree.root
            current_root_dep = self.mcts_data_dep.tree.root
            current_root_expansion = 'ind'

            while self.mcts_data_ind.tree.root_arity != 0 or self.mcts_data_dep.tree.root_arity != 0:
                terminate_signal = self.check_terminate_condition(start_train_sample_time,
                                                                  episode_simulations,
                                                                  current_root_ind,
                                                                  current_root_dep)

                if terminate_signal != 0:
                    if terminate_signal == 2:
                        timeout_reached = True
                    elif terminate_signal == 3:
                        root_is_none = True
                    break

                simulations = self.simulations_per_node
                episode_simulations += simulations

                for sim in range(simulations):
                    self.preprocess_next_iteration()
                    send_heartbeat(self.heartbeat_q, "selection", ep)

                    # Select node to expand
                    node, node_counter_ind, node_counter_dep, _curr_expr, use_virt_node = self._selection()

                    # If there are unvisited operators => expand
                    if _curr_expr == 'ind':
                        next = 'ind'
                    else:
                        next = 'dep'

                    if node is not None and np.sum(node.mcts_stats.get_untried_ops(node.cur_state_id)) != 0:
                        node, node_counter_ind, node_counter_dep, next = self._expand(node,
                                                                                      node_counter_ind,
                                                                                      node_counter_dep,
                                                                                      _curr_expr,
                                                                                      use_virt_node)

                    send_heartbeat(self.heartbeat_q, "evalrollout", ep)
                    self._eval_or_rollout_tree(use_virt_node, next)

                    if terminate_signal != 0 and terminate_signal != 3:
                        if terminate_signal == 2:
                            timeout_reached = True
                        break

                # Set new root state
                current_root_ind, current_root_dep, root_node_count_ind, root_node_count_dep = self._update_curr_root(current_root_expansion,
                                                                                                                      current_root_ind,
                                                                                                                      current_root_dep,
                                                                                                                      root_node_count_ind,
                                                                                                                      root_node_count_dep,
                                                                                                                      tep)
                # full reset graph and tree
                self.simulation_reset()

                if current_root_expansion == 'ind' and self.mcts_data_dep.tree.root_arity != 0:
                    current_root_expansion = 'dep'
                elif current_root_expansion == 'dep' and self.mcts_data_ind.tree.root_arity != 0:
                    current_root_expansion = 'ind'

            if not timeout_reached:
                if (self.early_stopping and self.found is not None) or not root_is_none:
                    if self.early_stopping and self.found is not None:
                        final_ind = self.found[0]
                        final_dep = self.found[1]
                        graph = self.found[2]
                    else:
                        # Calculate stats of final mcts root tree
                        final_ind = self._evaluate_root_expr(self.mcts_data_ind.tree)
                        final_dep = self._evaluate_root_expr(self.mcts_data_dep.tree, final_ind)
                        graph = combine_graphs(self.mcts_data_ind.root_graph, self.mcts_data_dep.root_graph,
                                               self.cfg.dep.word2id, use_virt_node=True,
                                               update_ind_tokens_map=self.ind_dep_map)

                    # Update best found expressions
                    self.found_expr_mcts.set(final_ind, final_dep, graph)

            # Reset graph
            self.mcts_data_ind.root_graph.reset_graph()
            self.mcts_data_dep.root_graph.reset_graph()

        end_train_sample_time = time.time()

        test_rewards_mcts, hit_count_ind_mcts, hit_count_dep_mcts = self.evaluator.calc_test_values(self.found_expr_mcts)
        test_rewards_rollouts, hit_count_ind_rollouts, hit_count_dep_rollouts = self.evaluator.calc_test_values(
            self.found_expr_rollout)

        print(f'Training for sample: {ep} ended, with {episode_simulations} simulations. Worker: {self.name}\n')

        test_rewards_combined = {**test_rewards_mcts, **test_rewards_rollouts}
        hit_count_ind_combined = hit_count_ind_mcts + hit_count_ind_rollouts
        hit_count_dep_combined = hit_count_dep_mcts + hit_count_dep_rollouts

        test_rewards_combined, best_model_combined = get_best_model(test_rewards_combined)
        test_rewards_mcts, best_model_mcts = get_best_model(test_rewards_mcts)
        test_rewards_rollouts, best_model_rollout = get_best_model(test_rewards_rollouts)

        bmc_iid_ood, bmm_iid_ood, bmr_iid_ood = eval_print_final_solutions(self.cfg, self.loader.data, self.mode,
                                                                           best_model_combined,
                                                                           best_model_mcts,
                                                                           best_model_rollout)

        print(f'Total time: {end_train_sample_time - start_train_sample_time}, Worker: {self.name}')

        self.reset()
        self.beamsearch.close_file()

        if self.mode == "eval" or self.mode == "test":
            send_final_payload(self.result_q, create_payload(bmc_iid_ood,
                                                             hit_count_ind_combined,
                                                             hit_count_dep_combined,
                                                             bmm_iid_ood,
                                                             hit_count_ind_mcts,
                                                             hit_count_dep_mcts,
                                                             bmr_iid_ood,
                                                             hit_count_ind_rollouts,
                                                             hit_count_dep_rollouts,
                                                             best_model_combined,
                                                             best_model_mcts,
                                                             best_model_rollout,
                                                             test_rewards_combined,
                                                             end_train_sample_time - start_train_sample_time,
                                                             self.loader.data))

        return best_model_combined, best_model_mcts, best_model_rollout

    def _update_curr_root(self, curr_root_expansion, curr_root_ind, curr_root_dep, rnc_ind, rnc_dep, tep):
        if curr_root_expansion == 'ind':
            old_root_ind = curr_root_ind
            curr_root_ind = self.mcts_data_ind.tree.set_new_root(curr_root_ind,
                                                                 self.mcts_data_ind.cfg.max_expr_len,
                                                                 self.mode,
                                                                 tep)

            self.mcts_data_dep.tree.update_fixed_enc(self.mcts_data_ind.tree.cur_fixed_pre_enc)

            # update replay mem
            self.mcts_data_ind.root_graph.add_node(old_root_ind)
            rnc_ind += 1
            # update root graph
            self.mcts_data_ind.root_graph.update_node(old_root_ind)
        else:
            old_root_dep = curr_root_dep
            curr_root_dep = self.mcts_data_dep.tree.set_new_root(
                curr_root_dep,
                self.mcts_data_dep.cfg.max_expr_len,
                self.mode, tep,
                ind_encoding=self.mcts_data_ind.tree.cur_fixed_pre_enc)

            # update replay mem
            self.mcts_data_dep.root_graph.add_node(old_root_dep)
            rnc_dep += 1
            # update root graph
            self.mcts_data_dep.root_graph.update_node(old_root_dep)
        return curr_root_ind, curr_root_dep, rnc_ind, rnc_dep

    def preprocess_next_iteration(self):
        """
        Preprocessing for next simulation iteration
        :return:
        """
        # Reset State
        self.mcts_data_ind.preprocess_next_iteration()
        self.mcts_data_dep.preprocess_next_iteration()

    def reset(self):
        """
        Reset of buffers and members for next training sample
        :return:
        """
        self.mcts_data_ind.reset()
        self.mcts_data_dep.reset()
        self.mcts_data_ind.graph.reset_graph()
        self.found_expr_mcts.clear()
        self.found_expr_rollout.clear()
        self.prediction_memory.reset()
        self.evaluator.eval_cache.clear()
        self.temporal_interdep_priors.clear()

    def simulation_reset(self):
        """
        Reset of buffers and members for next simulation
        :return:
        """
        self.mcts_data_ind.simulation_reset()
        self.mcts_data_dep.simulation_reset()

    def episode_reset(self):
        """
        Reset of buffers and members for next episode
        :return:
        """
        self.mcts_data_ind.episode_reset()
        self.mcts_data_dep.episode_reset()
        self.found = None

    def _selection(self):
        """
        Selection step of MCTS
        :return:
        """
        node_counter_ind = 0
        node_counter_dep = 0
        stack_ind = [self.mcts_data_ind.tree.root]
        stack_dep = [self.mcts_data_dep.tree.root]

        curr_selection = MCTSSelection(curr_expr='ind',
                                       stack=stack_ind,
                                       tree=self.mcts_data_ind.tree,
                                       out_dim=self.cfg.ind.architecture.out_dim,
                                       max_expr_len=self.mcts_data_ind.max_expr_len,
                                       max_depth=self.mcts_data_ind.max_depth)

        use_virt_node = False
        use_virt_node_cond = -1

        while curr_selection.stack:
            current_node = curr_selection.stack.pop()

            if current_node.fixed_value:
                value = current_node.fixed_value
                if curr_selection.curr_expr == 'ind':
                    ind_encoding = None
                else:
                    ind_encoding = self.mcts_data_ind.tree.cur_canonical_enc

                curr_selection.tree.set_node_operator(current_node, value, ind_encoding)

                if curr_selection.curr_expr == 'ind':
                    self.mcts_data_ind.graph.add_node(current_node)
                    self.mcts_data_ind.graph.update_node(current_node)
                    self.mcts_data_dep.tree.update_can_enc(self.mcts_data_ind.tree.cur_canonical_enc)
                    node_counter_ind += 1
                else:
                    self.mcts_data_dep.graph.add_node(current_node)
                    self.mcts_data_dep.graph.update_node(current_node)
                    node_counter_dep += 1

            elif not current_node.is_set:
                if curr_selection.curr_expr == 'ind':
                    node_counter = node_counter_ind
                    graph = self.mcts_data_ind.graph
                    uct_expl = self.mcts_data_ind.uct_expl
                else:
                    node_counter = node_counter_dep
                    graph = self.mcts_data_dep.graph
                    uct_expl = self.mcts_data_dep.uct_expl
                    curr_selection.tree.update_can_enc(self.mcts_data_ind.tree.cur_canonical_enc)

                state_id, exists = current_node.get_state_id(curr_selection.tree.cur_canonical_hash)
                current_node.cur_state_id = state_id

                if not exists:
                    remaining_nodes = curr_selection.max_expr_len - node_counter
                    current_node.create_new_state(curr_selection.max_depth,
                                                  curr_selection.tree.arity,
                                                  remaining_nodes,
                                                  state_id,
                                                  pad=curr_selection.out_dim - len(curr_selection.tree.word2id))
                    graph.add_node(current_node)
                    return current_node, node_counter_ind, node_counter_dep, curr_selection.curr_expr, use_virt_node

                if np.sum(current_node.mcts_stats.get_untried_ops(state_id)) != 0:
                    graph.add_node(current_node)
                    return current_node, node_counter_ind, node_counter_dep, curr_selection.curr_expr, use_virt_node

                if curr_selection.curr_expr == 'ind':
                    if self.params.beta != 1.0 and type(current_node.interdep_priors[state_id].get(self.mcts_data_dep.tree.cur_canonical_hash, -1)) is int:
                        self._expand_interdep(current_node, node_counter_ind, node_counter_dep, state_id, use_virt_node)

                    op = current_node.get_uct_op(state_id, beta=self.params.beta, c_puct=uct_expl,
                                                 delta=self.params.delta_I, interdep_hash=self.mcts_data_dep.tree.cur_canonical_hash)
                    ind_encoding = None
                else:
                    op = current_node.get_uct_op(state_id, beta=self.params.beta, c_puct=uct_expl,
                                                 delta=self.params.delta_D)
                    ind_encoding = self.mcts_data_ind.tree.cur_canonical_enc

                curr_selection.tree.set_node_operator(current_node, op, ind_encoding)

                graph.add_node(current_node)
                graph.update_node(current_node)
                if curr_selection.curr_expr == 'ind':
                    node_counter_ind += 1
                    self.mcts_data_dep.tree.update_can_enc(self.mcts_data_ind.tree.cur_canonical_enc)
                else:
                    node_counter_dep += 1

            curr_selection.tree.add_missing_nodes(current_node, curr_selection.stack)
            swapped_select = self._swap_selection_expr(curr_selection.curr_expr, stack_ind, stack_dep)
            if swapped_select is not None:
                curr_selection = swapped_select

            if self.mcts_data_ind.tree.arity == 0 or self.mcts_data_dep.tree.arity == 0:
                if use_virt_node_cond == -1:
                    use_virt_node_cond = 0
                else:
                    use_virt_node = True

        return None, node_counter_ind, node_counter_dep, curr_selection.curr_expr, use_virt_node

    def _swap_selection_expr(self, _current_expr, stack_ind, stack_dep):
        if _current_expr == 'ind' and self.mcts_data_dep.tree.arity != 0:
            return MCTSSelection(
                curr_expr="dep",
                stack=stack_dep,
                tree=self.mcts_data_dep.tree,
                out_dim=self.cfg.dep.architecture.out_dim,
                max_expr_len=self.mcts_data_dep.max_expr_len,
                max_depth=self.mcts_data_dep.max_depth,
            )
        elif _current_expr == 'dep' and self.mcts_data_ind.tree.arity != 0:
            return MCTSSelection(
                curr_expr="ind",
                stack=stack_ind,
                tree=self.mcts_data_ind.tree,
                out_dim=self.cfg.ind.architecture.out_dim,
                max_expr_len=self.mcts_data_ind.max_expr_len,
                max_depth=self.mcts_data_ind.max_depth,
            )
        return None

    def _expand_interdep(self, node, node_count_ind, node_count_dep, state_id, use_virt_node):
        # Check if already cached
        state_id_inter, priors_interdep, result_inter, exists = self.prediction_memory.get_expand_from_hash(
            self.mcts_data_dep.tree.cur_canonical_hash)
        if not exists:
            # Check if already retrieved from nn / in temporal cache
            priors_interdep = self.temporal_interdep_priors.pop(self.mcts_data_dep.tree.cur_canonical_hash, None)

            if priors_interdep is None:
                graph = combine_graphs(self.mcts_data_ind.graph, self.mcts_data_dep.graph, self.cfg.dep.word2id,
                                       use_virt_node=use_virt_node,
                                       update_ind_tokens_map=self.ind_dep_map)
                add_nc = int(use_virt_node)

                points = [self.train_points_ind.unsqueeze(0), self.train_points_dep.unsqueeze(0)]

                ans = query_nn(self.rq_idx, uuid.uuid4(), self.mcts_data_dep.itq, self.mcts_data_dep.irq, 'dep',
                               'both', False, [graph], points, [node_count_ind + node_count_dep + add_nc])

                priors_interdep = ans["priors"][0][self.dep_ind_lookup]

            else:
                priors_interdep = priors_interdep[self.dep_ind_lookup]

        node.interdep_priors[state_id] = {}
        node.interdep_priors[state_id][self.mcts_data_dep.tree.cur_canonical_hash] = priors_interdep
        self.prediction_memory.set_expand_from_hash(self.mcts_data_dep.tree.cur_canonical_hash, priors_interdep)

    def _expand(self, node, node_count_ind, node_count_dep, current_expr, use_virt_node):
        avail_ops = node.mcts_stats.get_available_ops(node.cur_state_id)

        if current_expr == 'ind':
            tree = self.mcts_data_ind.tree
        else:
            tree = self.mcts_data_dep.tree

        state_id, priors, result, exists = self.prediction_memory.get_expand_from_hash(tree.cur_canonical_hash)
        if not exists:
            graphs = []
            ncs = []
            hashes = []
            graphs_dep = []
            ncs_dep = []
            hashes_dep = []
            node_idx = node.graph_idx
            parent_idx = None if node.parent is None else node.parent.graph_idx
            if current_expr == 'ind':
                add_nc = int(use_virt_node)
                graph = deepcopy(self.mcts_data_ind.graph)

                # Add all possible futures for reward estimations
                for i in range(len(avail_ops)):
                    if avail_ops[i] != 0:
                        op = node.id2word[i]
                        graph.update_node_by_idx(parent_idx, node_idx, i, op)
                        graphs.append(graph.build_final_graph())
                        ncs.append(node_count_ind + 1)
                        hashes.append(graph.get_prefix_hash())

                        graphs_dep.append(combine_graphs(graph, self.mcts_data_dep.graph, self.cfg.dep.word2id,
                                                     use_virt_node=use_virt_node,
                                                     update_ind_tokens_map=self.ind_dep_map))
                        ncs_dep.append(node_count_ind + node_count_dep + add_nc + 1)
                        hashes_dep.append(self.mcts_data_dep.graph.get_prefix_hash(ind_encoding=graph.get_can_enc()))

                graphs.append(self.mcts_data_ind.graph.build_final_graph())
                ncs.append(node_count_ind)

                # Get dep nn guidance if enabled
                if self.params.beta != 1.0 and current_expr == 'ind':
                    state_id_inter, priors_interdep, result_inter, exists = self.prediction_memory.get_expand_from_hash(
                        self.mcts_data_dep.tree.cur_canonical_hash)
                    if not exists:
                        graphs_dep.append(combine_graphs(self.mcts_data_ind.graph, self.mcts_data_dep.graph, self.cfg.dep.word2id,
                                               use_virt_node=use_virt_node,
                                               update_ind_tokens_map=self.ind_dep_map))
                        ncs_dep.append(node_count_ind + node_count_dep + add_nc)

                consumer_id = self.rq_idx
                task_id = uuid.uuid4()

                points = [self.train_points_ind.unsqueeze(0).repeat(len(ncs_dep), 1, 1),
                          self.train_points_dep.unsqueeze(0).repeat(len(ncs_dep), 1, 1)]
                ans_dep = query_nn(consumer_id, task_id, self.mcts_data_dep.itq, self.mcts_data_dep.irq, 'dep',
                               'both', False, graphs_dep, points, ncs_dep)

                rewards_dep = ans_dep["rewards"]

                for i, h in enumerate(hashes_dep):
                    s, r, e = self.prediction_memory.get_inference_from_hash(h)
                    self.prediction_memory.set_inference_from_hash(h, float(rewards_dep[i]))

                # Cache dep nn guidance if enabled
                if self.params.beta != 1.0 and current_expr == 'ind':
                    priors_interdep = ans_dep["priors"][-1][self.dep_ind_lookup]

                    node.interdep_priors[node.cur_state_id] = {}
                    node.interdep_priors[node.cur_state_id][self.mcts_data_dep.tree.cur_canonical_hash] = priors_interdep
                    self.prediction_memory.set_expand_from_hash(self.mcts_data_dep.tree.cur_canonical_hash, priors_interdep)

                ans = query_nn(consumer_id, task_id, self.mcts_data_ind.itq, self.mcts_data_ind.irq, 'ind',
                               'both', False, graphs,
                               [self.train_points_ind.unsqueeze(0).repeat(len(ncs), 1, 1)], ncs)

                priors = ans["priors"][-1]
                rewards = ans["rewards"]

                for i, h in enumerate(hashes):
                    s, r, e = self.prediction_memory.get_inference_from_hash(h)
                    self.prediction_memory.set_inference_from_hash(h, float(rewards[i]))
            else:
                add_nc = int(use_virt_node)
                graph = deepcopy(self.mcts_data_dep.graph)
                for i in range(len(avail_ops)):
                    if avail_ops[i] != 0:
                        op = node.id2word[i]
                        graph.update_node_by_idx(parent_idx, node_idx, i, op)
                        graphs.append(combine_graphs(self.mcts_data_ind.graph, graph, self.cfg.dep.word2id, use_virt_node=use_virt_node,
                                       update_ind_tokens_map=self.ind_dep_map))
                        ncs.append(node_count_ind + node_count_dep + add_nc + 1)
                        hashes.append(graph.get_prefix_hash(ind_encoding=self.mcts_data_ind.tree.cur_canonical_enc))

                combined_graph = combine_graphs(self.mcts_data_ind.graph, self.mcts_data_dep.graph, self.cfg.dep.word2id, use_virt_node=use_virt_node,
                                       update_ind_tokens_map=self.ind_dep_map)
                graphs.append(combined_graph)
                ncs.append(node_count_ind + node_count_dep + add_nc)

                consumer_id = self.rq_idx
                task_id = uuid.uuid4()
                points = [self.train_points_ind.unsqueeze(0).repeat(len(ncs), 1, 1),
                          self.train_points_dep.unsqueeze(0).repeat(len(ncs), 1, 1)]
                ans = query_nn(consumer_id, task_id, self.mcts_data_dep.itq, self.mcts_data_dep.irq, 'dep',
                               'both', False, graphs, points, ncs)

                priors = ans["priors"][-1]
                rewards = ans["rewards"]

                for i, h in enumerate(hashes):
                    s, r, e = self.prediction_memory.get_inference_from_hash(h)
                    self.prediction_memory.set_inference_from_hash(h, float(rewards[i]))
                    self.temporal_interdep_priors[h] = ans["priors"][i]

        self.prediction_memory.set_expand_from_hash(tree.cur_canonical_hash, priors)

        # prune low probability expansion nodes
        if current_expr == 'ind':
            action_mask = (priors > self.params.epsilonI).astype(np.int32)
            action_mask[:3] = 0
        else:
            action_mask = (priors > self.params.epsilonD).astype(np.int32)
            action_mask[:5] = 0

        # Set new available ops mask and handle exception cases
        new_avail_ops = avail_ops * action_mask
        if np.sum(new_avail_ops) == 0:
            if np.sum(action_mask) != 0:
                new_avail_ops = action_mask
                node.mcts_stats.set_untried_ops(node.cur_state_id, action_mask)
                node.mcts_stats.set_blocked_ops(node.cur_state_id, None, action_mask)
            elif np.sum(avail_ops) != 0:
                new_avail_ops = avail_ops
                node.mcts_stats.set_untried_ops(node.cur_state_id, avail_ops)
                node.mcts_stats.set_blocked_ops(node.cur_state_id, None, avail_ops)
            else:
                new_avail_ops[node.word2id["c"]] = 1
                node.mcts_stats.set_untried_ops(node.cur_state_id, 1, node.word2id["c"])
                node.mcts_stats.set_blocked_ops(node.cur_state_id, node.word2id["c"], action_mask)

        node.mcts_stats.set_avail_ops(node.cur_state_id, new_avail_ops)

        if self.params.beta != 1.0 and current_expr == 'ind':
            self._expand_interdep(node, node_count_ind, node_count_dep, node.cur_state_id, use_virt_node)

        untried_ops = node.mcts_stats.get_untried_ops(node.cur_state_id) * avail_ops * \
                                                          node.mcts_stats.get_blocked_ops(node.cur_state_id)
        node.mcts_stats.set_untried_ops(node.cur_state_id, untried_ops)
        priors *= avail_ops
        priors /= np.sum(priors)

        if not node.is_expanded[node.cur_state_id]:
            node.mcts_stats.set_policy(node.cur_state_id, priors)

        priors = node.mcts_stats.get_policy(node.cur_state_id)
        priors *= untried_ops
        priors /= np.sum(priors)

        operation_idx = np.argmax(priors)

        if current_expr == 'ind':
            ind_encoding = None
        else:
            ind_encoding = self.mcts_data_ind.tree.cur_canonical_enc

        tree.set_node_operator(node, node.id2word[operation_idx], ind_encoding)

        node.is_expanded[node.cur_state_id] = True
        node.mcts_stats.set_untried_ops(node.cur_state_id, 0, operation_idx)

        # Swap next node / tree for rollout and update tree and graph
        if current_expr == 'ind':
            self.mcts_data_dep.tree.update_can_enc(tree.cur_canonical_enc)
            self.mcts_data_ind.graph.update_node(node)
            node_count_ind += 1
            if self.mcts_data_dep.graph.arity != 0:
                next = 'dep'
            else:
                next = 'ind'
        else:
            self.mcts_data_dep.graph.update_node(node)
            node_count_dep += 1
            if self.mcts_data_ind.graph.arity != 0:
                next = 'ind'
            else:
                next = 'dep'

        return node, node_count_ind, node_count_dep, next

    def _eval_or_rollout_tree(self, use_virt_node, next):
        if self.mcts_data_ind.tree.arity == 0 and self.mcts_data_dep.tree.arity == 0:
            # real evaluate both
            ind = self._eval_or_cache_expr('ind')
            dep = self._eval_or_cache_expr('dep', ind)

            if ind.train.reward_c != 0.0 and dep.train.reward_c != 0.0:
                self.evaluator.calc_test_values_per_sample(ind)
                self.evaluator.calc_test_values_per_sample(dep, ind)
                combined_graph = combine_graphs(self.mcts_data_ind.graph,
                                                self.mcts_data_dep.graph,
                                                self.cfg.dep.word2id,
                                                use_virt_node=True,
                                                update_ind_tokens_map=self.ind_dep_map)
                if self.early_stopping:
                    if ind.train.is_close_95 == 1 and dep.train.is_close_95 == 1:
                        self.found = (ind, dep, combined_graph)
                self.found_expr_mcts.set(ind, dep, combined_graph)

            reward_ind = ind.train.reward_c
            reward_dep = dep.train.reward_c

            # Calculate joint and shaped rewards
            reward_ind, reward_dep = share_shaped_reward(reward_ind,
                                                         reward_dep,
                                                         alpha_1=self.params.alpha_I,
                                                         alpha_2=self.params.alpha_D,
                                                         gamma=self.params.gamma)

            # Backprop shaped reward
            self._backprop(self.mcts_data_ind.tree.root, reward_ind)
            self._backprop(self.mcts_data_dep.tree.root, reward_dep)

        elif self.mcts_data_ind.tree.arity == 0 and self.mcts_data_dep.tree.arity != 0:
            # real evaluation of ind and estimated evaluation of dep
            ind = self._eval_or_cache_expr('ind')
            reward_ind = ind.train.reward_c
            old_arity_dep = self.mcts_data_dep.tree.arity
            self._rollout('dep', next, use_virt_node, reward_ind)
            self.mcts_data_dep.tree.arity = old_arity_dep
        elif self.mcts_data_ind.tree.arity != 0 and self.mcts_data_dep.tree.arity == 0:
            # estimated eval of ind BUT PROBLEM => Cant real eval dep => estimate dep?
            old_arity_ind = self.mcts_data_ind.tree.arity
            old_arity_dep = self.mcts_data_dep.tree.arity
            self._rollout('both', next, use_virt_node)
            self.mcts_data_ind.tree.arity = old_arity_ind
            self.mcts_data_dep.tree.arity = old_arity_dep
        else:
            #estimated evaluation of both
            old_arity_ind = self.mcts_data_ind.tree.arity
            old_arity_dep = self.mcts_data_dep.tree.arity
            self._rollout('both', next, use_virt_node)
            self.mcts_data_ind.tree.arity = old_arity_ind
            self.mcts_data_dep.tree.arity = old_arity_dep

    def _eval_or_cache_expr(self, expr_type, ind_expr=None):
        if expr_type == 'ind':
            expr = self.mcts_data_ind.tree.to_sympy_expr(subs={"c": "Coeff"})
            hash = self.mcts_data_ind.tree.cur_canonical_hash
            n_c = self.mcts_data_ind.tree.set_nodes
            ind_expr_str = None
        else:
            expr = self.mcts_data_dep.tree.to_sympy_expr(subs={"c": "Coeff"})
            hash = self.mcts_data_dep.tree.cur_canonical_hash
            n_c = self.mcts_data_dep.tree.set_nodes
            ind_expr_str = ind_expr.expr

        cached, res = self.evaluator.eval_cache.get(hash, expr, ind_expr_str)
        if cached:
            return res
        else:
            expr_str = str(expr)
            res = self.evaluator.evaluate_expr(expr_str, n_c, hash, ind_expr)

            return res

    def _rollout(self, expr, next, use_virt_node, r_i=None):
        reward_ind = 0.0
        reward_dep = 0.0

        if expr == 'both' or expr == 'ind':
            state_id_ind, result_ind, exists_ind = self.prediction_memory.get_inference_from_hash(
                self.mcts_data_ind.tree.cur_canonical_hash)

            if exists_ind and result_ind is not None:
                reward_ind = result_ind
            else:
                ans = query_nn(self.rq_idx, uuid.uuid4(), self.mcts_data_ind.itq, self.mcts_data_ind.irq, 'ind', 'both',
                               False, [self.mcts_data_ind.graph.build_final_graph()], [self.train_points_ind.unsqueeze(0)],
                               [len(self.mcts_data_ind.graph.nodes)])

                reward_ind = ans["rewards"][0][0]

            self.prediction_memory.set_inference_from_hash(self.mcts_data_ind.tree.cur_canonical_hash, reward_ind)

        if expr == 'both' or expr == 'dep':
            state_id_dep, result_dep, exists_dep = self.prediction_memory.get_inference_from_hash(
                self.mcts_data_dep.tree.cur_canonical_hash)

            if exists_dep and result_dep is not None:
                reward_dep = result_dep
            else:
                graph = combine_graphs(self.mcts_data_ind.graph, self.mcts_data_dep.graph, self.cfg.dep.word2id,
                                       use_virt_node=use_virt_node,
                                       update_ind_tokens_map=self.ind_dep_map)

                ans = query_nn(self.rq_idx, uuid.uuid4(),
                               self.mcts_data_dep.itq, self.mcts_data_dep.irq,
                               'dep', 'both', False,
                               [graph],
                               [self.train_points_ind.unsqueeze(0),
                                self.train_points_dep.unsqueeze(0)],
                               [len(graph.x)])

                reward_dep = ans["rewards"][0][0]

            self.prediction_memory.set_inference_from_hash(self.mcts_data_dep.tree.cur_canonical_hash, reward_dep)

        if r_i is not None:
            reward_ind = r_i

        if self.beam_size > 0:
            results_ind = []
            results_dep = []

            beam_expr_ind = self.beamsearch.search('ind')
            for s in beam_expr_ind:
                self._eval_or_cache_ind_rollout(s)

            beam_expr_ind.sort(key=lambda s: s.expr_o.train.metrics.mse)

            if self.mcts_data_dep.tree.arity == 0:
                bound = self.beam_size
            else:
                #bound = self.beam_size // 2 if len(beam_expr_ind) > 1 else 1
                bound = 1

            for si in beam_expr_ind[:bound]:
                beam_expr_dep = self.beamsearch.search('dep', next, si.graph, use_virt_node)
                for sa in beam_expr_dep:
                    self._eval_or_cache_dep_rollout(sa, si)

                    self._process_rollout_pair(si, sa, results_ind, results_dep)

            reward_ind, reward_dep = share_shaped_reward(reward_ind, reward_dep, alpha_1=self.params.alpha_I,
                                                         alpha_2=self.params.alpha_D, gamma=self.params.gamma)

            results_ind.append(reward_ind)
            results_dep.append(reward_dep)
            if len(results_ind) != 0:
                self._backprop(self.mcts_data_ind.tree.root, results_ind)
                self._backprop(self.mcts_data_dep.tree.root, results_dep)
        else:
            reward_ind, reward_dep = share_shaped_reward(reward_ind, reward_dep, alpha_1=self.params.alpha_I,
                                                         alpha_2=self.params.alpha_D, gamma=self.params.gamma)

            self._backprop(self.mcts_data_ind.tree.root, reward_ind)
            self._backprop(self.mcts_data_dep.tree.root, reward_dep)

    def _eval_or_cache_ind_rollout(self, s):
        expr_str_ind = str(s.expr)
        cached, res_ind = self.evaluator.eval_cache.get(s.c_hash, s.expr)
        if not cached:
            s.expr_o = self.evaluator.evaluate_expr(expr_str_ind, s.ncs, s.c_hash)
        else:
            s.expr_o = res_ind

    def _eval_or_cache_dep_rollout(self, sa, si):
        expr_str_dep = str(sa.expr)
        cached, res_dep = self.evaluator.eval_cache.get(sa.c_hash, sa.expr, si.expr)

        if not cached:
            sa.expr_o = self.evaluator.evaluate_expr(expr_str_dep, sa.real_ncs, sa.c_hash, si.expr_o)
        else:
            sa.expr_o = res_dep

    def _process_rollout_pair(self, si, sa, results_ind, results_dep):
        if si.expr_o.train.reward_c != 0.0 and sa.expr_o.train.reward_c != 0.0:
            self.evaluator.calc_test_values_per_sample(si.expr_o)
            self.evaluator.calc_test_values_per_sample(sa.expr_o, si.expr_o)
            #
            if self.early_stopping:
                if si.expr_o.test.is_close_95 == 1 and sa.expr_o.test.is_close_95 == 1:
                    self.found = (si.expr_o, sa.expr_o, sa.build_graph)
            self.found_expr_rollout.set(si.expr_o, sa.expr_o, sa.build_graph)

        result_ind, result_dep = share_shaped_reward(si.expr_o.train.reward_c, sa.expr_o.train.reward_c,
                                                     alpha_1=self.params.alpha_I, alpha_2=self.params.alpha_D,
                                                     gamma=self.params.gamma)

        results_ind.append(result_ind)
        results_dep.append(result_dep)

    def _backprop(self, node, reward, de_set=True):
        """
        Recursive backpropagation step of MCTS (top to bottom)
        :param node: current node
        :param reward: rewards to be backpropagated
        :param q_mode: mode
        :param reset: reset flag if is_set should be reset in node update
        :param fixed: fixed flag if tree is fixed to prevent resetting is_set flag
        :return:
        """
        if node is not None and node.value is not None:
            if not node.is_set:
                return

            if not node.fixed_value:
                node.update(reward, de_set)

            if node.is_const_var():
                return

            self._backprop(node.right, reward, de_set)
            if not node.is_single_op():
                self._backprop(node.left, reward, de_set)

    def _evaluate_root_expr(self, tree, ind_expr=None, use_complexity=True):
        eval_tree = tree.shallow_clone()
        eval_tree.set_fixed_values(eval_tree.root)
        expr = eval_tree.to_sympy_expr(subs={"c": "Coeff"})
        hash = eval_tree.cur_canonical_hash
        n_c = eval_tree.set_nodes

        if ind_expr is not None:
            cached, res = self.evaluator.eval_cache.get(hash, expr, ind_expr.expr)
        else:
            cached, res = self.evaluator.eval_cache.get(hash, expr)

        if cached:
            return res

        expr_str = str(expr)

        eval_expr = self.evaluator.evaluate_expr(expr_str, n_c, hash, ind_expr, use_complexity)
        return eval_expr
