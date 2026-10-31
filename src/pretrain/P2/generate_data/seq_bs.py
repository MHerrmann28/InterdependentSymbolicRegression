from Utils.cache import SampleCache
import time
from src.dual_mcts import DualMCTSProcess
from Utils.dataLoader import SingleDataLoader


class BeamSearchProcess(DualMCTSProcess):
    def __init__(self,
                 cfg,
                 dq=None,
                 rq_idx=0,
                 name='MCTS',
                 itqi=None,
                 itqd=None,
                 irq=None,
                 result_q=None,
                 heartbeat_q=None,
                 global_stop_event=None):
        super().__init__(cfg,
                         rq_idx=rq_idx,
                         global_stop_event=global_stop_event,
                         name=name,
                         itqi=itqi,
                         itqd=itqd,
                         irq=irq,
                         result_q=result_q,
                         heartbeat_q=heartbeat_q)

        self.couple_mode = cfg.couple_mode
        self.dq = dq
        self.max_nn_samples = 50
        self.sample_cache = SampleCache(self.mode, self.dq, self.max_nn_samples)

        if self.couple_mode == 'single':
            self.loader = SingleDataLoader(self.cfg, self.mode, self.mcts_data_ind.min_points_split, self.mcts_data_dep.min_points_split)
            self.loader.create_data()

    def main_loop(self):
        for ep in range(self.episodes):
            print(f"Starting next training episode: {ep}, {self.name}")
            start_train_sample_time = time.time()

            self.reset()
            self._prepare_data()
            self.episode_reset()
            #send_heartbeat(self.heartbeat_q, "start_ind", ep)
            beam_expr_ind = self.beamsearch.search('ind')
            for s in beam_expr_ind:
                self._eval_or_cache_ind_rollout(s)
                if self.couple_mode == 'single':
                    self._process_single(s)

            if self.couple_mode == 'dual':
                beam_expr_ind.sort(key=lambda s: s.expr_o.train.metrics.mse)
                bound = self.beam_size

                for si in beam_expr_ind[:bound]:
                    #send_heartbeat(self.heartbeat_q, "start_dep", ep)
                    self.mcts_data_ind.graph.next_node.append(None)
                    beam_expr_dep = self.beamsearch.search('dep', 'ind', si.graph, False)

                    for sa in beam_expr_dep:
                        self._eval_or_cache_dep_rollout(sa, si)
                        self._process_pair(si, sa)

                    beam_expr_dep.sort(key=lambda s: s.expr_o.train.metrics.mse)

            if self.mode != 'test':
                print(f'Time: {time.time() - start_train_sample_time}')
                if self.couple_mode == 'dual':
                    self.sample_cache.submit_samples(self.cfg.dep.architecture.out_dim)
                else:
                    self.sample_cache.submit_samples(self.cfg.ind.architecture.out_dim)
            self.sample_cache.clear()

        #send_heartbeat(self.heartbeat_q, "done", 0)
        time.sleep(10.0)
        print(f"Worker: {self.name} finished!")

    def _process_pair(self, si, sa):
        self.sample_cache.add((si.expr_o.expr, sa.expr_o.expr),
                              self.train_points_ind.cpu().numpy(),
                              self.train_points_dep.cpu().numpy(),
                              sa.build_graph,
                              sa.expr_o.train.reward_c,
                              sa.build_graph.x.shape[0])

    def _process_single(self, si):
        self.sample_cache.add(si.expr_o.expr,
                              self.train_points_ind.cpu().numpy(),
                              None,
                              si.build_graph,
                              si.expr_o.train.reward_c,
                              si.build_graph.x.shape[0])
