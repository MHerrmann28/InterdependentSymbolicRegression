import sympy as sp
from Utils.mathTree import MCTSTree
from dataclasses import dataclass
from Utils.graph import MCTSGraphDynamic


class MCTSData:
    def __init__(self, cfg, rq_idx=0, name='MCTS', itq=None, irq=None, is_dependent=False):
        self.cfg = cfg
        self.word2id = cfg.word2id
        self.num_ops = len(self.word2id)
        self.tree = MCTSTree(cfg.word2id, out_dim=cfg.architecture.out_dim, is_dependent=is_dependent)
        self.start_tree = self.tree.clone()
        self.min_points_split = cfg.mcts.min_points_split
        self.uct_expl = self.parse_uct_explo(cfg.mcts.uct_explo)

        self.mode = cfg.mcts.mode
        self.max_expr_len = cfg.max_expr_len
        self.name = name

        # Simulation members
        self.simulations_per_node = cfg.mcts.simulations_per_node
        self.episodes = cfg.mcts.episodes
        self.episodes_ps = cfg.mcts.episodes_per_sample
        self.max_depth = cfg.mcts.max_depth
        self.max_breadth = 2 ** self.max_depth

        # Queues
        self.rq_idx = rq_idx
        self.itq = itq
        self.irq = irq

        # GNN
        self.graph = None
        self.root_graph = None
        self.max_cl_expr_len = self.max_expr_len

    def parse_uct_explo(self, explo):
        if isinstance(explo, str):
            return float(sp.sympify(explo))
        else:
            return explo

    def preprocess_next_iteration(self):
        self.tree.arity = 1
        self.tree.set_nodes = 0
        self.tree.reset_all_encodings(False)
        self.graph.reset_graph()

    def reset(self):
        self.tree.reset()
        self.tree = self.start_tree.clone()
        self.graph.reset_graph()

    def simulation_reset(self):
        self.tree.arity = 1
        self.tree.reset_all_encodings(False)
        self.tree.reset_dicts()
        self.graph.reset_graph()

    def episode_reset(self):
        self.tree.reset()
        self.tree = self.start_tree.clone()
        self.tree.reset_dicts()
        self.graph.reset_graph()

    def init_graphs(self):
        self.graph = MCTSGraphDynamic(self.word2id)
        self.root_graph = MCTSGraphDynamic(self.word2id)

@dataclass
class MCTSSelection:
    curr_expr: str
    stack: object
    tree: object
    out_dim: int
    max_expr_len: int
    max_depth: int

@dataclass
class MCTSParams:
    alpha_I: float
    alpha_D: float
    beta: float
    gamma: float
    delta_I: float
    delta_D: float
    epsilonI: float
    epsilonD: float


