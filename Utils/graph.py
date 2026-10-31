import numpy as np
import torch as T
from torch_geometric.data import Data
from Utils.utils import get_operator_arity


class MCTSGraphDynamic:
    def __init__(self, word2id, max_expr_len=60, start_token=False):
        """
        Initializes a dynamic graph with a root node and positional features.
        Node features: [op, arity, set, enabled, depth, breadth]
        """
        self.max_expr_len = max_expr_len
        self.word2id = word2id
        self.id2word = {v: k for k, v in word2id.items()}
        self.start_token = start_token
        self.reset_graph()

    def _add_node(self, parent_idx, name):
        if parent_idx is not None:
            parent_depth = self.node_depths[parent_idx]
            depth = parent_depth + 1
            siblings = [
                i for i, (p, _) in enumerate(self.edge_idxs)
                if p == parent_idx and self.edge_types[i] != 2
            ]
            child_breadth = len(siblings)

            parent_breadth = self.node_breadths[parent_idx]
            breadth = 2 * parent_breadth + child_breadth
        else:
            depth = 0
            child_breadth = -1
            breadth = 0

        new_node = [0.0, 0.0, float(depth), float(breadth), float(child_breadth)]
        self.nodes.append(new_node)
        self.node_names.append(name)

        new_idx = len(self.nodes) - 1

        # Add edge from parent if parent exists
        if parent_idx is not None:
            self.edge_idxs.append((parent_idx, new_idx))
            self.edge_types.append(int(child_breadth))
            self.edge_idxs.append((self.last_node_idx, new_idx))
            self.edge_types.append(int(2))
            self.edge_times.append(new_idx)
        else:
            if self.start_token:
                self.edge_idxs.append((0, new_idx))

        self.node_depths.append(depth)
        self.node_breadths.append(breadth)
        self.node_child_breadths.append(child_breadth)
        self.last_node_idx = new_idx

        return new_idx

    def add_node(self, node):
        """
        Adds a node dynamically, storing depth and breadth positional features.
        """
        if node.parent is None:
            parent_idx = None
        else:
            parent_idx = node.parent.graph_idx

        new_idx = self._add_node(parent_idx, node.name)
        node.graph_idx = new_idx
        return

    def add_node_by_parent(self, parent_idx, name):
        return self._add_node(parent_idx, name)

    def _update_node(self, parent_idx, node_idx, token, value):
        arity = get_operator_arity(value, nesyrem=True) + 1
        self.arity += arity - 2

        if parent_idx is not None:
            self.stack[parent_idx] -= 1
            if self.stack[parent_idx] == 0:
                self.next_node.pop()

        remaining_arity = arity - 1
        self.stack.append(remaining_arity)
        if remaining_arity != 0:
            self.next_node.append(node_idx)

        self.nodes[node_idx][0] = token
        self.nodes[node_idx][1] = arity

    def update_node(self, node):
        """
        Updates node features except for positional features.
        """
        node_idx = node.graph_idx
        if node_idx is None:
            node_idx = 0
            node.graph_idx = 0

        if node.parent is None:
            parent_idx = None
        else:
            parent_idx = node.parent.graph_idx

        self._update_node(parent_idx, node_idx, node.token, node.value)

    def update_node_by_idx(self, parent_idx, node_idx, token, value):
        """
        Updates node features except for positional features.
        """
        self._update_node(parent_idx, node_idx, token, value)

    def reset_graph(self):
        """
        Resets the graph to only the root node.
        """
        self.counter = 0
        self.node_depths = []
        self.node_child_breadths = []
        self.node_breadths = []
        self.edge_idxs = []
        self.node_names = []
        self.edge_types = []
        self.edge_times = []
        self.stack = []
        self.next_node = []

        self.last_node_idx = None
        self.arity = 1

        if self.start_token:
            self.nodes = [[self.word2id["S"], 0.0, 0.0, 0.0, -1.0]]
            self.node_names = ["S"]
        else:
            self.nodes = []
            self.node_names = []

    def build_final_graph(self, is_undirected=False):
        x = T.tensor(self.nodes, dtype=T.float32)
        if len(self.edge_idxs) > 0:
            edge_index = T.tensor(self.edge_idxs, dtype=T.long).t().contiguous()
            edge_type = T.tensor(self.edge_types, dtype=T.long)
            edge_time = T.tensor(self.edge_times, dtype=T.long)
        else:
            edge_index = T.empty((2, 0), dtype=T.long)
            edge_type = T.empty((0,), dtype=T.long)
            edge_time = T.tensor((0,), dtype=T.long)

        if is_undirected and edge_index.numel() > 0:
            # edge_index, edge_type = to_undirected(edge_index, edge_attr=edge_type)
            src, dst = edge_index
            rev_edge_idx = T.stack([dst, src], dim=0)
            rev_edge_type = edge_type + 2
            rev_edge_time = edge_time

            edge_index = T.cat([edge_index, rev_edge_idx], dim=1)
            edge_type = T.cat([edge_type, rev_edge_type], dim=0)
            edge_time = T.cat([edge_time, rev_edge_time], dim=0)

        graph = Data(x=x, edge_index=edge_index, edge_type=edge_type, edge_time=edge_time)
        return graph

    def to_sympy_expr(self, subs=None):
        prefix = list(np.array(self.nodes, dtype=int)[:, 0])
        prefix = [self.id2word[i] for i in prefix][::-1]
        stack = []
        for token in prefix:
            arity = get_operator_arity(token, nesyrem=True)
            if arity == 2:
                a = stack.pop()
                b = stack.pop()
                if token == "add":
                    expr = f"({a})+({b})"
                elif token == "sub":
                    expr = f"({a})-({b})"
                elif token == "mul":
                    expr = f"({a})*({b})"
                elif token == "div":
                    expr = f"({a})/({b})"
                elif token == "pow":
                    expr = f"({a})**({b})"
                else:
                    expr = f"({a} {token} {b})"

                stack.append(expr)
            elif arity == 1:
                a = stack.pop()
                stack.append(f"{token}({a})")
            else:
                if subs is None or token not in subs.keys():
                    stack.append(token)
                else:
                    sub_val = subs[token]
                    stack.append(sub_val)

        return stack[0]

    def get_prefix_hash(self, ind_encoding=None):
        if len(self.nodes) == 0:
            if ind_encoding is None:
                return hash((tuple([]), len([])))
            else:
                return hash((tuple([]), len([]), tuple(ind_encoding), len(ind_encoding)))
        can_enc = list(np.array(self.nodes, dtype=int)[:, 0])
        if ind_encoding is None:
            return hash((tuple(can_enc), len(can_enc)))
        else:
            return hash((tuple(can_enc), len(can_enc), tuple(ind_encoding), len(ind_encoding)))

    def get_can_enc(self):
        return list(np.array(self.nodes, dtype=int)[:, 0])


def interleave_nodes(a, b, use_virt_node, word2id, update_ind_tokens_map=None):
    result = []
    map_a = {}
    map_b = {}
    edges = []
    edge_types = []
    segments = []
    k = 0
    for i, (x, y) in enumerate(zip(a, b)):
        new_x = x.copy()
        new_y = y.copy()
        new_x.append(0.0)
        new_y.append(1.0)
        segments.append(0)
        segments.append(1)

        if update_ind_tokens_map is not None:
            old_token = new_x[0]
            new_token = update_ind_tokens_map[old_token]
            new_x[0] = new_token

        result.extend((new_x, new_y))
        map_a[i] = k
        map_b[i] = k + 1

        if k != 0:
            edges.append((k - 1, k))
            edge_types.append(3)
        edges.append((k, k + 1))
        edge_types.append(3)
        k += 2

    if len(a) > len(b):
        if k != 0:
            edges.append((k - 1, k))
            edge_types.append(3)
        for i in range(min(len(a), len(b)), len(a)):
            map_a[i] = k
            new_a = a[i].copy()
            new_a.append(0.0)
            segments.append(0)

            if update_ind_tokens_map is not None:
                old_token = new_a[0]
                new_token = update_ind_tokens_map[old_token]
                new_a[0] = new_token

            result.append(new_a)
            k += 1

            if i == min(len(a), len(b)):
                if use_virt_node:
                    node = [word2id["FD"], 0.0, 0.0, 0.0, 0.0, 1.0]
                    segments.append(1)
                    result.append(node)
                    k += 1
    elif len(a) < len(b):
        for i in range(min(len(a), len(b)), len(b)):
            if i == min(len(a), len(b)):
                if use_virt_node:
                    node = [word2id["FI"], 0.0, 0.0, 0.0, 0.0, 0.0]
                    segments.append(0)
                    result.append(node)
                    k += 1

            map_b[i] = k
            new_b = b[i].copy()
            new_b.append(1.0)
            segments.append(1)
            result.append(new_b)
            k += 1
    else:
        if use_virt_node:
            dependency = len(result) % 2
            if dependency == 0:
                token = word2id["FI"]
            else:
                token = word2id["FD"]

            node = [token, 0.0, 0.0, 0.0, 0.0, float(dependency)]
            segments.append(int(dependency))
            result.append(node)

    return result, map_a, map_b, edges, edge_types, segments


def remap_edge_idxs(edges_ind, edges_dep, map_ind, map_dep):
    edges_ind_remap = [(map_ind[l], map_ind[r]) for (l, r) in edges_ind]
    edges_dep_remap = [(map_dep[l], map_dep[r]) for (l, r) in edges_dep]

    return edges_ind_remap, edges_dep_remap


def combine_graphs(graph_ind, graph_dep, word2id, use_virt_node=True, update_ind_tokens_map=None):
    nodes_ind = graph_ind.nodes
    nodes_dep = graph_dep.nodes
    edges_ind = graph_ind.edge_idxs
    edges_dep = graph_dep.edge_idxs
    nodes_interdep, map_ind, map_dep, edges_interdep, types_interdep, segments = interleave_nodes(nodes_ind, nodes_dep,
                                                                                        use_virt_node, word2id, update_ind_tokens_map)
    edges_ind_remap, edges_dep_remap = remap_edge_idxs(edges_ind, edges_dep, map_ind, map_dep)

    combined_graph = MCTSGraphDynamic(word2id)
    combined_graph.nodes = nodes_interdep
    combined_graph.edge_idxs = edges_interdep + edges_ind_remap + edges_dep_remap
    combined_graph.edge_types = types_interdep + graph_ind.edge_types + graph_dep.edge_types

    combined_graph = combined_graph.build_final_graph(is_undirected=False)
    combined_graph.segments = T.tensor(segments, dtype=T.long)
    return combined_graph

