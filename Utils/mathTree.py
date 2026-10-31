import numpy as np
import sympy as sp
import math
import copy
from Utils.utils import create_virtual_policy
from Utils.utils import get_operator_arity
from Utils.cache import StateIdHashCache, MCTSStateMemory
from Utils.graph import MCTSGraphDynamic
from Utils.tree_utils import preorder


class TreeNode:
    def __init__(self, token, word2id, id2word, shallow=False, parent=None, out_dim=None, name=None):
        self.word2id = word2id
        self.id2word = id2word
        self.token = token
        self.value = id2word[token]
        self.left = None
        self.right = None
        self.parent = parent
        self.graph_idx = 0
        self.name = self._set_name(name)
        self.is_shallow = shallow
        self.fixed_value = None
        self.is_set = False
        self.cur_state_id = 0
        self.out_dim = out_dim if out_dim else len(self.word2id)
        self.depth = self._set_depth()

        if not self.is_shallow:
            self.is_expanded = []
            self.state_memory = StateIdHashCache()
            self.mcts_stats = MCTSStateMemory()
            self.interdep_priors = {}
            self.virtual_policy = self._set_virtual_policy(out_dim)

    def _set_name(self, name):
        if self.parent is None:
            return "R"
        else:
            if name is not None:
                return self.parent.name + "_" + name
            else:
                return self.parent.name + "_"

    def _set_depth(self):
        if self.parent:
            return self.parent.depth + 1
        else:
            return 0

    def _set_virtual_policy(self, out_dim):
        if out_dim:
            return create_virtual_policy(out_dim).reshape(1, out_dim)
        else:
            return create_virtual_policy(len(self.word2id)).reshape(1, len(self.word2id))

    def is_single_op(self):
        if self.value in {"add", "sub", "div", "mul", "pow"}:
            return False
        return True

    def is_const_var(self):
        if self.value in {"x_1", "x_0", "c"} or self.value in [str(i) for i in range(-3, abs(6))]:
            return True
        return False

    def reset(self):
        if self.left is not None:
            self.left.reset()
        if self.right is not None:
            self.right.reset()

        self.left = self.right = None

        self.is_expanded.clear()
        self.state_memory.reset()
        self.mcts_stats.reset()
        self.interdep_priors.clear()

    def reset_dicts(self):
        if self.left is not None:
            self.left.reset_dicts()
        if self.right is not None:
            self.right.reset_dicts()

        self.is_expanded.clear()
        self.state_memory.reset()
        self.mcts_stats.reset()
        self.interdep_priors.clear()

    def update(self, reward, de_set):
        """
        Updates the dictionaries/members of the node. (Called during backpropagation)
        :param reward: reward of the current tree
        :param q_mode: mode
        :param reset: if node should be reset (treated as not set during mcts process)
        :return:
        """
        self.is_set = not de_set

        untried_state_ops = self.mcts_stats.get_untried_ops(self.cur_state_id)
        if untried_state_ops[0] != -1:
            if isinstance(reward, list):
                self.mcts_stats.set_max_reward(self.cur_state_id, self.token, np.max(reward))
                self.mcts_stats.add_visits(self.cur_state_id, self.token, 1)
                self.mcts_stats.update_mean_reward(self.cur_state_id, self.token, np.mean(reward))
            else:
                self.mcts_stats.set_max_reward(self.cur_state_id, self.token, reward)
                self.mcts_stats.add_visits(self.cur_state_id, self.token, 1)
                self.mcts_stats.update_mean_reward(self.cur_state_id, self.token, reward)

    def get_state_id(self, state_hash):
        state_id = self.state_memory.get_id_from_hash(state_hash)
        if len(self.is_expanded) <= state_id:
            return state_id, False
        return state_id, True

    def get_available_operators(self, max_depth, open_slots, remaining_nodes, pad=0, root_fix=False):
        """
        Returns list of available operators for a node.
        :param max_depth: max depth of the tree
        :param analysis: analysis of the input samples to filter invalid operators
        :return: list of available operators
        """
        mask = ["S", "F", "P", "FI", "FD"]

        if self.parent is not None:
            sibling = self.parent.left if self.parent.right is self else self.parent.right

            if root_fix:
                value = self.parent.fixed_value
                if sibling is not None:
                    sibling_value = sibling.fixed_value
                else:
                    sibling_value = ""
            else:
                value = self.parent.value
                if sibling is not None:
                    sibling_value = sibling.value
                else:
                    sibling_value = ""

            if value in {"sin", "cos", "tan", "pow2", "pow3", "pow4", "pow5", "abs", "exp"}:
                mask.append("c")
                mask.extend(str(i) for i in range(-3, abs(6)))

            if value == "pow" and self.parent.right is self:
                mask.append("sin")
                mask.append("cos")
                mask.append("tan")
                mask.append("log")
                mask.append("exp")
                mask.append("sqrt")
                mask.append("abs")

            if value in {"sqrt", "log", "ln"}:
                mask.append("c")
                mask.extend(str(i) for i in range(-3, abs(6)))
                #mask.append("sin")
                #mask.append("cos")
                #mask.append("tan")

            if value == "mul":
                mask.append("1")
                mask.append("0")

            if value == "div" and self.parent.right is self:
                mask.append("1")
                mask.append("0")

            if value == "add" and sibling.is_set and "c" == sibling_value:
                mask.append("c")
            if value == "sub" and sibling.is_set and "c" == sibling_value:
                mask.append("c")
            if value == "mul" and sibling.is_set and "c" == sibling_value:
                mask.append("c")
            if value == "div" and sibling.is_set and "c" == sibling_value:
                mask.append("c")

            if value == "add" and sibling.is_set and "x_1" == sibling_value:
                mask.append("x_1")
            if value == "sub" and sibling.is_set and "x_1" == sibling_value:
                mask.append("x_1")
            if value == "mul" and sibling.is_set and "x_1" == sibling_value:
                mask.append("x_1")
            if value == "div" and sibling.is_set and "x_1" == sibling_value:
                mask.append("x_1")

            if value == "add" and sibling.is_set and "x_0" == sibling_value:
                mask.append("x_0")
            if value == "sub" and sibling.is_set and "x_0" == sibling_value:
                mask.append("x_0")
            if value == "mul" and sibling.is_set and "x_0" == sibling_value:
                mask.append("x_0")
            if value == "div" and sibling.is_set and "x_0" == sibling_value:
                mask.append("x_0")

        else:
            mask.append("c")
            mask.extend(str(i) for i in range(-3, abs(6)))

        if self.depth >= max_depth:
            avail_ops = [0] * len(self.word2id) + [0] * pad
            if "x_0" not in self.word2id:
                if "x_1" in mask:
                    avail_ops[self.word2id["c"]] = 1
                elif "c" in mask:
                    avail_ops[self.word2id["x_1"]] = 1
                else:
                    avail_ops[self.word2id["x_1"]] = 1
                    avail_ops[self.word2id["c"]] = 1
                return avail_ops
            else:
                if "x_0" in mask and "x_1" in mask:
                    avail_ops[self.word2id["c"]] = 1
                elif "c" in mask and "x_1" in mask:
                    avail_ops[self.word2id["x_0"]] = 1
                elif "c" in mask and "x_0" in mask:
                    avail_ops[self.word2id["x_1"]] = 1
                elif "x_0" in mask:
                    avail_ops[self.word2id["x_1"]] = 1
                    avail_ops[self.word2id["c"]] = 1
                elif "x_1" in mask:
                    avail_ops[self.word2id["x_0"]] = 1
                    avail_ops[self.word2id["c"]] = 1
                elif "c" in mask:
                    avail_ops[self.word2id["x_0"]] = 1
                    avail_ops[self.word2id["x_1"]] = 1
                else:
                    avail_ops[self.word2id["x_0"]] = 1
                    avail_ops[self.word2id["x_1"]] = 1
                    avail_ops[self.word2id["c"]] = 1
                return avail_ops

        avail_ops = [1] * len(self.word2id) + [0] * pad
        for op in self.word2id.keys():
            if op in mask:
                avail_ops[self.word2id[op]] = 0
                continue

            arity = get_operator_arity(op, nesyrem=True)

            new_open = open_slots - 1 + arity
            new_remaining = remaining_nodes - 1

            allowed = (open_slots > 0 and 0 <= new_open <= new_remaining and self.depth < max_depth)

            avail_ops[self.word2id[op]] = 1 if allowed else 0

        if not any(avail_ops):
            avail_ops[self.word2id["c"]] = 1

        return avail_ops

    def get_uct_op(self, state_id, c_puct=math.sqrt(2), beta=0.5, delta=0.5, interdep_hash=None):
        """
        Computed the UCT of the current node. UCT is influenced by boost priors for independent mcts.
        Instead of mean or max of Q_value a hybrid is used, which shift towards mean the more visits the node has.
        :param current_tree_state: current state of the tree
        :param avail_ops: available operators for this node
        :param boost_prior: priors to boost independent mcts priors, if dependent tree had good results
        :param boost_decay: decay of the boost priors
        :param exploration: exploration factor of the uct
        :param lam_0: entry lambda for the hybrid Q_value
        :return: uct choosen operator
        """
        # According to alphatensor and alphazero paper
        total_visits = np.sum(self.mcts_stats.get_visits(state_id))
        avail_ops = self.mcts_stats.get_available_ops(state_id)

        Q_Hybrid = delta * self.mcts_stats.get_max_rewards(state_id) + (1 - delta) * self.mcts_stats.get_mean_rewards(state_id)

        priors = avail_ops * self.mcts_stats.get_policy(state_id) * self.mcts_stats.get_blocked_ops(state_id)
        priors = priors / np.sum(priors)

        if interdep_hash is not None and beta != 1.0:
            priors_interdep = avail_ops * self.interdep_priors[state_id][interdep_hash] * self.mcts_stats.get_blocked_ops(state_id)
            priors_interdep = priors_interdep / np.sum(priors_interdep)
            priors = beta * priors + (1 - beta) * priors_interdep

        uct_scores = Q_Hybrid + c_puct * priors * (np.sqrt(total_visits) / (1 + self.mcts_stats.get_visits(state_id)))

        operation_idx = np.argmax(uct_scores)

        if np.sum(self.mcts_stats.get_visits(state_id)) == 0:
            choices = np.flatnonzero(avail_ops)
            operation_idx = np.random.choice(choices)

        return self.id2word[operation_idx]

    def select_best_op(self, state_id, temp=1.0, training=False):
        visits = self.mcts_stats.get_visits(state_id)

        if temp == 0 or not training:
            idx = np.argmax(visits)
            self.fixed_value = self.id2word[idx]
            self.value = self.id2word[idx]
            self.token = idx
            self.is_set = True
            return self.id2word[idx]

        visits = visits ** (1.0 / temp)
        pi = visits / np.sum(visits)
        idx = np.random.choice(self.out_dim, p=pi)
        self.fixed_value = self.id2word[idx]
        self.value = self.id2word[idx]
        self.token = idx
        self.is_set = True
        return self.id2word[idx]

    def create_new_state(self, max_depth, open_slots, remaining_nodes, state_id, pad=0):
        avail_ops = self.get_available_operators(max_depth, open_slots, remaining_nodes, pad=pad)
        self.is_expanded.append(False)
        self.mcts_stats.create_new_state(state_id, avail_ops)


class MCTSTree:
    def __init__(self, word2id, prefix_tokens=None, is_dependent=False, shallow=False, out_dim=None):
        self.word2id = word2id
        self.id2word = {v: k for k, v in word2id.items()}
        self.is_dependent = is_dependent
        self.is_shallow = shallow
        self.set_nodes = 0

        if out_dim:
            self.op_len = out_dim
        else:
            len(word2id)

        # tree arities
        self.arity = 1
        self.root_arity = 1

        # encodings & hashes
        self.cur_canonical_enc = []
        self.cur_fixed_pre_enc = []

        if self.is_dependent:
            self.cur_canonical_hash = 1
            self.cur_fixed_pre_hash = 1
        else:
            self.cur_canonical_hash = 0
            self.cur_fixed_pre_hash = 0

        self.prefix_tokens = prefix_tokens
        if self.prefix_tokens:
            self.root = self._build_from_prefix()
        else:
            self.root = TreeNode(0, self.word2id, self.id2word, shallow=self.is_shallow, out_dim=self.op_len)

    def clone(self):
        return copy.deepcopy(self)

    def shallow_clone(self):
        if self.is_shallow:
            clone = self.clone()
        else:
            clone = MCTSTree(self.word2id.copy(), prefix_tokens=self._to_prefix().copy(), shallow=True, out_dim=self.op_len)
            clone.cur_canonical_enc = self.cur_canonical_enc.copy()
            clone.cur_fixed_pre_enc = self.cur_fixed_pre_enc.copy()
            clone.cur_canonical_hash = self.cur_canonical_hash
            clone.cur_fixed_pre_hash = self.cur_fixed_pre_hash

        return clone

    def reset(self):
        self.root.reset()
        self.root = None

    def reset_dicts(self):
        self.root.reset_dicts()

    def set_node_operator(self, node, op, ind_encoding=None):
        node.value = op
        node.token = node.word2id[op]
        node.is_set = True
        self.set_nodes += 1
        self.update_can_enc(ind_encoding)
        self.arity += get_operator_arity(node.value, nesyrem=True) - 1

    def set_new_root(self, current_root, max_depth, mode, tep, ind_encoding=None):
        is_training = mode == 'train'

        state_hash = self.cur_fixed_pre_hash
        state_id = current_root.state_memory.get_id_from_hash(state_hash)

        op = current_root.select_best_op(state_id, training=is_training, temp=0.0)
        self.update_fixed_enc(ind_encoding)
        self.root_arity = self.root_arity + get_operator_arity(op, nesyrem=True) - 1

        new_root = self._find_new_root(self.root, 0, max_depth)

        return new_root

    def set_fixed_values(self, node):
        self.cur_canonical_enc = self.cur_fixed_pre_enc
        self.cur_canonical_hash = self.cur_fixed_pre_hash

        if node is None:
            return
        if node.fixed_value is None:
            return

        node.value = node.fixed_value

        self.set_fixed_values(node.left)
        self.set_fixed_values(node.right)

    def _find_new_root(self, node, depth, max_depth):
        if depth >= max_depth:
            return None

        if not node.fixed_value:
            return node

        if node.fixed_value and node.is_const_var():
            return None

        if node.is_single_op():
            if node.right is None:
                node.right = TreeNode(0, self.word2id.copy(), self.id2word.copy(), self.is_shallow, parent=node,
                                      out_dim=node.out_dim, name="r")

            return self._find_new_root(node.right, depth + 1, max_depth)
        else:
            if node.left is None:
                node.left = TreeNode(0, self.word2id.copy(), self.id2word.copy(), self.is_shallow, parent=node,
                                      out_dim=node.out_dim, name="l")
            r_l = self._find_new_root(node.left, depth + 1, max_depth)
            if r_l is not None:
                return r_l

            if node.right is None:
                node.right = TreeNode(0, self.word2id.copy(), self.id2word.copy(), self.is_shallow, parent=node,
                                      out_dim=node.out_dim, name="r")
            return self._find_new_root(node.right, depth + 1, max_depth)

    def update_can_enc(self, ind_encoding=None):
        self.cur_canonical_enc = []
        preorder(self.root, self.cur_canonical_enc, only_set=True, name="R")
        self.update_can_hash(ind_encoding)

    def update_fixed_enc(self, ind_encoding=None):
        self.cur_fixed_pre_enc = []
        preorder(self.root, self.cur_fixed_pre_enc, only_fixed=True, name="R")
        self.update_fixed_hash(ind_encoding)

    def update_can_hash(self, ind_encoding=None):
        if ind_encoding is None:
            self.cur_canonical_hash = hash((tuple(self.cur_canonical_enc), len(self.cur_canonical_enc)))
        else:
            self.cur_canonical_hash = hash((tuple(self.cur_canonical_enc), len(self.cur_canonical_enc),
                                            tuple(ind_encoding), len(ind_encoding)))

    def update_fixed_hash(self, ind_encoding=None):
        if ind_encoding is None:
            self.cur_fixed_pre_hash = hash((tuple(self.cur_fixed_pre_enc), len(self.cur_fixed_pre_enc)))
        else:
            self.cur_fixed_pre_hash = hash((tuple(self.cur_fixed_pre_enc), len(self.cur_fixed_pre_enc),
                                            tuple(ind_encoding), len(ind_encoding)))

    def reset_all_encodings(self, reset_fixed):
        self.cur_canonical_enc.clear()

        if self.is_dependent:
            self.cur_canonical_hash = 1
        else:
            self.cur_canonical_hash = 0
        if reset_fixed:
            self.cur_fixed_pre_enc.clear()

            if self.is_dependent:
                self.cur_fixed_pre_hash = 1
            else:
                self.cur_fixed_pre_hash = 0

    def _to_prefix(self):
        pre = []
        preorder(self.root, pre, only_set=True)
        return pre

    def _build_from_prefix(self):
        stack = []
        for token in reversed(self.prefix_tokens):
            if token < 3:
                continue
            node = TreeNode(token, self.word2id.copy(), self.id2word.copy(), shallow=self.is_shallow)
            if node.value in {"add", "sub", "div", "mul", "pow"}:
                node.left = stack.pop()
                node.right = stack.pop()
                node.left.parent = node
                node.right.parent = node

            elif node.value in {"sqrt", "sin", "cos", "tan", "log", "exp", "abs", "acos", "asin", "atan", "cosh", "coth",
                                "ln", "sinh", "tanh"}:
                node.right = stack.pop()
                node.right.parent = node

            stack.append(node)

        root = stack[-1]
        return root

    def to_graph_bfs(self):
        graph = MCTSGraphDynamic(self.word2id)
        node = self.root
        queue = [[node, 'R']]

        while queue:
            current_level = queue
            next_level = []

            for current_node, name in current_level:
                if current_node is not self.root:
                    current_node.name = f"{current_node.parent.name}_{name}"
                    graph.add_node(current_node)
                else:
                    current_node.name = name
                graph.update_node(current_node)

                if not current_node.is_single_op():
                    if current_node.left is not None:
                        next_level.append([current_node.left, 'l'])
                    if current_node.right is not None:
                        next_level.append([current_node.right, 'r'])
                else:
                    if current_node.right is not None:
                        next_level.append([current_node.right, 'r'])
            queue = next_level
        return graph

    def to_graph_prefix(self, start_token=False):
        graph = MCTSGraphDynamic(self.word2id, start_token=start_token)
        preorder(self.root, graph, name='R')
        return graph

    def to_sympy_expr(self, node=None, depth=0, subs=None):
        """
        Recursive function to create sympy expression from current tree bot to top.
        :param node: current node
        :param level: current level
        :return: sympy expression of node
        """
        if node is None and depth == 0:
            node = self.root
        elif node is None:
            return 0, 0, 0

        if node.value is None:
            return 0, 0, 0

        #if not node.is_set:
        #    return 0, 0, 0

        if node.is_const_var():
            if subs is None or node.value not in subs.keys():
                if node is self.root:
                    return sp.symbols(node.value)
                return sp.symbols(node.value), 1, depth
            else:
                sub_val = subs[node.value]
                if node is self.root:
                    return sp.symbols(sub_val)
                return sp.symbols(sub_val), 1, depth

        right_expr, desc_r, max_level_r = self.to_sympy_expr(node.right, depth + 1, subs=subs)
        desc_l = 0
        max_level = max_level_r

        if not node.is_single_op():
            left_expr, desc_l, max_level_l = self.to_sympy_expr(node.left, depth + 1, subs=subs)
            max_level = max(max_level_l, max_level_r)

        node.descendant_c = desc_l + desc_r + 1

        if node.value == "add":
            node.expr = left_expr + right_expr
        elif node.value == "sub":
            node.expr = left_expr - right_expr
        elif node.value == "mul":
            node.expr = left_expr * right_expr
        elif node.value == "div":
            node.expr = left_expr / right_expr
        elif node.value == "pow":
            node.expr = left_expr ** right_expr
        elif node.value == "neg":
            node.expr = -1 * right_expr
        elif node.value == "sin":
            node.expr = sp.sin(right_expr)
        elif node.value == "cos":
            node.expr = sp.cos(right_expr)
        elif node.value == "tan":
            node.expr = sp.tan(right_expr)
        elif node.value == "exp":
            node.expr = sp.exp(right_expr)
        elif node.value == "log":
            node.expr = sp.log(right_expr)
        elif node.value == "ln":
            node.expr = sp.log(right_expr)
        elif node.value == "sqrt":
            node.expr = sp.sqrt(right_expr)
        elif node.value == "abs":
            node.expr = sp.Abs(right_expr)
        elif node.value == "Abs":
            node.expr = sp.Abs(right_expr)
        elif node.value == "asin":
            node.expr = sp.asin(right_expr)
        elif node.value == "acos":
            node.expr = sp.acos(right_expr)
        elif node.value == "atan":
            node.expr = sp.atan(right_expr)
        elif node.value == "sinh":
            node.expr = sp.sinh(right_expr)
        elif node.value == "cosh":
            node.expr = sp.cosh(right_expr)
        elif node.value == "tanh":
            node.expr = sp.tanh(right_expr)
        elif node.value == "coth":
            node.expr = sp.tanh(right_expr)
        else:
            raise ValueError(f"Unknown operator: {node.value}")

        if node is self.root:
            self.max_level = max(depth, max_level)
            return node.expr
        else:
            return node.expr, node.descendant_c, max(depth, max_level)

    def add_missing_nodes(self, curr_node, stack):
        if not curr_node.is_const_var():
            if curr_node.is_single_op():
                if curr_node.right is None:
                    curr_node.right = TreeNode(0, self.word2id, self.id2word, self.is_shallow,
                                                  parent=curr_node, out_dim=curr_node.out_dim,
                                                  name="r")

                curr_node.right.parent = curr_node
                stack.append(curr_node.right)
                return 1
            else:
                if curr_node.right is None:
                    curr_node.right = TreeNode(0, self.word2id, self.id2word, self.is_shallow,
                                                  parent=curr_node, out_dim=curr_node.out_dim,
                                                  name="r")
                if curr_node.left is None:
                    curr_node.left = TreeNode(0, self.word2id, self.id2word, self.is_shallow,
                                                 parent=curr_node, out_dim=curr_node.out_dim,
                                                 name="l")

                curr_node.right.parent = curr_node
                curr_node.left.parent = curr_node
                stack.append(curr_node.right)
                stack.append(curr_node.left)
                return 2
        return 0
