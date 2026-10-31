from Utils.graph import MCTSGraphDynamic


def preorder(node, out, type='token', name='', only_set=False, only_fixed=False):
    if isinstance(out, list):
        if only_set:
            if node.is_set:
                if type == 'token':
                    out.append(node.token)
                elif type == 'value':
                    out.append(node.value)
                else:
                    out.append(node)
        elif only_fixed:
            if node.fixed_value:
                if type == 'token':
                    out.append(node.token)
                elif type == 'value':
                    out.append(node.value)
                else:
                    out.append(node)
        else:
            if type == 'token':
                out.append(node.token)
            elif type == 'value':
                out.append(node.value)
            else:
                out.append(node)
        if node.left is not None:
            preorder(node.left, out, only_set=only_set, only_fixed=only_fixed)
        if node.right is not None:
            preorder(node.right, out, only_set=only_set, only_fixed=only_fixed)
    elif isinstance(out, MCTSGraphDynamic):
        if node.parent is not None:
            node.name = f"{node.parent.name}_{name}"
        else:
            node.name = name

        out.add_node(node)
        out.update_node(node)
        if node.left is not None:
            preorder(node.left, out, name='l', only_set=only_set, only_fixed=only_fixed)
        if node.right is not None:
            preorder(node.right, out, name='r', only_set=only_set, only_fixed=only_fixed)
