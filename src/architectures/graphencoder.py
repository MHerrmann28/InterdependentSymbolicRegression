import torch as T
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, TransformerConv, GraphNorm, GINConv, RGCNConv
from torch_geometric.typing import (
    Adj,
    torch_sparse,
)

def masked_edge_index(edge_index: Adj, edge_mask: T.Tensor) -> Adj:
    if isinstance(edge_index, T.Tensor):
        return edge_index[:, edge_mask]
    return torch_sparse.masked_select_nnz(edge_index, edge_mask, layout='coo')


class SymTransformerGNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.max_layers = cfg.n_layers
        self.n_heads = cfg.n_heads
        self.emb_dim = 4 * cfg.emb_dim
        self.hidden_dim = cfg.hidden_dim
        self.dropout_p = cfg.dropout

        self.convs = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.fcs = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.norms2 = nn.ModuleList()

        in_dim = self.emb_dim
        for i in range(self.max_layers):
            conv = TransformerConv(in_dim, self.hidden_dim, heads=self.n_heads, concat=True, dropout=self.dropout_p)
            self.convs.append(conv)
            self.norms1.append(nn.LayerNorm(self.n_heads * self.hidden_dim))
            self.fcs.append(nn.Linear(self.n_heads * self.hidden_dim, self.n_heads * self.hidden_dim))
            self.dropouts.append(nn.Dropout(self.dropout_p))
            self.norms2.append(nn.LayerNorm(self.n_heads * self.hidden_dim))
            in_dim = self.n_heads * self.hidden_dim

        self.final_conv = TransformerConv(in_dim, self.hidden_dim, heads=1, concat=False, dropout=self.dropout_p)
        self.final_norm1 = nn.LayerNorm(self.hidden_dim)
        self.final_fc = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.final_dropout = nn.Dropout(self.dropout_p)
        self.final_norm2 = nn.LayerNorm(self.hidden_dim)

    def forward(self, nodes, data, return_attn=False):
        x = nodes
        all_attn_weights = {} if return_attn else None

        for i, conv in enumerate(self.convs):
            x_in = x
            if return_attn:
                x, attn = conv(x_in, data.edge_index, return_attention_weights=True)
                all_attn_weights[f'attn{i + 1}'] = attn
            else:
                x = conv(x_in, data.edge_index)

            if x_in.shape == x.shape:
                x = x + x_in
            x = self.norms1[i](x)
            x = x + F.relu(self.fcs[i](x))
            x = self.dropouts[i](x)
            x = self.norms2[i](x)

        x_in = x
        if return_attn:
            x, attn = self.final_conv(x_in, data.edge_index, return_attention_weights=True)
            all_attn_weights['attn_final'] = attn
        else:
            x = self.final_conv(x_in, data.edge_index)

        if x_in.shape == x.shape:
            x = x + x_in
        x = self.final_norm1(x)
        x = x + F.relu(self.final_fc(x))
        x = self.final_dropout(x)
        x = self.final_norm2(x)

        if return_attn:
            return x, all_attn_weights
        return x


class SymRelationGNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.max_layers = cfg.n_layers
        self.emb_dim = 4 * cfg.emb_dim
        self.hidden_dim = cfg.hidden_dim
        self.dropout_p = cfg.dropout
        self.num_relations = cfg.num_relations

        self.convs = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.fcs = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.norms2 = nn.ModuleList()

        in_dim = self.emb_dim
        for i in range(self.max_layers):
            conv = RGCNConv(in_dim, self.hidden_dim, num_relations=self.num_relations)
            self.convs.append(conv)
            self.norms1.append(nn.LayerNorm(self.hidden_dim))
            self.fcs.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.dropouts.append(nn.Dropout(self.dropout_p))
            self.norms2.append(nn.LayerNorm(self.hidden_dim))
            in_dim = self.hidden_dim

        self.final_conv = RGCNConv(in_dim, self.hidden_dim, num_relations=self.num_relations)
        self.final_norm1 = nn.LayerNorm(self.hidden_dim)
        self.final_fc = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.final_dropout = nn.Dropout(self.dropout_p)
        self.final_norm2 = nn.LayerNorm(self.hidden_dim)

    def forward(self, nodes, data):
        #xs = []
        x = nodes
        #max_edge_time = data.edge_time.max()

        #for j in range(max_edge_time + 1):
        #    edge_mask = data.edge_time <= j
        #    edge_index = data.edge_index[:, edge_mask]
        #    edge_type = data.edge_type[edge_mask]
        #    x_j = x

        for i, conv in enumerate(self.convs):
            x_in = x
            x = conv(x_in, data.edge_index, data.edge_type)

            if x_in.shape == x.shape:
                x = x + x_in
            x = self.norms1[i](x)
            x = x + F.relu(self.fcs[i](x))
            x = self.dropouts[i](x)
            x = self.norms2[i](x)

        x_in = x
        x = self.final_conv(x_in, data.edge_index, data.edge_type)

        if x_in.shape == x.shape:
            x = x + x_in
        x = self.final_norm1(x)
        x = x + F.relu(self.final_fc(x))
        x = self.final_dropout(x)
        x = self.final_norm2(x)

        return x
        #xs.append(x_j)

        #return T.stack(xs, dim=1)


class SymGinGNN(nn.Module):
    def __init__(self, emb_dim, hidden_dims, max_layers=5, dropout_p=0.05):
        super().__init__()

        self.max_layers = max_layers
        self.dropout_p = dropout_p

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        in_dim = emb_dim
        for i in range(max_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dims),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dims, hidden_dims),
                nn.ReLU(),
                nn.Dropout(dropout_p)
            )
            conv = GINConv(mlp)
            self.convs.append(conv)
            self.norms.append(GraphNorm(hidden_dims))
            in_dim = hidden_dims

        self.final_norm = GraphNorm(hidden_dims)
        self.graph_norm = nn.LayerNorm((max_layers + 1) * hidden_dims)

        self.proj = nn.Sequential(
            nn.Linear((max_layers + 1) * hidden_dims, hidden_dims),
            nn.ReLU(),
            nn.Dropout(dropout_p)
        )

        self.output_norm = nn.LayerNorm(hidden_dims)

    def forward(self, nodes, data, global_feature):
        x = nodes
        layer_outputs = []

        for i in range(self.max_layers):
            x_in = x
            x = self.convs[i](x_in, data.edge_index)
            x = self.norms[i](x, batch=data.batch)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_p, training=self.training)

            if x_in.shape == x.shape:
                x = x + x_in

            layer_outputs.append(global_mean_pool(x, data.batch))

        x = self.final_norm(x, batch=data.batch)
        g_final = global_mean_pool(x, data.batch)
        layer_outputs.append(g_final)

        g = T.cat(layer_outputs, dim=-1)
        g = self.graph_norm(g)
        g = F.relu(self.proj(g))
        g = self.output_norm(g)

        return g