import torch as T
from torch import nn


class NodeEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.emb_dim = cfg.emb_dim
        self.emb_arity_dim = cfg.emb_arity_dim
        self.out_dim = cfg.out_dim
        self.max_depth = cfg.max_depth
        self.max_breadth = 2**self.max_depth
        self.dropout_p = cfg.dropout

        self.op_embedding = nn.Embedding(self.out_dim + 1, self.emb_dim)
        self.arity_embedding = nn.Embedding(4, self.emb_arity_dim)
        self.depth_embedding = nn.Embedding(self.max_depth + 1, self.emb_dim)
        self.breadth_embedding = nn.Embedding(self.max_breadth + 1, self.emb_dim)
        self.sibling_breadth_embedding = nn.Embedding(3, self.emb_dim)

        in_proj_dim = 4 * self.emb_dim + self.emb_arity_dim

        self.cat_proj = nn.Sequential(
            nn.Linear(in_proj_dim, self.emb_dim * 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.emb_dim * 4, self.emb_dim * 4),
            nn.ReLU(),
            nn.LayerNorm(self.emb_dim * 4),
            nn.Dropout(self.dropout_p)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Encode graph
        op = x[:, 0]
        arity = x[:, 1]
        depth = x[:, 2]
        breadth = x[:, 3]
        sibling_breadth = x[:, 4]

        op_emb = self.op_embedding(op.to(T.long))
        arity_emb = self.arity_embedding(arity.to(T.long))
        depth_emb = self.depth_embedding(depth.to(T.long).clamp(min=0))
        breadth_emb = self.breadth_embedding(breadth.to(T.long).clamp(min=0))
        sibling_emb = self.sibling_breadth_embedding(sibling_breadth.to(T.long).clamp(min=0))
        cat_emb = T.cat([op_emb, arity_emb, depth_emb, breadth_emb, sibling_emb], dim=1)
        cat_emb = self.cat_proj(cat_emb)

        return cat_emb


class AdvancedNodeEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.emb_dim = cfg.emb_dim
        self.emb_arity_dim = cfg.emb_arity_dim
        self.out_dim = cfg.out_dim
        self.max_depth = cfg.max_depth
        self.max_breadth = 2**self.max_depth
        self.dropout_p = cfg.dropout

        self.op_embedding = nn.Embedding(self.out_dim + 1, self.emb_dim)
        self.arity_embedding = nn.Embedding(4, self.emb_arity_dim)
        self.depth_embedding = nn.Embedding(self.max_depth + 1, self.emb_dim)
        self.breadth_embedding = nn.Embedding(self.max_breadth + 1, self.emb_dim)
        self.sibling_breadth_embedding = nn.Embedding(3, self.emb_dim)
        self.graph_affiliation_embedding = nn.Embedding(2, self.emb_dim)

        in_proj_dim = 5 * self.emb_dim + self.emb_arity_dim

        self.cat_proj = nn.Sequential(
            nn.Linear(in_proj_dim, self.emb_dim * 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.emb_dim * 4, self.emb_dim * 4),
            nn.ReLU(),
            nn.LayerNorm(self.emb_dim * 4),
            nn.Dropout(self.dropout_p)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Encode graph
        op = x[:, 0]
        arity = x[:, 1]
        depth = x[:, 2]
        breadth = x[:, 3]
        sibling_breadth = x[:, 4]
        graph_affiliation = x[:, 5]

        op_emb = self.op_embedding(op.to(T.long))
        arity_emb = self.arity_embedding(arity.to(T.long))
        depth_emb = self.depth_embedding(depth.to(T.long).clamp(min=0))
        breadth_emb = self.breadth_embedding(breadth.to(T.long).clamp(min=0))
        sibling_emb = self.sibling_breadth_embedding(sibling_breadth.to(T.long).clamp(min=0))
        affiliation_emb = self.graph_affiliation_embedding(graph_affiliation.to(T.long).clamp(min=0))
        cat_emb = T.cat([op_emb, arity_emb, depth_emb, breadth_emb, sibling_emb, affiliation_emb], dim=1)
        cat_emb = self.cat_proj(cat_emb)

        return cat_emb