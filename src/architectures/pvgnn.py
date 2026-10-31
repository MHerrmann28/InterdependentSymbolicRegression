import torch as T
import torch.nn as nn
from src.architectures.pointencoder import TransformerPointEncoder
from src.architectures.graphencoder import SymRelationGNN
from src.architectures.nodeencoder import NodeEncoder, AdvancedNodeEncoder
from torch.nn import TransformerDecoderLayer, TransformerDecoder
from torch.nn.utils.rnn import pad_sequence


class PolicyHead(nn.Module):
    def __init__(self, hidden_dims, out_dims):
        super().__init__()
        self.fc_out = nn.Linear(hidden_dims, out_dims)

    def forward(self, backbone_features):
        logits = self.fc_out(backbone_features)
        return logits


class PVGNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        self.use_nesymres = cfg.use_nesymres
        self.alpha = cfg.lr
        self.w_d = cfg.weight_decay
        self.dropout_p = cfg.dropout
        self.hidden_dim = cfg.hidden_dim
        self.out_dim = cfg.out_dim

        if not self.use_nesymres:
            cfg.graph_transformer.hidden_dim = self.hidden_dim
            cfg.graph_transformer.dropout = self.dropout_p
            cfg.graph_transformer.out_dim = self.out_dim
            self.node_encoder = NodeEncoder(cfg.graph_transformer)
            self.sym_gnn = SymRelationGNN(cfg.graph_transformer)
            self.start_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.end_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.pad_sym = nn.Parameter(T.randn(1, self.hidden_dim))
        else:
            self.trg_pad_idx = 0
            self.tok_embedding = nn.Embedding(cfg.out_dim, self.hidden_dim)
            self.pos_embedding = nn.Embedding(cfg.max_expr_len, self.hidden_dim)
            self.dropout = nn.Dropout(self.dropout_p)

        cfg.set_transformer.hidden_dim = self.hidden_dim
        cfg.set_transformer.dropout = self.dropout_p
        cfg.set_transformer.device = 'cuda:0' if T.cuda.is_available() else 'cpu'
        cfg.decoder.in_dim = self.hidden_dim
        cfg.decoder.dropout = self.dropout_p

        self.point_encoder = TransformerPointEncoder(cfg.set_transformer)

        self.decoder_layer_policy = TransformerDecoderLayer(
            d_model=cfg.decoder.in_dim,
            nhead=cfg.decoder.n_heads,
            dim_feedforward=cfg.decoder.ff_dim,
            dropout=cfg.decoder.dropout
        )

        self.decoder_layer_value = TransformerDecoderLayer(
            d_model=cfg.decoder.in_dim,
            nhead=cfg.decoder.n_heads,
            dim_feedforward=cfg.decoder.ff_dim,
            dropout=cfg.decoder.dropout
        )

        self.decoder_policy = TransformerDecoder(self.decoder_layer_policy, cfg.decoder.n_layers)
        self.decoder_value = TransformerDecoder(self.decoder_layer_value, cfg.decoder.n_layers)

        self.policy_head = PolicyHead(self.hidden_dim, self.out_dim)
        self.value_head = nn.Linear(self.hidden_dim, 1)

        self.optimizer = T.optim.Adam(self.parameters(), lr=self.alpha, weight_decay=self.w_d)
        self.to(self.device)

    def build_padded_node_seq(self, enc_graph, data):
        B = data.batch_size
        counts = T.bincount(data.batch)
        graph_seqs = enc_graph.split(counts.tolist())
        start_emb = self.start_sym.expand(len(graph_seqs), 1, -1)

        padded_graph_seq = pad_sequence(graph_seqs, batch_first=True)
        max_len = padded_graph_seq.shape[1]
        node_mask = T.arange(max_len).to(self.device)[None, :] < counts[:, None]
        seq = T.cat([start_emb, padded_graph_seq], dim=1)

        mask = T.cat([
            T.ones(B, 1, dtype=T.bool, device=self.device),
            node_mask
        ], dim=1)

        first_pad_idx = (~mask).float().argmax(dim=1)
        no_pad = mask.all(dim=1)
        exclude_idx = T.arange(B, device=self.device)[~no_pad]

        end_emb = self.end_sym.expand(exclude_idx.size(0), -1)

        seq[exclude_idx, first_pad_idx[~no_pad]] = end_emb
        mask[exclude_idx, first_pad_idx[~no_pad]] = True

        pad_emb = self.pad_sym.expand(B, seq.size(1), -1)
        seq = T.where(mask.unsqueeze(-1), seq, pad_emb)

        mask2 = (T.triu(T.ones(max_len + 1, max_len + 1)) == 1).transpose(0, 1)

        return seq, ~mask.to(self.device), ~mask2.to(self.device)

    def make_trg_mask(self, trg):
        trg_pad_mask = (trg != self.trg_pad_idx)
        trg_pad_mask = (
            trg_pad_mask.masked_fill(trg_pad_mask == 0, float("-inf"))
                .masked_fill(trg_pad_mask == 1, float(0.0))
                .type_as(trg)
        ).bool()
        trg_len = trg.shape[1]
        mask = (T.triu(T.ones(trg_len, trg_len)) == 1).transpose(0, 1)
        mask = (
            mask.float()
                .masked_fill(mask == 0, float("-inf"))
                .masked_fill(mask == 1, float(0.0))
                .type_as(trg)
        ).bool()
        return trg_pad_mask, mask

    def forward(self, data, points, detach_value=False):
        # ---- Encode inputs ----
        if not self.use_nesymres:
            nodes = self.node_encoder(data)
            enc_graph = self.sym_gnn(nodes, data)
            enc_seq, mask1, mask2 = self.build_padded_node_seq(enc_graph, data)
        else:
            trg = data.long()
            mask1, mask2 = self.make_trg_mask(trg[:, :-1])
            pos = self.pos_embedding(T.arange(0, data.shape[1] - 1).unsqueeze(0).repeat(data.shape[0], 1).type_as(trg))
            te = self.tok_embedding(trg[:, :-1])
            enc_seq = self.dropout(te + pos)

        pooled_points = self.point_encoder(points)

        dec_policy = self.decoder_policy(tgt=enc_seq.permute(1, 0, 2),
                                         memory=pooled_points.permute(1, 0, 2),
                                         tgt_mask=mask2,
                                         tgt_key_padding_mask=mask1)

        if detach_value:
            dec_value = self.decoder_value(tgt=enc_seq.permute(1, 0, 2).detach(),
                                           memory=pooled_points.permute(1, 0, 2).detach(),
                                           tgt_mask=mask2.detach(),
                                           tgt_key_padding_mask=mask1.detach())
        else:
            dec_value = self.decoder_value(tgt=enc_seq.permute(1, 0, 2),
                                           memory=pooled_points.permute(1, 0, 2),
                                           tgt_mask=mask2,
                                           tgt_key_padding_mask=mask1)

        policy = self.policy_head(dec_policy)
        value = self.value_head(dec_value)

        return_dict = {
            "policy": policy,
            "value": value,
        }

        return return_dict


class PVGNND(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        self.use_nesymres = cfg.use_nesymres
        self.alpha = cfg.lr
        self.w_d = cfg.weight_decay
        self.dropout_p = cfg.dropout
        self.hidden_dim = cfg.hidden_dim
        self.out_dim = cfg.out_dim

        if not self.use_nesymres:
            cfg.graph_transformer.hidden_dim = self.hidden_dim
            cfg.graph_transformer.dropout = self.dropout_p
            cfg.graph_transformer.out_dim = self.out_dim
            self.node_encoder = AdvancedNodeEncoder(cfg.graph_transformer)
            self.sym_gnn = SymRelationGNN(cfg.graph_transformer)
            self.start_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.end_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.pad_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.end_ind_sym = nn.Parameter(T.randn(1, self.hidden_dim))
            self.end_dep_sym = nn.Parameter(T.randn(1, self.hidden_dim))
        else:
            self.trg_pad_idx = 0
            self.tok_embedding = nn.Embedding(cfg.out_dim, self.hidden_dim)
            self.pos_embedding = nn.Embedding(60, self.hidden_dim)

        self.dropout = nn.Dropout(self.dropout_p)

        cfg.set_transformer.hidden_dim = self.hidden_dim
        cfg.set_transformer.dropout = self.dropout_p
        cfg.set_transformer.device = 'cuda:0' if T.cuda.is_available() else 'cpu'
        cfg.decoder.in_dim = self.hidden_dim
        cfg.decoder.dropout = self.dropout_p

        self.point_encoder_ind = TransformerPointEncoder(cfg.set_transformer)
        self.point_encoder_dep = TransformerPointEncoder(cfg.set_transformer)

        self.decoder_layer_policy = TransformerDecoderLayer(
            d_model=cfg.decoder.in_dim,
            nhead=cfg.decoder.n_heads,
            dim_feedforward=cfg.decoder.ff_dim,
            dropout=cfg.decoder.dropout
        )

        self.decoder_layer_value = TransformerDecoderLayer(
            d_model=cfg.decoder.in_dim,
            nhead=cfg.decoder.n_heads,
            dim_feedforward=cfg.decoder.ff_dim,
            dropout=cfg.decoder.dropout
        )

        self.decoder_policy = TransformerDecoder(self.decoder_layer_policy, cfg.decoder.n_layers)
        self.decoder_value = TransformerDecoder(self.decoder_layer_value, cfg.decoder.n_layers)

        self.policy_head = PolicyHead(self.hidden_dim, self.out_dim)
        self.value_head = nn.Linear(self.hidden_dim, 1)

        self.node_segment_embedding = nn.Embedding(2, self.hidden_dim)
        self.point_cross_attn = CrossAttentionBlock(self.hidden_dim, 8)

        self.optimizer = T.optim.Adam(self.parameters(), lr=self.alpha, weight_decay=self.w_d)
        self.to(self.device)

    def build_padded_node_seq(self, enc_graph, data):
        B = data.batch_size
        counts = T.bincount(data.batch)

        seq_seg_emb = self.node_segment_embedding(data.segments)
        enc_graph = self.dropout(enc_graph + seq_seg_emb)

        graph_seqs = enc_graph.split(counts.tolist())
        start_emb = self.start_sym.expand(len(graph_seqs), 1, -1)

        padded_graph_seq = pad_sequence(graph_seqs, batch_first=True)
        max_len = padded_graph_seq.shape[1]
        node_mask = T.arange(max_len).to(self.device)[None, :] < counts[:, None]
        seq = T.cat([start_emb, padded_graph_seq], dim=1)

        mask = T.cat([
            T.ones(B, 1, dtype=T.bool, device=self.device),
            node_mask
        ], dim=1)

        first_pad_idx = (~mask).float().argmax(dim=1)
        no_pad = mask.all(dim=1)
        exclude_idx = T.arange(B, device=self.device)[~no_pad]

        end_emb = self.end_sym.expand(exclude_idx.size(0), -1)

        seq[exclude_idx, first_pad_idx[~no_pad]] = end_emb
        mask[exclude_idx, first_pad_idx[~no_pad]] = True

        pad_emb = self.pad_sym.expand(B, seq.size(1), -1)
        seq = T.where(mask.unsqueeze(-1), seq, pad_emb)

        mask2 = (T.triu(T.ones(max_len + 1, max_len + 1)) == 1).transpose(0, 1)

        return seq, ~mask.to(self.device), ~mask2.to(self.device)

    def make_trg_mask(self, trg):
        trg_pad_mask = (trg != self.trg_pad_idx)
        trg_pad_mask = (
            trg_pad_mask.masked_fill(trg_pad_mask == 0, float("-inf"))
                .masked_fill(trg_pad_mask == 1, float(0.0))
                .type_as(trg)
        ).bool()
        trg_len = trg.shape[1]
        mask = (T.triu(T.ones(trg_len, trg_len)) == 1).transpose(0, 1)
        mask = (
            mask.float()
                .masked_fill(mask == 0, float("-inf"))
                .masked_fill(mask == 1, float(0.0))
                .type_as(trg)
        ).bool()
        return trg_pad_mask, mask

    def forward(self, data, points_ind, points_dep, detach_value=False):
        # ---- Encode inputs ----
        if not self.use_nesymres:
            nodes = self.node_encoder(data)
            enc_graph = self.sym_gnn(nodes, data)
            enc_seq, mask1, mask2 = self.build_padded_node_seq(enc_graph, data)
        else:
            trg = data.long()
            mask1, mask2 = self.make_trg_mask(trg[:, :-1])
            pos = self.pos_embedding(T.arange(0, data.shape[1] - 1).unsqueeze(0).repeat(data.shape[0], 1).type_as(trg))
            te = self.tok_embedding(trg[:, :-1])
            enc_seq = self.dropout(te + pos)

        pooled_points_ind = self.point_encoder_ind(points_ind)
        pooled_points_dep = self.point_encoder_dep(points_dep)
        pooled_points_dep = self.point_cross_attn(pooled_points_dep, pooled_points_ind, pooled_points_ind)
        pooled_points = T.cat([pooled_points_ind, pooled_points_dep], dim=1)

        dec_policy = self.decoder_policy(tgt=enc_seq.permute(1, 0, 2),
                                         memory=pooled_points.permute(1, 0, 2),
                                         tgt_mask=mask2,
                                         tgt_key_padding_mask=mask1)

        if detach_value:
            dec_value = self.decoder_value(tgt=enc_seq.permute(1, 0, 2).detach(),
                                           memory=pooled_points.permute(1, 0, 2).detach(),
                                           tgt_mask=mask2.detach(),
                                           tgt_key_padding_mask=mask1.detach())
        else:
            dec_value = self.decoder_value(tgt=enc_seq.permute(1, 0, 2),
                                           memory=pooled_points.permute(1, 0, 2),
                                           tgt_mask=mask2,
                                           tgt_key_padding_mask=mask1)

        policy = self.policy_head(dec_policy)
        value = self.value_head(dec_value)

        return_dict = {
            "policy": policy,
            "value": value,
        }

        return return_dict


class CrossAttentionBlock(nn.Module):
    def __init__(self, d, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, q, k, v, key_padding_mask=None):
        attn_out, _ = self.attn(q, k, v, key_padding_mask=key_padding_mask)
        return self.norm(q + attn_out)
