import torch as T
from torch import nn
import torch.nn.functional as F
import math


class PointEncoder(nn.Module):
    def __init__(self, hidden_dims):
        super().__init__()

        self.phi = nn.Sequential(
            nn.Linear(2, hidden_dims),
            nn.ReLU(),
            nn.Linear(hidden_dims, hidden_dims)
        )

        self.phi_norm = nn.LayerNorm(hidden_dims)

    def forward(self, points, masks):
        B, N, _ = points.shape
        points_flat = points.view(B * N, 2)
        enc_points = self.phi(points_flat).view(B, N, -1)
        masks = masks.unsqueeze(-1)
        enc = enc_points * masks
        pooled_points = enc.sum(dim=1) / masks.sum(dim=1).clamp(min=1e-8)
        pooled_points = self.phi_norm(pooled_points)

        return pooled_points


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, dim_q, dim_k, dim_v, num_heads=2):
        super().__init__()
        self.dim_v = dim_v
        self.num_heads = num_heads

        self.fc_q = nn.Linear(dim_q, dim_v)
        self.fc_v = nn.Linear(dim_k, dim_v)
        self.fc_k = nn.Linear(dim_k, dim_v)
        self.fc_out = nn.Linear(dim_v, dim_v)
        self.norm1 = nn.LayerNorm(dim_v)
        self.norm2 = nn.LayerNorm(dim_v)

    def forward(self, x, y):
        q = self.fc_q(x)
        k = self.fc_k(y)
        v = self.fc_v(y)

        #attn_out, _ = self.attn(q, k, v)
        dim_split = self.dim_v // self.num_heads
        q_ = T.cat(q.split(dim_split, 2), 0)
        k_ = T.cat(k.split(dim_split, 2), 0)
        v_ = T.cat(v.split(dim_split, 2), 0)

        a = T.softmax(q_.bmm(k_.transpose(1, 2)) / math.sqrt(dim_split), 2)
        o = T.cat((q_ + a.bmm(v_)).split(q.size(0), 0), 2)

        o = self.norm1(q + o)
        o = o + F.relu(self.fc_out(o))
        o = self.norm2(o)
        return o


class SetAttentionBlock(nn.Module):
    """Self-attention layer for sets (SAB)"""
    def __init__(self, dim_input, dim_output, num_heads=2):
        super().__init__()
        self.mab = MultiHeadAttentionBlock(dim_input, dim_input, dim_output, num_heads)

    def forward(self, x):
        return self.mab(x, x)


class PoolingByMultiheadAttention(nn.Module):
    """Pooling via Multihead Attention (PMA)"""
    def __init__(self, dim_input, num_seeds=2, num_heads=2):
        super().__init__()
        self.seed_vectors = nn.Parameter(T.Tensor(1, num_seeds, dim_input))
        nn.init.xavier_uniform_(self.seed_vectors)
        self.mab = MultiHeadAttentionBlock(dim_input, dim_input, dim_input, num_heads)

    def forward(self, x):
        # Expand seed vectors across batch
        batch_size = x.size(0)
        seeds = self.seed_vectors.repeat(batch_size, 1, 1)
        return self.mab(seeds, x)


class InducedSetAttentionBlock(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, num_induced):
        super().__init__()
        self.induced_points = nn.Parameter(T.Tensor(1, num_induced, dim_out))
        nn.init.xavier_uniform_(self.induced_points)
        self.mab0 = MultiHeadAttentionBlock(dim_out, dim_in, dim_out, num_heads)
        self.mab1 = MultiHeadAttentionBlock(dim_in, dim_out, dim_out, num_heads)

    def forward(self, x):
        h = self.mab0(self.induced_points.repeat(x.size(0), 1, 1), x)
        return self.mab1(x, h)


class TransformerPointEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.bit16 = cfg.bit16
        self.norm = cfg.norm
        self.linear = cfg.linear
        self.normalize = cfg.normalize
        self.n_layers = cfg.n_layers
        self.dim_in = cfg.in_dim
        self.hidden_dim = cfg.hidden_dim
        self.n_heads = cfg.n_heads
        self.n_features = cfg.n_features
        self.n_induced_points = cfg.n_induced_points

        if self.bit16 == self.linear:
            print("Bit16 & linear not allowed together!")
            return

        if self.linear:
            self.in_proj = nn.Linear(self.dim_in, 16 * self.dim_in)

        layers = []
        layers.append(InducedSetAttentionBlock(16 * self.dim_in, self.hidden_dim, self.n_heads, self.n_induced_points))
        for i in range(self.n_layers):
            layers.append(InducedSetAttentionBlock(self.hidden_dim, self.hidden_dim, self.n_heads, self.n_induced_points))
        self.sabs = nn.ModuleList(layers)
        self.pma = PoolingByMultiheadAttention(self.hidden_dim, num_seeds=self.n_features, num_heads=self.n_heads)

        self.device = T.device(cfg.device)

    def forward(self, x):
        """
        x: (batch_size, n_points, dim_input)
        returns: (batch_size, pooling_seeds * dim_hidden)
        """
        x = x.permute(0, 2, 1)
        h = x
        if self.bit16:
            h = self.float2bit(x)
            h = h.view(h.shape[0], h.shape[1], -1)

            if self.norm:
                h = (h - 0.5) * 2

        if self.linear:
            if self.normalize:
                means = x[:, :, -1].mean(axis=1).reshape(-1, 1)
                std = x[:, :, -1].std(axis=1).reshape(-1, 1)
                std[std == 0] = 1
                x[:, :, -1] = (x[:, :, -1] - means) / std
            h = self.in_proj(x)

        for sab in self.sabs:
            h = sab(h)

        pooled = self.pma(h)
        return pooled

    def float2bit(self, f, num_e_bits=5, num_m_bits=10, bias=127.0, dtype=T.float32):
        ## SIGN BIT
        s = (T.sign(f + 0.001) * -1 + 1) * 0.5  # Swap plus and minus => 0 is plus and 1 is minus
        s = s.unsqueeze(-1)
        f1 = T.abs(f)
        ## EXPONENT BIT
        e_scientific = T.floor(T.log2(f1))
        e_scientific[e_scientific == float("-inf")] = -(2 ** (num_e_bits - 1) - 1)
        e_decimal = e_scientific + (2 ** (num_e_bits - 1) - 1)
        e = self.integer2bit(e_decimal, num_bits=num_e_bits)
        ## MANTISSA
        f2 = f1 / 2 ** (e_scientific)
        m2 = self.remainder2bit(f2 % 1, num_bits=bias)  # pyright: ignore
        fin_m = m2[:, :, :, :num_m_bits]  # [:,:,:,8:num_m_bits+8]
        return T.cat([s, e, fin_m], dim=-1).type(dtype)

    def remainder2bit(self, remainder, num_bits=127):
        dtype = remainder.type()
        exponent_bits = T.arange(num_bits, device=self.device).type(dtype)
        exponent_bits = exponent_bits.repeat(remainder.shape + (1,))
        out = (remainder.unsqueeze(-1) * 2 ** exponent_bits) % 1
        return T.floor(2 * out)

    def integer2bit(self, integer, num_bits=8):
        dtype = integer.type()
        exponent_bits = -T.arange(-(num_bits - 1), 1, device=self.device).type(dtype)
        exponent_bits = exponent_bits.repeat(integer.shape + (1,))
        out = integer.unsqueeze(-1) / 2 ** exponent_bits
        return (out - (out % 1)) % 2