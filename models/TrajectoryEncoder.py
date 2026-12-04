import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import GAT


class MultiFrequencyCyclicEncoding(nn.Module):
    """
    Multi-frequency cyclic sine/cosine encoding used by STRoPE.

    Paper Sec. 3.2, Eq. (8): a scalar coordinate is mapped to a normalized
    angular variable and expanded with multi-frequency sine/cosine bases using
    a fixed frequency set.
    """

    def __init__(self, dim, min_val, max_val, center=True):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.center = center
        freqs = self._generate_frequencies(dim)
        self.register_buffer("freqs", freqs, persistent=False)

    def to_circular_angle(self, x):
        """
        Map scalar coordinates to angular variables.

        Args:
            x: input tensor.
        Returns:
            A tensor in [-pi, pi) when center=True, otherwise in [0, 2pi).
        """
        period = self.max_val - self.min_val
        theta = 2 * math.pi * (x - self.min_val) / period
        if self.center:
            theta = theta - math.pi
        return theta

    @staticmethod
    def _generate_frequencies(embed_dim: int, eps: float = 1e-4):
        """
        Generate the implementation's fixed frequency set for sine/cosine bases.

        Args:
            embed_dim: final embedding dimension; it must be even because each
                frequency contributes one sine and one cosine channel.
            eps: implementation cutoff used to bound the generated frequencies.
        Returns:
            freqs: Tensor of shape [embed_dim // 2]
        """
        assert embed_dim % 2 == 0, "Multi-frequency cyclic encoding requires embed_dim % 2 == 0"

        target = embed_dim // 2
        freqs = []

        # Skip bases whose integer powers were already covered by previous bases.
        used = set()

        lam = 1
        while len(freqs) < target:
            lam += 1
            if lam in used:
                continue

            # Mark powers of this base as covered.
            p = lam
            while p <= target * 10:  # upper bound is loose but safe
                used.add(p)
                p *= lam

            # Bound the number of powers generated for this base.
            max_i = math.ceil(-math.log(eps / (2 * math.pi), lam))

            for i in range(1, max_i + 1):
                freqs.append(lam ** i)
                if len(freqs) >= target:
                    break

        return torch.tensor(freqs)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        x = self.to_circular_angle(pos)
        x = x.unsqueeze(-1) * self.freqs
        enc = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return enc


class MLPFuseBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, norm=True):
        super().__init__()
        self.fuse_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.norm = nn.LayerNorm(output_dim) if norm else nn.Identity()

    def forward(self, x: torch.Tensor):
        return self.norm(self.fuse_mlp(x))


class STRoPE(nn.Module):
    """
    Spatio-Temporal Rotary Position Encoding.

    Paper Sec. 3.2, Eq. (8)-(11): road-midpoint longitude, road-midpoint
    latitude, and time of day are first encoded by multi-frequency sine/cosine
    bases, concatenated into a spatio-temporal position embedding, projected to
    rotary angles, and applied to query/key vectors.
    """

    def __init__(self, head_dim, pos_dim=3, cycle_dim=64):
        super().__init__()
        self.head_dim = head_dim
        self.W_theta = nn.Linear(pos_dim * cycle_dim, head_dim // 2, bias=False)
        # Xavier initialization with small gain, controlling initial theta range
        nn.init.xavier_uniform_(self.W_theta.weight, gain=0.1)
        self.lon_cycle_encoder = MultiFrequencyCyclicEncoding(cycle_dim, -180.0, 180.0)
        self.lat_cycle_encoder = MultiFrequencyCyclicEncoding(cycle_dim, -180.0, 180.0)
        self.time_cycle_encoder = MultiFrequencyCyclicEncoding(cycle_dim, 0.0, 86400.0)

    def _preprocess_pos(self, pos: torch.Tensor):
        """
        pos: (B, L, pos_dim) [road_midpoint_lon, road_midpoint_lat, time_of_day_seconds]
        """
        lon_emb = self.lon_cycle_encoder(pos[..., 0])
        lat_emb = self.lat_cycle_encoder(pos[..., 1])
        time_emb = self.time_cycle_encoder(pos[..., 2])
        return torch.cat([lon_emb, lat_emb, time_emb], dim=-1)  # (B, L, 3d)

    def forward(self, x: torch.Tensor, pos: torch.Tensor):
        """
        x: (B, h, L, dh)
        pos: (B, L, pos_dim)
        """
        # Paper Eq. (8)-(9): encode road midpoint coordinates and time of day
        # with multi-frequency sine/cosine bases, then project to rotary angles.
        pos_emb = self._preprocess_pos(pos)  # (B, L, 3 * cycle_dim)
        theta = self.W_theta(pos_emb).unsqueeze(1)  # (B, 1, L, dh/2); shared by all heads.

        # Paper Eq. (10): apply the 2D rotary matrix to every even/odd channel pair.
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        x1, x2 = x[..., 0::2], x[..., 1::2]  # (B, h, L, dh/2)
        x_rot = torch.empty_like(x)
        x_rot[..., 0::2] = x1 * cos_t - x2 * sin_t
        x_rot[..., 1::2] = x1 * sin_t + x2 * cos_t
        return x_rot


class STRoPETransformerBlock(nn.Module):
    def __init__(self, d_model, nhead=4, d_ff=256, dropout=0.1):
        super(STRoPETransformerBlock, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead

        # Projection layers for Q, K, V
        self.linear_q = nn.Linear(d_model, d_model, bias=False)
        self.linear_k = nn.Linear(d_model, d_model, bias=False)
        self.linear_v = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model, bias=False)

        # Spatio-Temporal RoPE
        self.stRoPE = STRoPE(self.d_head)

        # Post-norm layers (since inputs are pre-normalized externally)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, q_pos=None, k_pos=None, key_padding_mask=None, causal=True):
        B, Lq, _ = q.shape  # (B, Lq, d_model)
        Lk = k.size(1)
        h, dh = self.nhead, self.d_head

        # Project Q, K, V
        q_proj = self.linear_q(q)  # (B, Lq, d)
        k_proj = self.linear_k(k)  # (B, Lk, d)
        v_proj = self.linear_v(v)  # (B, Lk, d)

        # Split into heads: (B, h, T, dh)
        q_proj = q_proj.view(B, Lq, h, dh).transpose(1, 2)  # (B, h, Lq, dh)
        k_proj = k_proj.view(B, Lk, h, dh).transpose(1, 2)  # (B, h, Lk, dh)
        v_proj = v_proj.view(B, Lk, h, dh).transpose(1, 2)  # (B, h, Lk, dh)

        # Paper Sec. 3.2, Eq. (10)-(11): rotate queries and keys so attention
        # depends on relative spatio-temporal offsets, not absolute city positions.
        q_proj = self.stRoPE(q_proj, q_pos)
        k_proj = self.stRoPE(k_proj, k_pos)

        # Compute attention scores
        attn_scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(dh)  # (B, h, Lq, Lk)

        if causal:
            # Create causal mask: (1, 1, Lq, Lk), True for positions to mask (future)
            causal_mask = torch.triu(torch.ones(1, 1, Lq, Lk, dtype=torch.bool, device=q.device), diagonal=1)
            # Apply causal mask: set future positions to -inf
            attn_scores.masked_fill_(causal_mask, float('-inf'))

        # Apply padding mask key_padding_mask: (B, Lk), True for padding positions (invalid)
        if key_padding_mask is not None:
            # Expand to (B, 1, 1, Lk) for broadcasting to attn_scores (B, h, Lq, Lk)
            key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            # Apply padding mask: set padding keys to -inf
            attn_scores.masked_fill_(key_padding_mask, float('-inf'))

        # Softmax and dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # Weighted sum
        attn_output = torch.matmul(attn_probs, v_proj)  # (B, h, Lq, dh)

        # Concat heads and project out
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, Lq, self.d_model)  # (B, Lq, d)
        attn_output = self.linear_out(attn_output)  # (B, Lq, d)
        q = self.norm1(q + attn_output)  # Residual connection (add to original seq) & Post-norm

        # FFN with residual & Post-norm
        ffn_output = self.ffn(q)
        q = self.norm2(q + self.dropout(ffn_output))
        return q


class AutoregressiveTrajectoryEncoder(nn.Module):
    """
    Shared autoregressive encoder used by UniRoute's generator.

    Paper Sec. 3.2, Eq. (5)-(7): the trajectory is converted to the
    destination-prefixed sequence <D, O, r_2, ..., r_L> and processed by stacked
    decoder-only Transformer blocks. The causal mask ensures each hidden state
    depends only on the destination condition and previous trajectory tokens.
    """

    def __init__(self, hidden_size, num_layers=2, nhead=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            STRoPETransformerBlock(
                hidden_size,
                nhead=nhead,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, st_pos, extended_mask):
        """
        x: [B, T, hidden]
        st_pos: [B, T, pos_dim]
        extended_mask: boolean mask (True = valid, False = pad)
        """
        key_padding_mask = ~extended_mask

        for layer in self.layers:
            x = layer(
                x, x, x,
                st_pos, st_pos,
                key_padding_mask=key_padding_mask,
                causal=True
            )
        return x


class RoadHGNNLayer(nn.Module):
    """
    One HGNN-style message-passing layer for the tokenizer hypergraph branch.

    Paper Sec. 3.1, Eq. (2), and Appendix B.3: the universal road tokenizer
    builds a topology view with GNN_topo and a higher-order relation view with
    HGNN_hyper. This layer implements the HGNN_hyper propagation over road
    hyperedges H^c.

    The incidence tensor hyperedge_index stores memberships H(v, e)=1 as
    [road_node_id, hyperedge_id]. Each layer performs the common two-step propagation:
    1) v -> e: aggregate all road nodes inside each hyperedge.
    2) e -> v: send the hyperedge representation back to its member road nodes.

    This is equivalent to DeepHypergraph's hg.v2v(..., aggr="mean") / HGNN+ flow, but it stays in
    plain tensors so city-level static caches can be switched cheaply during transfer training.
    """

    def __init__(self, hidden_size, num_hyperedge_types, dropout=0.1):
        super().__init__()
        self.node_to_edge = nn.Linear(hidden_size, hidden_size, bias=False)
        self.edge_to_node = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hyperedge_type_emb = nn.Embedding(num_hyperedge_types, hidden_size)
        self.out_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hyperedge_index, hyperedge_type, hyperedge_weight):
        # node_idx[k] is a road id, edge_idx[k] is the hyperedge it belongs to.
        node_idx = hyperedge_index[0]
        edge_idx = hyperedge_index[1]
        num_nodes = x.size(0)  # [N]
        num_edges = hyperedge_type.size(0)

        # v -> e: mean-pool projected member road embeddings into every hyperedge.
        edge_x = x.new_zeros((num_edges, x.size(-1)))  # Create a zero tensor with the same device and dtype.
        edge_x.index_add_(0, edge_idx,
                          self.node_to_edge(x)[node_idx])  # Accumulate projected node messages into hyperedges.
        edge_deg = x.new_zeros(num_edges)
        edge_deg.index_add_(0, edge_idx, torch.ones_like(edge_idx, dtype=x.dtype))  # Count nodes per hyperedge.
        edge_x = edge_x / edge_deg.clamp(min=1.0).unsqueeze(-1)  # Mean-pool hyperedge messages by degree.

        # Hyperedge type injects relation semantics; size weight damps very large hyperedges.
        edge_x = edge_x + self.hyperedge_type_emb(hyperedge_type)  # Add hyperedge-type relation semantics.
        edge_x = edge_x * hyperedge_weight.unsqueeze(-1)  # Apply size weights to damp very large hyperedges.
        edge_x = self.dropout(edge_x)

        # e -> v: mean-pool incident hyperedge messages back to each road node.
        node_x = x.new_zeros((num_nodes, x.size(-1)))
        node_x.index_add_(0, node_idx, self.edge_to_node(edge_x)[
            edge_idx])  # Accumulate projected hyperedge messages into incident nodes.
        node_deg = x.new_zeros(num_nodes)
        node_deg.index_add_(0, node_idx,
                            torch.ones_like(node_idx, dtype=x.dtype))  # Count incident hyperedges per node.
        node_x = node_x / node_deg.clamp(min=1.0).unsqueeze(-1)  # Mean-pool node messages by degree.
        return self.out_norm(self.dropout(F.gelu(node_x)))  # no residual; output is pure hypergraph message


class RoadHGNNEncoder(nn.Module):
    def __init__(self, hidden_size, num_hyperedge_types, num_layers=1, dropout=0.1):
        super().__init__()
        if num_layers < 0:
            raise ValueError("--hyper_layers must be non-negative.")
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            RoadHGNNLayer(hidden_size, num_hyperedge_types, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, hyperedge_index, hyperedge_type, hyperedge_weight):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, hyperedge_index, hyperedge_type, hyperedge_weight)
        return h


class TrajectoryEncoder(nn.Module):
    def __init__(self, configs, static_info):
        super().__init__()
        self.logger = configs.logger
        self.hidden_size = configs.traj_emb_dim
        self.embed_dim = configs.attr_dim
        # 1. Road-network static information.
        (_, _, discrete_feat, discrete_feat_max, continuous_feat, _, _, _, _, _, _, _,
         _, _, _, hyperedge_type_max, _) = static_info

        # Paper Sec. 3.1, Eq. (1): MLP_attr(F_r^c) maps raw discrete and
        # continuous road features to the attribute representation a_r^c.
        self.attr_discrete_embeddings = nn.ModuleList([
            nn.Embedding(int(m) + 1, self.embed_dim) for m in discrete_feat_max
        ])
        self.attr_continuous_projections = nn.ModuleList([
            nn.Linear(1, self.embed_dim) for _ in range(continuous_feat.shape[1])
        ])
        self.mlp_attr = MLPFuseBlock(self.embed_dim * (discrete_feat.shape[1] + continuous_feat.shape[1]),
                                     self.hidden_size * 2, self.hidden_size, True)
        # Paper Sec. 3.1, Eq. (2): GNN_topo(A_tilde^{c,topo}, E^c).
        self.gnn_topo = GAT(
            in_channels=self.hidden_size, hidden_channels=self.hidden_size, out_channels=self.hidden_size,
            num_layers=configs.gat_layers, v2=True, edge_dim=4,  # Edge features: weight(1) + angle(3).
            dropout=configs.gnn_dropout, heads=configs.gat_heads, act='gelu', norm='LayerNorm')
        self.gnn_topo_norm = nn.LayerNorm(self.hidden_size)
        # Paper Sec. 3.1, Eq. (2): HGNN_hyper(A_tilde^{c,hyper}, H^c).
        self.hgnn_hyper = RoadHGNNEncoder(
            self.hidden_size,
            num_hyperedge_types=int(hyperedge_type_max) + 1,
            num_layers=configs.hyper_layers,
            dropout=configs.gnn_dropout,
        )
        # Appendix B.3, Eq. (26): projection heads for contrastive view alignment.
        self.topo_view_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.hyper_view_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        nn.init.eye_(self.topo_view_proj.weight)  # Initialize as identity and learn mild transforms gradually.
        nn.init.eye_(self.hyper_view_proj.weight)
        # Paper Sec. 3.1, Eq. (4): final road token v_r^c = LN(W_f [a; z_topo; z_hyper]).
        self.road_token_fusion = nn.Sequential(nn.Linear(3 * self.hidden_size, self.hidden_size),
                                               nn.LayerNorm(self.hidden_size))
        self.EOS = nn.Parameter(torch.empty(1, self.hidden_size))  # (1, d) termination token.
        nn.init.normal_(self.EOS, mean=0.0,
                        std=0.02)  # Must initialize because nn.Parameter is not auto-initialized by a module.
        self._road_bank_cache = None  # Cached road embeddings.

        # 3. Temporal discretization: current-time semantic content embedding.
        # Delta is only the next-segment time target and is not injected into current point features.
        self.week_lookup_emb = nn.Embedding(7, self.hidden_size)  # Weekly-cycle lookup.
        self.day_lookup_emb = nn.Embedding(48, self.hidden_size)  # Half-hour-of-day lookup.
        self.temporal_fuse = nn.Sequential(nn.Linear(2 * self.hidden_size, self.hidden_size),
                                           nn.LayerNorm(self.hidden_size))
        self.traj_fuse_dropout = nn.Dropout(p=0.1)

        # 4. Trajectory sequence pre-encoding with spatio-temporal positions as an adapter-like alignment front-end.
        # Paper Sec. 3.2, Eq. (7): decoder-only shared autoregressive Encoder(x_{\le i}).
        self.autoregressive_encoder = AutoregressiveTrajectoryEncoder(
            self.hidden_size,
            num_layers=configs.ar_layers,
            nhead=configs.ar_heads,
            d_ff=self.hidden_size * 4,
            dropout=configs.ar_dropout,
        )

    @staticmethod
    def prepare_static_info(static_info, device):
        """
        Convert city static information to the target device once for reuse during transfer training.
        The original tuple is kept in context for evaluation-time numpy/object fields.
        Return cached tensor views for direct reuse by set_static_info_from_cache().
        """
        (road_ids, adj_ids_list, discrete_feat, _, continuous_feat, edge_index, edge_weight, edge_angle,
         dist_matrix, max_dist, m_coords, _, hyperedge_index, hyperedge_type, hyperedge_weight,
         _, angle_matrix) = static_info

        device = torch.device(device)
        discrete_feat = torch.as_tensor(discrete_feat, dtype=torch.long, device=device)
        continuous_feat = torch.as_tensor(continuous_feat, dtype=torch.float32, device=device)
        edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        edge_weight = torch.as_tensor(edge_weight, dtype=torch.float32, device=device).unsqueeze(-1)
        edge_angle = torch.as_tensor(edge_angle, dtype=torch.float32, device=device)
        edge_attr = torch.cat([edge_weight, edge_angle], dim=-1)
        dist_matrix = torch.as_tensor(dist_matrix, dtype=torch.float32, device=device)
        road_coords = torch.as_tensor(m_coords, dtype=torch.float32, device=device)
        hyperedge_index = torch.as_tensor(hyperedge_index, dtype=torch.long, device=device)
        hyperedge_type = torch.as_tensor(hyperedge_type, dtype=torch.long, device=device)
        hyperedge_weight = torch.as_tensor(hyperedge_weight, dtype=torch.float32, device=device)
        # Road-topology reachability constraints. Preprocess candidate sets so logits/loss use
        # vocabulary size M instead of N (N >> M), substantially reducing memory and slightly improving speed.
        num_roads = len(road_ids)
        max_cand_len = max(len(cand) for cand in adj_ids_list) + 1  # +1 leaves space for EOS.
        cand_mat = torch.full((num_roads, max_cand_len), -1, dtype=torch.long, device=device)  # (N, M+1)
        cand_mask = torch.zeros((num_roads, max_cand_len), dtype=torch.bool, device=device)
        cand_angle = torch.zeros((num_roads, max_cand_len, 3), dtype=torch.float32, device=device)
        for rid, cand in enumerate(adj_ids_list):
            cand_mat[rid, :len(cand)] = torch.as_tensor(cand, dtype=torch.long, device=device)
            cand_mask[rid, :len(cand) + 1] = True  # EOS at the tail is valid for every road.
            cand_angle[rid, :len(cand)] = torch.as_tensor(angle_matrix[rid, cand], dtype=torch.float32, device=device)

        return {
            "num_roads": num_roads,
            "max_dist": max_dist,  # Precomputed maximum finite graph-path distance.
            "road_coords": road_coords,
            "discrete_feat": discrete_feat,
            "continuous_feat": continuous_feat,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "dist_matrix": dist_matrix,
            "hyperedge_index": hyperedge_index,
            "hyperedge_type": hyperedge_type,
            "hyperedge_weight": hyperedge_weight,
            "cand_mat": cand_mat,
            "cand_mask": cand_mask,
            "cand_angle": cand_angle,
            "max_cand_len": max_cand_len,  # M
        }

    def _set_static_buffer_ref(self, name, tensor):
        # Static city tensors can be large and city-specific; keep them out of checkpoints.
        if name in self._buffers:
            self._buffers[name] = tensor
        else:
            self.register_buffer(name, tensor, persistent=False)

    def set_static_info_from_cache(self, cached_static_info):
        """
        Transfer pre-cache path:
        input the tensor dictionary produced by prepare_static_info and switch cities by replacing
        buffer references only, avoiding repeated item-wise host-to-device copies.
        """
        self.num_roads = cached_static_info["num_roads"]
        self.max_dist = cached_static_info["max_dist"]
        self._set_static_buffer_ref("road_coords", cached_static_info["road_coords"])
        self._set_static_buffer_ref("discrete_feat", cached_static_info["discrete_feat"])
        self._set_static_buffer_ref("continuous_feat", cached_static_info["continuous_feat"])
        self._set_static_buffer_ref("edge_index", cached_static_info["edge_index"])
        self._set_static_buffer_ref("edge_attr", cached_static_info["edge_attr"])
        self._set_static_buffer_ref("dist_matrix", cached_static_info["dist_matrix"])
        self._set_static_buffer_ref("hyperedge_index", cached_static_info["hyperedge_index"])
        self._set_static_buffer_ref("hyperedge_type", cached_static_info["hyperedge_type"])
        self._set_static_buffer_ref("hyperedge_weight", cached_static_info["hyperedge_weight"])
        self._set_static_buffer_ref("cand_mat", cached_static_info["cand_mat"])
        self._set_static_buffer_ref("cand_mask", cached_static_info["cand_mask"])
        self._set_static_buffer_ref("cand_angle", cached_static_info["cand_angle"])
        self.max_cand_len = cached_static_info["max_cand_len"]
        self._road_bank_cache = None

    def clear_static_info(self):
        """Release the active city's graph tensors after evaluation."""
        for name in self._non_persistent_buffers_set:
            self._buffers[name] = None
        self._road_bank_cache = None

    @staticmethod
    def _encode_feats(disc_feats, cont_feats, disc_encoders, cont_encoders):
        # Paper Sec. 3.1, Eq. (1): encode raw road features before MLP_attr.
        disc_embs = torch.cat([emb(disc_feats[:, i]) for i, emb in enumerate(disc_encoders)], dim=-1)
        cont_embs = torch.cat([emb(cont_feats[:, [i]]) for i, emb in enumerate(cont_encoders)], dim=-1)
        return torch.cat([disc_embs, cont_embs], dim=-1)

    def compute_road_views(self, tokenizer_training=False):
        # Paper Sec. 3.1 and Algorithm 1, lines 4-6:
        # build attribute representations and two perturbed views for the topology
        # and hypergraph branches of the universal road tokenizer.
        x = self._encode_feats(
            self.discrete_feat,
            self.continuous_feat,
            self.attr_discrete_embeddings,
            self.attr_continuous_projections,
        )
        z_attr = self.mlp_attr(x)  # a_r^c in Eq. (1).
        x_topo = z_attr.clone()
        x_hyper = z_attr.clone()
        if tokenizer_training:  # Apply different random perturbations to strengthen view diversity.
            x_topo = F.dropout(x_topo, p=0.2, training=self.training)
            x_hyper = F.dropout(x_hyper, p=0.2, training=self.training)
        z_topo = self.gnn_topo_norm(self.gnn_topo(x_topo, self.edge_index, edge_attr=self.edge_attr))
        z_hyper = self.hgnn_hyper(x_hyper, self.hyperedge_index, self.hyperedge_type, self.hyperedge_weight)
        if tokenizer_training:
            # Appendix B.3, Eq. (26): projected views q_r^{c,t}, q_r^{c,h} for
            # symmetric contrastive loss; z_attr is kept for reconstruction.
            return self.topo_view_proj(z_topo), self.hyper_view_proj(z_hyper), z_attr
        return z_topo, z_hyper, z_attr

    def compute_road_embeddings(self):
        # Paper Sec. 3.1, Eq. (4): fuse attribute, topology, and hypergraph
        # representations into city-specific road embeddings. The tokenizer
        # parameters are shared across cities, so this can instantiate embeddings
        # for any road network without target-city trajectories.
        z_topo, z_hyper, z_attr = self.compute_road_views()
        road_tokens = self.road_token_fusion(torch.cat([z_attr, z_topo, z_hyper], dim=-1))
        # Append EOS to the tail.
        self._road_bank_cache = torch.cat([road_tokens, self.EOS], dim=0)  # (N+1, d)
        return self._road_bank_cache

    def compute_time_embeddings(self, timestamps):
        # Appendix B.2, Eq. (24)-(25): valid timestamps are represented by
        # half-hour-of-day and day-of-week embeddings. Destination/EOS special
        # positions omit this temporal embedding outside this method.
        week_cycle = ((timestamps // 86400) + 4) % 7  # Day of week with Sunday=0, in [0, 6].
        day_cycle = (timestamps % 86400) // 1800  # Seconds within day -> 48 half-hour slots.
        week_x = self.week_lookup_emb(week_cycle)
        day_x = self.day_lookup_emb(day_cycle)
        return self.temporal_fuse(torch.cat([week_x, day_x], dim=-1))

    def forward(self, road_ids, mask, dest_road, timestamps):
        # ------ Destination-prefix autoregressive modeling ------
        # Paper Sec. 3.2, Eq. (5): s^c = <D, O, r_2, ..., r_L>, with D = r_L and O = r_1.
        # Spatial feature input.
        road_emb = self._road_bank_cache  # (N, d) road representations.
        road_x = road_emb[road_ids]  # (B, T, d)
        # Temporal feature input.
        time_x = self.compute_time_embeddings(timestamps)
        # Paper Sec. 3.2, Eq. (6): x_i = v_{s_i}^c + u(t_i).
        traj_x = self.traj_fuse_dropout(road_x + time_x)

        # Destination prefix provides global trip guidance throughout causal generation.
        dest_road = dest_road.unsqueeze(-1)  # (B, 1)
        dest_emb = road_emb[dest_road]  # (B, 1, d) without temporal features.

        # ------ Spatio-temporal positional structure pre-encoding ------
        B = road_ids.shape[0]
        # Build sequence spatio-temporal positions.
        spatial_pos = torch.cat([self.road_coords[dest_road], self.road_coords[road_ids]], dim=1)  # (B, 1+T, 2)
        # Use 0 only as the destination prefix's STRoPE time coordinate; its
        # timestamp embedding is omitted as in Appendix B.2.
        dest_t_pos = torch.zeros((B, 1, 1), device=mask.device)
        temporal_pos = torch.cat([dest_t_pos, (timestamps % 86400).unsqueeze(-1)], dim=1)  # (B, 1+T, 1).
        st_pos = torch.cat([spatial_pos, temporal_pos], dim=-1)  # (B, 1+T, 3), with destination first.
        # Paper Sec. 3.2, Eq. (7): stacked decoder-only Transformer blocks
        # encode the destination prefix and previous trajectory tokens.
        dest_mask = torch.ones(B, 1, device=mask.device,
                               dtype=torch.bool)  # Destination prefix is always valid and globally visible.
        extended_mask = torch.cat([dest_mask, mask.bool()], dim=1)  # (B, 1+T)
        traj_x_with_dest = torch.cat([dest_emb, traj_x], dim=1)  # (B, 1+T, d) prepend D as condition.
        seq_encode_out = self.autoregressive_encoder(traj_x_with_dest, st_pos, extended_mask)  # (B, 1+T, d)
        return seq_encode_out[:, 1:, :]  # (B, T, d) remove destination token.
