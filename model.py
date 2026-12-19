import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, Linear, TransformerConv
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.utils import dropout_adj, softmax
from torch_scatter import scatter
from typing import Optional

LEAKY_SLOPE = 0.2


class ExplainableTransformerConv(TransformerConv):
    def message(self, query_i, key_j, value_j, edge_attr, index, ptr, size_i):
        if self.lin_edge is not None:
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            key_j = key_j + edge_attr

        alpha = (query_i * key_j).sum(dim=-1) / (self.out_channels) ** 0.5
        alpha = softmax(alpha, index, ptr, size_i)
        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        if hasattr(self, "__explain__") and self.__explain__:
            edge_mask = self.__edge_mask__.sigmoid()

            if edge_mask is not None:
                alpha = alpha * edge_mask.view(-1, 1)

        out = value_j
        if edge_attr is not None:
            out = out + edge_attr

        out = out * alpha.view(-1, self.heads, 1)
        return out


class GraphDifferentialTransformerConv(MessagePassing):
    """Use target queries, edge keys and source values for signed neighbor aggregation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.0,
        edge_dim: Optional[int] = None,
        root_weight: bool = True,
        layer_id: Optional[int] = None,
        negative_slope: float = 0.2,
        **kwargs,
    ):
        kwargs.setdefault("aggr", None)
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.root_weight = root_weight
        self.layer_id = layer_id
        self.negative_slope = negative_slope

        if out_channels % heads != 0:
            raise ValueError(f"out_channels ({out_channels}) must be divisible by heads")
        self.head_dim = out_channels // heads

        if edge_dim is None:
            raise ValueError("edge_dim must be provided for edge-centric attention")

        self.q_pos = Linear(in_channels, heads * self.head_dim, bias=False)
        self.k_pos = Linear(edge_dim, heads * self.head_dim, bias=False)

        self.q_neg = Linear(in_channels, heads * self.head_dim, bias=False)
        self.k_neg = Linear(edge_dim, heads * self.head_dim, bias=False)

        self.edge_lambda_proj = nn.Sequential(
            Linear(edge_dim, heads * 2), nn.ReLU(), Linear(heads * 2, heads), nn.Sigmoid()
        )
        self.lambda_scale = nn.Parameter(torch.tensor(2.0))

        self.v_lin = Linear(in_channels, out_channels, bias=False)

        self.lin_skip = Linear(in_channels, out_channels, bias=False) if root_weight else None

        self.reset_parameters()

    def reset_parameters(self):
        for lin in [self.q_pos, self.k_pos, self.q_neg, self.k_neg, self.v_lin]:
            lin.reset_parameters()
        for layer in self.edge_lambda_proj:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        if self.lin_skip is not None:
            self.lin_skip.reset_parameters()

    def forward(self, x, edge_index, edge_attr, size=None):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)

        q_pos = self.q_pos(x).view(-1, self.heads, self.head_dim)
        q_neg = self.q_neg(x).view(-1, self.heads, self.head_dim)
        v = self.v_lin(x).view(-1, self.heads, self.head_dim)

        k_pos = self.k_pos(edge_attr).view(-1, self.heads, self.head_dim)
        k_neg = self.k_neg(edge_attr).view(-1, self.heads, self.head_dim)

        lambda_edge = self.edge_lambda_proj(edge_attr) * self.lambda_scale
        self._lambda = lambda_edge.detach()

        if self.training and (self.layer_id is not None):
            with torch.no_grad():
                mean_lambda = lambda_edge.mean().item()
                if not hasattr(self, "_print_count"):
                    self._print_count = 0
                self._print_count += 1
                if self._print_count % 50 == 0:
                    print(f"[Layer {self.layer_id}] Edge λ mean: {mean_lambda:.4f}")

        out = self.propagate(
            edge_index,
            q_pos=q_pos,
            q_neg=q_neg,
            k_pos_e=k_pos,
            k_neg_e=k_neg,
            v=v,
            lambda_edge=lambda_edge,
            size=size,
        )

        if self.lin_skip is not None:
            out = out + self.lin_skip(x)

        return out

    def message(self, q_pos_i, q_neg_i, k_pos_e, k_neg_e, v_j, index, size_i, lambda_edge):
        scale = self.head_dim**0.5

        alpha_pos = (q_pos_i * k_pos_e).sum(dim=-1) / scale

        alpha_neg = (q_neg_i * k_neg_e).sum(dim=-1) / scale

        attn_pos = softmax(alpha_pos, index, num_nodes=size_i)
        attn_neg = softmax(alpha_neg, index, num_nodes=size_i)

        alpha = attn_pos - lambda_edge * attn_neg

        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        self._alpha = alpha

        return (v_j * alpha.unsqueeze(-1)).view(-1, self.heads * self.head_dim)

    def aggregate(self, inputs: torch.Tensor, index: torch.Tensor, dim_size: Optional[int] = None):
        return scatter(inputs, index, dim=0, dim_size=dim_size, reduce="add")


class GADT(nn.Module):
    """Encode Hi-C contacts with two edge-adaptive differential attention layers."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        heads,
        drop_rate,
        attn_drop_rate,
        edge_dim,
        residual,
        devices_available,
    ):
        super(GADT, self).__init__()
        self.devices_available = devices_available
        self.drop_rate = drop_rate

        self.convs = nn.ModuleList(
            [
                GraphDifferentialTransformerConv(
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    heads=heads,
                    dropout=attn_drop_rate,
                    edge_dim=edge_dim,
                    root_weight=True,
                    layer_id=1,
                ).to(devices_available),
                GraphDifferentialTransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    heads=heads,
                    dropout=attn_drop_rate,
                    edge_dim=edge_dim,
                    root_weight=True,
                    layer_id=2,
                ).to(devices_available),
            ]
        )

        self.ln1 = LayerNorm(hidden_channels).to(devices_available)
        self.ln2 = LayerNorm(hidden_channels).to(devices_available)

        self.dropout = nn.Dropout(drop_rate)

    def forward(self, data):
        data = data.to(self.devices_available)
        x = data.x
        batch_size = data.batch_size

        edge_attr = data.edge_attr

        if self.training and self.drop_rate > 0:
            edge_index, cur_edge_attr = dropout_adj(
                data.edge_index,
                data.edge_attr,
                p=self.drop_rate,
                force_undirected=True,
                training=self.training,
            )
        else:
            edge_index = data.edge_index
            cur_edge_attr = edge_attr

        x = self.convs[0](x, edge_index, edge_attr=cur_edge_attr)
        x = self.ln1(x)
        x = F.elu(x)

        if self.training and self.drop_rate > 0:
            edge_index, cur_edge_attr = dropout_adj(
                data.edge_index,
                data.edge_attr,
                p=self.drop_rate,
                force_undirected=True,
                training=self.training,
            )
        else:
            edge_index = data.edge_index
            cur_edge_attr = edge_attr

        x = self.convs[1](x, edge_index, edge_attr=cur_edge_attr)
        x = self.ln2(x)
        x = F.elu(x)

        x = self.dropout(x)

        return x[:batch_size]


class GraphTransformer(nn.Module):
    """Encode PPI edges with two graph Transformer layers."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        heads,
        drop_rate,
        attn_drop_rate,
        edge_dim,
        residual,
        devices_available,
    ):
        super(GraphTransformer, self).__init__()
        self.devices_available = devices_available
        self.drop_rate = drop_rate
        self.residual = residual

        self.convs = nn.ModuleList(
            [
                ExplainableTransformerConv(
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    heads=heads,
                    dropout=attn_drop_rate,
                    edge_dim=edge_dim,
                    concat=False,
                    beta=True,
                ).to(devices_available),
                ExplainableTransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    heads=heads,
                    dropout=attn_drop_rate,
                    edge_dim=edge_dim,
                    concat=False,
                    beta=True,
                ).to(devices_available),
            ]
        )

        self.ln1 = LayerNorm(hidden_channels).to(devices_available)
        self.ln2 = LayerNorm(hidden_channels).to(devices_available)

        self.lins = nn.ModuleList(
            [
                Linear(
                    in_channels=int(hidden_channels),
                    out_channels=hidden_channels,
                    weight_initializer="kaiming_uniform",
                ).to(devices_available)
            ]
        )

        self.dropout = nn.Dropout(drop_rate)

    def forward(self, data):
        data = data.to(self.devices_available)
        x = data.x
        batch_size = data.batch_size

        edge_index, edge_attr = dropout_adj(
            data.edge_index,
            data.edge_attr,
            p=self.drop_rate,
            force_undirected=True,
            training=self.training,
        )
        x = self.convs[0](x, edge_index, edge_attr)
        x = self.ln1(x)
        x = F.leaky_relu(x, negative_slope=LEAKY_SLOPE, inplace=True)

        edge_index, edge_attr = dropout_adj(
            data.edge_index,
            data.edge_attr,
            p=self.drop_rate,
            force_undirected=True,
            training=self.training,
        )
        x = self.convs[1](x, edge_index, edge_attr)
        x = self.ln2(x)
        x = F.leaky_relu(x, negative_slope=LEAKY_SLOPE, inplace=True)

        x = self.lins[0](x).relu()
        x = self.dropout(x)

        return x[:batch_size]


class SubspaceCrossAttention(nn.Module):
    """Exchange information across subspaces of the same gene and gate each feature."""

    def __init__(self, hidden_dim, num_subspaces=4, dropout=0.1, device=None):
        super().__init__()
        self.device = device
        self.num_subspaces = num_subspaces

        if hidden_dim % num_subspaces != 0:
            self.num_subspaces = 1

        self.subspace_dim = hidden_dim // self.num_subspaces

        self.mha = nn.MultiheadAttention(
            embed_dim=self.subspace_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=False,
            device=device,
        )

        self.gate_proj = nn.Linear(2 * hidden_dim, hidden_dim, device=device)
        nn.init.constant_(self.gate_proj.bias, 0.0)

        self.layer_norm = nn.LayerNorm(hidden_dim, device=device)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hic_emb, ppi_emb):
        B, D = hic_emb.shape

        q_ppi = ppi_emb.view(B, self.num_subspaces, self.subspace_dim).permute(1, 0, 2)
        k_ppi = q_ppi
        v_ppi = q_ppi

        q_hic = hic_emb.view(B, self.num_subspaces, self.subspace_dim).permute(1, 0, 2)
        k_hic = q_hic
        v_hic = q_hic

        ppi_context, _ = self.mha(query=q_ppi, key=k_hic, value=v_hic)
        ppi_context = ppi_context.permute(1, 0, 2).reshape(B, D)
        ppi_enhanced = ppi_emb + self.dropout(ppi_context)

        hic_context, _ = self.mha(query=q_hic, key=k_ppi, value=v_ppi)
        hic_context = hic_context.permute(1, 0, 2).reshape(B, D)
        hic_enhanced = hic_emb + self.dropout(hic_context)

        gate_input = torch.cat([ppi_enhanced, hic_enhanced], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_input))
        self._gate = gate.detach()

        if self.training:
            with torch.no_grad():
                mean_gate = gate.mean().item()
                if not hasattr(self, "_print_count"):
                    self._print_count = 0
                self._print_count += 1
                if self._print_count % 50 == 0:
                    print(
                        f"[Fusion Gate] PPI_Weight={mean_gate:.4f} (Hi-C_Weight={1 - mean_gate:.4f})"
                    )

        output = self.layer_norm(gate * ppi_enhanced + (1 - gate) * hic_enhanced)

        return output


class CGGADT(nn.Module):
    """Consume a pair of aligned Hi-C and PPI batches and return one logit per center gene."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        heads,
        drop_rate,
        hic_attn_drop_rate,
        ppi_attn_drop_rate,
        edge_dim,
        residual,
        devices_available,
    ):
        super(CGGADT, self).__init__()
        self.devices_available = devices_available

        self.hic_gadt = GADT(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            heads=heads,
            drop_rate=drop_rate,
            attn_drop_rate=hic_attn_drop_rate,
            edge_dim=edge_dim,
            residual=residual,
            devices_available=devices_available,
        )
        self.ppi_transformer = GraphTransformer(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            heads=heads,
            drop_rate=drop_rate,
            attn_drop_rate=ppi_attn_drop_rate,
            edge_dim=edge_dim,
            residual=residual,
            devices_available=devices_available,
        )

        self.cross_attention = SubspaceCrossAttention(
            hidden_dim=hidden_channels, num_subspaces=4, device=devices_available
        )

        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels),
            nn.Dropout(drop_rate),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden_channels, 1),
        ).to(devices_available)

    def forward(self, data):
        hic_data, ppi_data = data[0], data[1]

        hic_emb = self.hic_gadt(hic_data)
        ppi_emb = self.ppi_transformer(ppi_data)

        fused = self.cross_attention(hic_emb, ppi_emb)
        output = self.mlp(fused)
        return output
