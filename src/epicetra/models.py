"""Core EpiCETRA layers, preserving research checkpoint parameter names."""
import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class ChannelGate(nn.Module):
    def __init__(self, num_marks, hidden=16):
        super().__init__()
        hidden = max(4, min(hidden, num_marks * 2))
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(num_marks, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_marks),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.gate(x).unsqueeze(-1)
        return x * (0.5 + weights)


class AttentionPool1d(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x):
        weights = torch.softmax(self.score(x), dim=1)
        return torch.sum(weights * x, dim=1)


class ExpressionHead(nn.Module):
    def __init__(self, d_model, hidden=128):
        super().__init__()
        self.pool = AttentionPool1d(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, z, **kwargs):
        pooled = torch.cat([self.pool(z), z.mean(dim=1), z.amax(dim=1)], dim=1)
        return self.head(pooled)


class CellTypeFiLM(nn.Module):
    def __init__(self, num_cell_types, d_model, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(num_cell_types, d_model)
        self.to_film = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model * 2),
        )
        nn.init.zeros_(self.to_film[-1].weight)
        nn.init.zeros_(self.to_film[-1].bias)

    def forward(self, z, eid_idx):
        if eid_idx is None:
            raise ValueError("eid_idx is required when cell conditioning is enabled")
        gamma, beta = self.to_film(self.embedding(eid_idx)).chunk(2, dim=-1)
        gamma = 0.1 * torch.tanh(gamma).unsqueeze(1)
        beta = beta.unsqueeze(1)
        return z * (1.0 + gamma) + beta


class EpiCETRA(nn.Module):
    def __init__(self, input_channels=9, sequence_length=408, d_model=128,
                 num_layers=2, num_cell_types=10, cell_conditioning="film"):
        super().__init__()
        if cell_conditioning not in ("film", "none"):
            raise ValueError("cell_conditioning must be film or none")
        if cell_conditioning == "film" and num_cell_types < 1:
            raise ValueError("FiLM requires at least one cell type")
        self.sequence_length = int(sequence_length)
        self.input_channels = int(input_channels)
        self.mark_gate = ChannelGate(input_channels)
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, d_model, kernel_size=7, padding=3),
            nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.1),
        )
        self.local_context = nn.Sequential(
            *(ResidualConvBlock(d_model, dilation=d) for d in (1, 2, 4, 8))
        )
        self.positional_embedding = nn.Parameter(torch.zeros(1, self.sequence_length, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.cell_conditioner = (CellTypeFiLM(num_cell_types, d_model)
                                 if cell_conditioning == "film" else None)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.expr_head = ExpressionHead(d_model)
        nn.init.normal_(self.positional_embedding, mean=0.0, std=0.02)

    def forward(self, x, eid_idx=None):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.input_channels, self.sequence_length):
            raise ValueError(f"expected [batch, {self.input_channels}, {self.sequence_length}]")
        z = self.mark_gate(x)
        z = self.local_context(self.stem(z)).permute(0, 2, 1)
        z = z + self.positional_embedding
        if self.cell_conditioner is not None:
            z = self.cell_conditioner(z, eid_idx)
        return self.expr_head(self.encoder(z))


# Research checkpoints contain state dictionaries; names and shapes are retained.
PromoterCAPEPlus = EpiCETRA


def build_model(model_name, input_channels, sequence_length, d_model=128,
                num_layers=2, num_cell_types=10, cell_conditioning="film",
                promoter_length=400):
    if model_name != "cnn_transformer":
        raise ValueError("This release implements the EpiCETRA cnn_transformer core")
    return EpiCETRA(input_channels, sequence_length, d_model, num_layers,
                   num_cell_types, cell_conditioning)
