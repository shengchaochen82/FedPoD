"""Encoder pretraining and client-side adaptive prompt tuning for FedPoD."""

import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _resize_last(x: Tensor, size: int) -> Tensor:
    if x.size(-1) == size:
        return x
    return F.interpolate(x, size=size, mode="linear", align_corners=False)


class LearnedPositions(nn.Module):
    def __init__(self, length: int, width: int, dropout: float):
        super().__init__()
        self.pe = nn.Parameter(torch.empty(length, 1, width))
        nn.init.uniform_(self.pe, -0.02, 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        positions = self.pe[: x.size(0)]
        # A transposed, rectangular input may have more variables than time steps.
        if x.size(0) > len(positions):
            positions = _resize_last(positions.transpose(0, 2), x.size(0)).transpose(
                0, 2
            )
        return self.dropout(x + positions)


class EncoderBlock(nn.Module):
    """Post-norm Transformer layer with the TSFormerB GroupNorm convention."""

    def __init__(self, width: int, heads: int, feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=dropout)
        self.linear1 = nn.Linear(width, feedforward)
        self.linear2 = nn.Linear(feedforward, width)
        self.dropout = nn.Dropout(dropout)
        groups = math.gcd(16, width)  # 16 for both paper and legacy encoder widths.
        self.norm1 = nn.GroupNorm(groups, width)
        self.norm2 = nn.GroupNorm(groups, width)

    def forward(self, x: Tensor) -> Tensor:
        attended, _ = self.self_attn(x, x, x)
        # [time, batch, width] -> [batch, width, time] for GroupNorm.
        x = self.norm1((x + self.dropout(attended)).permute(1, 2, 0)).permute(2, 0, 1)
        hidden = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm2((x + self.dropout(hidden)).permute(1, 2, 0)).permute(2, 0, 1)


class EncoderStack(nn.Module):
    """Keep the original transformer_encoder.layers.* checkpoint keys."""

    def __init__(
        self, layers: int, width: int, heads: int, feedforward: int, dropout: float
    ):
        super().__init__()
        self.layers = nn.Sequential(
            *(EncoderBlock(width, heads, feedforward, dropout) for _ in range(layers))
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class FoundationModel(nn.Module):
    """Reconstruct a masked [batch, time, variables] series (Appendix B.1)."""

    def __init__(
        self,
        variables: int,
        window: int,
        width: int = 256,
        heads: int = 8,
        layers: int = 4,
        dropout: float = 0.3,
        feedforward: int = 256,
    ):
        super().__init__()
        if (
            min(variables, window, width, heads, layers, feedforward) < 1
            or width % heads
        ):
            raise ValueError("Use positive dimensions with width divisible by heads")
        self.variables, self.window, self.width = variables, window, width
        self.config = {
            "variables": variables,
            "window": window,
            "width": width,
            "heads": heads,
            "layers": layers,
            "dropout": dropout,
            "feedforward": feedforward,
        }
        self.project_inp = nn.Linear(variables, width)
        self.pos_enc = LearnedPositions(2 * window, width, dropout)
        self.transformer_encoder = EncoderStack(
            layers, width, heads, feedforward, dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(width, variables)

    def forward(self, x: Tensor) -> Tensor:
        encoded = self.project_inp(x.transpose(0, 1)) * math.sqrt(self.width)
        encoded = self.transformer_encoder(self.pos_enc(encoded))
        hidden = self.dropout(F.relu(encoded).transpose(0, 1))
        return self.output_layer(hidden)


def load_foundation(
    path: str | Path, device: str | torch.device = "cpu"
) -> FoundationModel:
    """Load a native encoder or one of the three original TSFormerB checkpoints."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Expected a foundation checkpoint with a state_dict")
    # TSFormerB stores epoch and weights only. All three encoders use width
    # 128 with the same 8 heads and 256-wide feedforward layers as Table 9.
    config = checkpoint.get("config", {"variables": 12, "window": 12, "width": 128})
    model = FoundationModel(**config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


class PromptForecaster(nn.Module):
    """Adapt a shared frozen encoder using one client's three prompt matrices."""

    def __init__(
        self,
        backbone: FoundationModel,
        horizon: int,
        outputs: int,
        step: int,
        variable_step: int | None = None,
    ):
        super().__init__()
        if min(horizon, outputs, step) < 1:
            raise ValueError("horizon, outputs and step must be positive")
        t, v = backbone.window, backbone.variables
        if v < 2:
            raise ValueError("Spatial prompts require at least two input variables")
        self.backbone = backbone.requires_grad_(False).eval()
        self.step = step
        self.variable_step = step if variable_step is None else variable_step
        if self.variable_step < 1:
            raise ValueError("variable_step must be positive")
        # Share one set of prompts across all examples on a given client.
        self.temporal = nn.Parameter(torch.randn(t, v) * 0.02)
        self.variable = nn.Parameter(torch.randn(t, v) * 0.02)
        self.spatial = nn.Parameter(torch.randn(t, 2) * 0.02)
        self.wt = nn.Parameter(torch.ones(t, v))
        self.wv = nn.Parameter(torch.ones(t, v))
        features = 2 * (v + 2)
        self.fusion = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, v))
        # The multivariate task can directly reuse the reconstruction head.
        if (horizon, outputs) == (t, v):
            self.head = nn.Identity()
        else:
            self.head = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(t * v, horizon * outputs),
                nn.Unflatten(-1, (horizon, outputs)),
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # Keep dropout off even during local optimization.
        return self

    def prompt_parameters(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        return self.temporal, self.variable, self.spatial

    def prompts(self) -> Tensor:
        """Pack P_T, P_V and P_S for Eq. 6 and the server, padding P_S with zeros."""
        spatial = F.pad(self.spatial, (0, self.backbone.variables - 2))
        return torch.stack((self.temporal, self.variable, spatial))

    @torch.no_grad()
    def load_prompts_(self, prompts: Tensor) -> None:
        if prompts.shape != (3, *self.temporal.shape):
            raise ValueError("Expected prompts of shape [3, window, variables]")
        self.temporal.copy_(prompts[0])
        self.variable.copy_(prompts[1])
        self.spatial.copy_(prompts[2, :, :2])

    def _refine(self, history: Tensor, prompt: Tensor, step: int) -> Tensor:
        """Algorithm 1. Refine each new block given the history and earlier blocks."""
        prefix = history[:, :0]
        for block in prompt.split(step, dim=0):
            block = block.expand(history.size(0), -1, -1)
            series = torch.cat((history, prefix, block), dim=1)
            # The paper's 12 x 12 inputs fit the same encoder on both axes.
            # For rectangular inputs, resize only the transposed feature axis.
            prediction = self.backbone(_resize_last(series, self.backbone.variables))
            delta = _resize_last(prediction[:, -block.size(1) :], block.size(-1))
            prefix = torch.cat((prefix, block + delta), dim=1)
        return prefix

    def forward(self, x: Tensor, coords: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != self.temporal.shape:
            raise ValueError("Expected history of shape [batch, window, variables]")
        temporal = self._refine(x, self.temporal, self.step)
        variable = self._refine(
            x.transpose(1, 2), self.variable.T, self.variable_step
        ).transpose(1, 2)
        mixed = temporal * self.wt + variable * self.wv

        # Eq. 4 pairs the observations with coordinates and the adaptive
        # prompts with P_S. Jointly normalize and project each pair to V channels.
        geo = torch.deg2rad(coords.to(x)).expand(x.size(0), x.size(1), 2)
        observed = torch.cat((x, geo), dim=-1)
        prompted = torch.cat((mixed, self.spatial.expand_as(geo)), dim=-1)
        update = self.fusion(torch.cat((observed, prompted), dim=-1))
        return self.head(self.backbone(x + update))
