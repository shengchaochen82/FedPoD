"""Server-side dynamic graph modeling (FedPoD, §4 and Appendix B.2–B.3)."""

import math
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def haversine_km(coords: Tensor) -> Tensor:
    """Pairwise great-circle distances from [latitude, longitude] in degrees (Eq. 7)."""
    # The two date-line labels and all longitudes at a pole denote the
    # same point. Resolve these aliases before rounding angles to radians.
    lat, lon = coords.unbind(-1)
    lon = torch.where(lon == 180, -180, lon)
    lon = torch.where(lat.abs() == 90, 0, lon)
    lat, lon = torch.deg2rad(lat), torch.deg2rad(lon)
    dlat = lat[:, None] - lat
    dlon = lon[:, None] - lon
    cos_lat = lat.cos()
    lon_term = cos_lat[:, None] * cos_lat * (dlon / 2).sin().square()
    a = (dlat / 2).sin().square() + lon_term
    a = a.clamp(0, 1)
    return 2 * 6371.0 * torch.atan2(a.sqrt(), (1 - a).sqrt())


def _affinity(distance: Tensor) -> Tensor:
    """Convert distance to similarity before using it as an edge strength."""
    scale = distance.mean().clamp_min(1e-6)
    return torch.exp(-0.5 * (distance / scale).square())


def _graph_targets(
    full: Tensor, tv: Tensor, spatial: Tensor, raw_distances: bool = False
) -> tuple[Tensor, ...]:
    """Pairwise supervision for the three prompt graphs.

    The full and spatial views target Euclidean distances (Eq. 14), while
    the temporal/variable view targets off-diagonal cosine similarities.
    Raw distance rewards dissimilar clients. Use a Gaussian affinity by
    default, retaining the original targets for controlled comparisons.
    """
    unit = F.normalize(tv, dim=1)
    similarity = unit @ unit.T
    # Direct subtraction keeps duplicated uploads at zero distance even for
    # large client sets, where the matrix-product shortcut loses precision.
    mode = "donot_use_mm_for_euclid_dist"
    full_distance = torch.cdist(full, full, compute_mode=mode)
    spatial_distance = torch.cdist(spatial, spatial, compute_mode=mode)
    if raw_distances:
        return full_distance, similarity.fill_diagonal_(0), spatial_distance
    targets = (
        _affinity(full_distance),
        (1 + similarity) / 2,
        _affinity(spatial_distance),
    )
    return tuple(F.normalize(target, dim=1) for target in targets)


class _PromptGraph(nn.Module):
    """Gated dot-product attention (Eq. 8), sharing projections across clients."""

    def __init__(self, size: int, hidden: int = 32):
        super().__init__()
        self.query = nn.Linear(size, hidden, bias=False)
        # Begin with a symmetric similarity, then learn the two roles separately.
        self.key = deepcopy(self.query)
        self.gate = nn.Linear(hidden, 1, bias=False)

    @staticmethod
    def standardize(x: Tensor) -> Tensor:
        x = x - x.mean(dim=0)
        return x / x.square().mean().clamp_min(1e-12).sqrt()

    def forward(self, x: Tensor) -> Tensor:
        return self.attention(self.standardize(x))

    def attention(self, x: Tensor) -> Tensor:
        """Compute edge weights from standardized prompt features."""
        q, k = self.query(x), self.key(x)
        scores = q @ k.T / math.sqrt(q.size(1))
        # W(q_i - k_j) = Wq_i - Wk_j avoids allocating [clients, clients, hidden].
        log_gate = F.logsigmoid(self.gate(q) - self.gate(k).T)
        return (scores + log_gate).softmax(dim=-1)


class DynamicGraph(nn.Module):
    """Learn full, temporal/variable, and spatial graphs across rounds."""

    def __init__(self, window: int, variables: int, *, raw_distances: bool = False):
        super().__init__()
        self.shape = (3, window, variables)
        self.raw_distances = raw_distances
        size = window * variables
        self.full = _PromptGraph(3 * size)
        self.tv = _PromptGraph(2 * size)
        self.spatial = _PromptGraph(size)

    def forward(self, prompts: Tensor, coords: Tensor, alpha: float = 0.99) -> Tensor:
        """Return the effective row-stochastic adjacency of Eq. 9."""
        a = self.full(prompts.flatten(1))
        a_tv = self.tv(prompts[:, :2].flatten(1))
        a_s = self.spatial(prompts[:, 2].flatten(1))
        km = haversine_km(coords)
        a_geo = F.normalize(km if self.raw_distances else _affinity(km), p=1, dim=1)
        scores = (a_geo - a_s) @ a_tv.T / math.sqrt(len(a))
        filtered = scores.softmax(dim=-1) @ a
        return alpha * a + (1 - alpha) * filtered

    @torch.no_grad()
    def aggregate(
        self,
        prompts: Tensor,
        coords: Tensor,
        *,
        epochs: int = 40,
        lr: float = 1e-3,
        alpha: float = 0.99,
    ) -> tuple[Tensor, Tensor]:
        """Fit the server on detached uploads, then return personalized prompts and weights.

        The upload shape is [clients, 3, window, variables], in temporal,
        inter-variable, spatial order. The coordinates are [clients, 2] in degrees.
        """
        if prompts.shape[1:] != self.shape or not len(prompts):
            raise ValueError(
                f"Expected nonempty prompts with per-client shape {self.shape}"
            )
        if coords.shape != (len(prompts), 2):
            raise ValueError("Expected one latitude/longitude pair per client")
        if not 0 <= alpha <= 1 or epochs < 0 or lr <= 0:
            raise ValueError("Require 0 <= alpha <= 1, epochs >= 0 and lr > 0")
        prompts = prompts.detach()
        coords = coords.detach().to(prompts)
        if len(prompts) == 1:
            return prompts.clone(), prompts.new_ones(1, 1)

        if epochs:
            views = (
                prompts.flatten(1),
                prompts[:, :2].flatten(1),
                prompts[:, 2].flatten(1),
            )
            targets = _graph_targets(*views, raw_distances=self.raw_distances)
            graphs = (self.full, self.tv, self.spatial)
            # Uploads are fixed for this round. Only the attention parameters
            # change between SGD steps. Targets still use the raw uploads.
            features = tuple(_PromptGraph.standardize(view) for view in views)
            # Use the paper's SGD schedule (Appendix B.3).
            optimizer = torch.optim.SGD(self.parameters(), lr=lr)
            with torch.enable_grad():
                for _ in range(epochs):
                    optimizer.zero_grad(set_to_none=True)
                    # The three graphs have disjoint parameters. Backpropagate
                    # one view at a time so only one attention graph stays live.
                    for graph, x, target in zip(graphs, features, targets):
                        prediction = F.normalize(graph.attention(x), p=2, dim=1)
                        F.mse_loss(prediction, target).backward()
                    optimizer.step()

        adjacency = self(prompts, coords, alpha)
        personalized = adjacency @ prompts.flatten(1)
        return personalized.reshape_as(prompts), adjacency
