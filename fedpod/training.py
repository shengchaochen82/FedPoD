"""Synchronous, single-process simulation of FedPoD (Algorithm 2)."""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import WeatherData
from .graph import DynamicGraph
from .model import FoundationModel, PromptForecaster


@dataclass(frozen=True)
class Schedule:
    """Section 6 and Appendix B.1/B.3, with explicit pretraining LR."""

    batch_size: int = 256
    pretrain_rounds: int = 20
    pretrain_epochs: int = 20
    pretrain_fraction: float = 0.5
    pretrain_lr: float = 0.001
    rounds: int = 50
    local_epochs: int = 25
    fraction: float = 0.3
    lr: float = 0.01
    weight_decay: float = 1e-4
    xi: float = 0.7
    tau: float = 0.3
    subgraph_step: int = 1
    graph_epochs: int = 40
    graph_lr: float = 0.001
    alpha: float = 0.99

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ("alpha", "weight_decay") and value == 0:
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if max(self.pretrain_fraction, self.fraction, self.alpha) > 1:
            raise ValueError("Client fractions and alpha must be at most one")
        if max(self.xi, self.tau) >= 1:
            raise ValueError("Both regularization coefficients must be below one")


def geometric_mask(x: Tensor, rate: float = 0.15, mean_length: float = 3) -> Tensor:
    """True marks a hidden value. Each sample and variable has its own chain."""
    leave = 1 / mean_length
    enter = rate * leave / (1 - rate)
    draws = torch.rand_like(x)
    mask = torch.empty_like(draws, dtype=torch.bool)
    mask[:, 0] = draws[:, 0] < rate
    for t in range(1, x.size(1)):
        mask[:, t] = torch.where(
            mask[:, t - 1], draws[:, t] >= leave, draws[:, t] < enter
        )
    return mask


def masked_loss(model: nn.Module, x: Tensor, mask: Tensor) -> Tensor:
    """Only masked positions contribute to the reconstruction loss (Eq. 12)."""
    prediction = model(x.masked_fill(mask, 0))
    return ((prediction - x).square() * mask).sum() / mask.sum().clamp_min(1)


def sample_clients(count: int, fraction: float) -> list[int]:
    return torch.randperm(count)[: max(1, int(count * fraction))].tolist()


def _batches(dataset, batch_size, *, shuffle=False, generator=None):
    """Keep DataLoader's sampling order, but gather a whole batch in one call."""
    return DataLoader(
        range(len(dataset)),
        batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=dataset.__getitem__,
    )


class FedAvg:
    """Stream sample-weighted trainable parameters, excluding the frozen encoder."""

    def __init__(self):
        self.samples = 0
        self.average = {}

    @torch.no_grad()
    def add(self, model: nn.Module, samples: int) -> None:
        self.samples += samples
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.average:
                self.average[name] = param.detach().clone()
            else:
                self.average[name].lerp_(param, samples / self.samples)

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.copy_(self.average[name])


def pretrain(model: FoundationModel, data: WeatherData, cfg: Schedule) -> None:
    """Federated masked reconstruction over the first half of each series."""
    device = next(model.parameters()).device
    for r in range(cfg.pretrain_rounds):
        avg = FedAvg()
        selected = sample_clients(data.clients, cfg.pretrain_fraction)
        for client in selected:
            local = deepcopy(model).train()
            optimizer = torch.optim.Adam(local.parameters(), lr=cfg.pretrain_lr)
            dataset = data.dataset(client, "pretrain")
            batches = _batches(dataset, cfg.batch_size, shuffle=True)
            for _ in range(cfg.pretrain_epochs):
                for x in batches:
                    x = x.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = masked_loss(local, x, geometric_mask(x))
                    loss.backward()
                    optimizer.step()
            avg.add(local, len(dataset))
        avg.apply(model)
        print(
            f"Pretraining {r + 1}/{cfg.pretrain_rounds} ({len(selected)} clients)",
            flush=True,
        )


def prompt_penalty(
    current: Tensor,
    global_prompt: Tensor,
    personal: Tensor,
    neighbors: Tensor,
    xi: float,
    tau: float,
) -> Tensor:
    """Eq. 6. Only the current client's parameters are optimization variables."""
    global_loss = (current - global_prompt.detach()).square().sum()
    personal_loss = (current - personal.detach()).square().sum()
    loss = (global_loss + personal_loss) / xi**2
    if len(neighbors):
        distances = (current - neighbors.detach()).flatten(1).square().sum(1)
        loss = loss + distances.mean() / tau**2
    return loss + 4 * (math.log2(xi) + math.log2(tau))


def neighbors_of(weights: Tensor, client: int, step: int) -> Tensor:
    """Choose the highest-weight peers, excluding the current client (Eq. 6)."""
    count = max(0, len(weights) // step - 1)
    row = weights[client].clone()
    row[client] = -torch.inf
    return row.topk(count).indices


class Federation:
    """One shared encoder, a global prompt and an upload cache for all clients."""

    def __init__(
        self,
        model: PromptForecaster,
        data: WeatherData,
        cfg: Schedule,
        *,
        raw_distances: bool = False,
    ):
        self.model, self.data, self.cfg = model, data, cfg
        self.device = next(model.parameters()).device
        self.coords = data.coords.to(self.device)
        initial = model.prompts().detach()
        self.graph = DynamicGraph(*initial.shape[-2:], raw_distances=raw_distances).to(
            self.device
        )
        self.uploads = initial.repeat(data.clients, 1, 1, 1)
        self.personal = self.uploads.clone()
        self.weights = torch.eye(data.clients, device=self.device)

    def local_update(self, client: int, global_prompt: Tensor) -> PromptForecaster:
        cfg = self.cfg
        # Reuse the immutable backbone. Each client gets a fresh optimizer
        # and its own copy of every trainable layer from the same round.
        local = deepcopy(self.model, {id(self.model.backbone): self.model.backbone})
        local.load_prompts_(self.personal[client])
        local.train()
        optimizer = torch.optim.AdamW(
            [p for p in local.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        peers = neighbors_of(self.weights, client, cfg.subgraph_step)
        neighbors = self.personal[peers]
        batches = _batches(
            self.data.dataset(client, "train"), cfg.batch_size, shuffle=True
        )
        for _ in range(cfg.local_epochs):
            for x, y in batches:
                optimizer.zero_grad(set_to_none=True)
                prediction = local(x.to(self.device), self.coords[client])
                loss = F.mse_loss(prediction, y.to(self.device)) + prompt_penalty(
                    local.prompts(),
                    global_prompt,
                    self.personal[client],
                    neighbors,
                    cfg.xi,
                    cfg.tau,
                )
                loss.backward()
                optimizer.step()
        return local

    def round(self) -> list[int]:
        """Train on a fixed snapshot and aggregate only after the last upload."""
        selected = sample_clients(self.data.clients, self.cfg.fraction)
        global_prompt = self.model.prompts().detach()
        avg = FedAvg()
        for client in selected:
            local = self.local_update(client, global_prompt)
            self.uploads[client] = local.prompts().detach()
            avg.add(local, len(self.data.dataset(client, "train")))
        avg.apply(self.model)
        # Nonparticipants retain their last upload. The graph is learned
        # over all clients, with one personalized prompt set per row.
        self.personal, self.weights = self.graph.aggregate(
            self.uploads,
            self.coords,
            epochs=self.cfg.graph_epochs,
            lr=self.cfg.graph_lr,
            alpha=self.cfg.alpha,
        )
        # Algorithm 2, line 18. All clients have equal-length windows.
        self.model.load_prompts_(self.personal.mean(dim=0))
        return selected


@torch.no_grad()
def evaluate(
    model: PromptForecaster,
    prompts: Tensor,
    data: WeatherData,
    split: str,
    batch_size: int,
) -> dict[str, float]:
    """Eq. 15, weighted by the actual number of target values in each batch."""
    device = next(model.parameters()).device
    global_prompt = model.prompts()
    was_training = model.training
    generator = torch.Generator()
    model.eval()
    absolute = squared = count = 0
    try:
        for client in range(data.clients):
            model.load_prompts_(prompts[client])
            coords = data.coords[client].to(device)
            for x, y in _batches(
                data.dataset(client, split), batch_size, generator=generator
            ):
                error = model(x.to(device), coords) - y.to(device)
                absolute += error.abs().sum().item()
                squared += error.square().sum().item()
                count += error.numel()
    finally:
        model.load_prompts_(global_prompt)
        model.train(was_training)
    mae, rmse = absolute / count, math.sqrt(squared / count)
    if not math.isfinite(rmse):
        raise FloatingPointError(f"Non-finite {split} error")
    return {"mae": mae, "rmse": rmse, "mae_x100": 100 * mae, "rmse_x100": 100 * rmse}
