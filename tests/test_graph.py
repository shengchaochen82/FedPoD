"""Checks for FedPoD server-side prompt personalization."""

import math
from copy import deepcopy

import pytest
import torch

from fedpod.graph import DynamicGraph, _graph_targets, haversine_km


def test_same_location_on_date_line_or_at_poles():
    coords = torch.tensor(
        [[35, -180], [35, 180], [90, 70], [90, 10], [-90, 0], [-90, 179]],
        dtype=torch.float32,
    )
    km = haversine_km(coords)
    assert torch.equal(km[::2], km[1::2])
    assert km[0, 1] == km[2, 3] == km[4, 5] == 0
    assert km[2, 4] == pytest.approx(math.pi * 6371)


def test_haversine_antipodes_and_date_line():
    coords = torch.tensor([[0, 0], [0, 180], [0, 179], [0, -179]], dtype=torch.float64)
    distances = haversine_km(coords)
    torch.testing.assert_close(distances, distances.T)
    assert distances[0, 1] == pytest.approx(math.pi * 6371)
    assert distances[2, 3] == pytest.approx(math.radians(2) * 6371)
    assert (distances.diag() == 0).all()


def test_gated_attention_and_geographic_filter():
    torch.manual_seed(7)
    graph = DynamicGraph(4, 3)
    uploads = torch.randn(4, 3, 4, 3)
    coords = torch.tensor([[0, 0], [1, 2], [2, 1], [40, 30]], dtype=torch.float32)

    def attention(view, values):
        x = values.flatten(1)
        x = x - x.mean(0)
        x = x / x.square().mean().sqrt()
        q, k = view.query(x), view.key(x)
        e = (q @ k.T / math.sqrt(q.size(1))).softmax(-1)
        gate = view.gate(q[:, None] - k[None, :]).squeeze(-1).sigmoid()
        weights = e * gate
        return weights / weights.sum(1, keepdim=True)

    a = attention(graph.full, uploads)
    tv = attention(graph.tv, uploads[:, :2])
    spatial = attention(graph.spatial, uploads[:, 2])
    km = haversine_km(coords)
    affinity = torch.exp(-km.square() / (2 * km.mean().square()))
    geo = affinity / affinity.sum(1, keepdim=True)
    filtered = (((geo - spatial) @ tv.T) / 2).softmax(-1) @ a
    prompts, weights = graph.aggregate(uploads, coords, epochs=0, alpha=0.7)
    torch.testing.assert_close(weights, 0.7 * a + 0.3 * filtered)
    torch.testing.assert_close(prompts, torch.einsum("ij,jktv->iktv", weights, uploads))


def test_one_graph_step_matches_the_three_pairwise_targets():
    torch.manual_seed(8)
    graph = DynamicGraph(4, 2, raw_distances=True)
    p = torch.randn(5, 3, 4, 2)
    full, tv, spatial = p.flatten(1), p[:, :2].flatten(1), p[:, 2].flatten(1)
    cosine = torch.cosine_similarity(tv[:, None], tv[None, :], dim=-1)
    expected = torch.tensor(0.0)
    for view, values, target in (
        (graph.full, full, (full[:, None] - full).norm(dim=-1)),
        (graph.tv, tv, cosine.fill_diagonal_(0)),
        (graph.spatial, spatial, (spatial[:, None] - spatial).norm(dim=-1)),
    ):
        a = view(values)
        expected += (a / a.norm(dim=1, keepdim=True) - target).square().mean()
    gradients = torch.autograd.grad(expected, graph.parameters())
    before = [param.detach().clone() for param in graph.parameters()]
    graph.aggregate(p, torch.zeros(5, 2), epochs=1, lr=0.02)
    for param, old, grad in zip(graph.parameters(), before, gradients):
        torch.testing.assert_close(param, old - 0.02 * grad, atol=1e-7, rtol=1e-6)


def test_server_updates_all_views_without_backpropagating_into_clients():
    torch.manual_seed(12)
    graph = DynamicGraph(3, 2)
    prompts = torch.randn(6, 3, 3, 2, requires_grad=True)
    coords = torch.randn(6, 2)
    old = {name: p.detach().clone() for name, p in graph.named_parameters()}
    out, weights = graph.aggregate(prompts, coords, epochs=3)
    for name, p in graph.named_parameters():
        assert torch.isfinite(p).all()
        assert not torch.equal(old[name], p), name
    assert prompts.grad is None and not out.requires_grad and not weights.requires_grad
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones(6))

    # The graph is shared across clients, independent of their ordering.
    order = torch.tensor([3, 4, 1, 5, 2, 0])
    reordered, _ = graph.aggregate(prompts[order], coords[order], epochs=0)
    torch.testing.assert_close(reordered, out[order])


@pytest.mark.parametrize("clients", [1, 4])
def test_colocated_identical_clients(clients):
    graph = DynamicGraph(3, 2)
    uploads = torch.ones(clients, 3, 3, 2)
    coords = torch.zeros(clients, 2)
    result, weights = graph.aggregate(uploads, coords, epochs=2)
    torch.testing.assert_close(result, uploads)
    torch.testing.assert_close(weights, torch.full((clients, clients), 1.0 / clients))


@pytest.mark.parametrize("raw", [False, True])
def test_cached_graph_inputs_match_recomputing_each_step(raw):
    torch.manual_seed(19)
    graph = DynamicGraph(4, 3, raw_distances=raw)
    reference = deepcopy(graph)
    p = torch.randn(7, 3, 4, 3)
    coords = torch.randn(7, 2)
    views = (p.flatten(1), p[:, :2].flatten(1), p[:, 2].flatten(1))
    targets = _graph_targets(*views, raw_distances=raw)
    modules = (reference.full, reference.tv, reference.spatial)
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = sum(
            (torch.nn.functional.normalize(module(x)) - target).square().mean()
            for module, x, target in zip(modules, views, targets)
        )
        loss.backward()
        optimizer.step()
    _, weights = graph.aggregate(p, coords, epochs=3, lr=0.01)
    torch.testing.assert_close(graph.state_dict(), reference.state_dict())
    torch.testing.assert_close(weights, reference(p, coords))


def test_graph_targets_favor_similar_clients():
    vectors = torch.tensor([[1.0, 0.0], [1.0, 0.1], [-1.0, 0.0]])
    for target in _graph_targets(vectors, vectors, vectors):
        assert target[0, 1] > target[0, 2]
        torch.testing.assert_close(target.norm(dim=1), torch.ones(3))
