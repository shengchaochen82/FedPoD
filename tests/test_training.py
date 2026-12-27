"""Checks for the federated protocol, objectives, metrics and public CLI."""

import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from fedpod.__main__ import arguments, run
from fedpod.data import WeatherData, load_data
from fedpod.model import FoundationModel, PromptForecaster
from fedpod.training import (
    FedAvg,
    Federation,
    Schedule,
    _batches,
    evaluate,
    geometric_mask,
    masked_loss,
    neighbors_of,
    prompt_penalty,
)


@pytest.mark.parametrize("target", [None, 3])
@pytest.mark.parametrize("window", [1, 12])
def test_batch_gather_matches_scalar_windows_and_sampling(target, window):
    values, coords = load_data(None)
    values[0, 170:172, 1] = torch.nan
    values[0, 180, 3] = torch.nan
    data = WeatherData(values, coords, window=window, target=target)
    for split in ("pretrain", "train", "val", "test"):
        dataset = data.dataset(0, split)
        shuffle = split in ("pretrain", "train")
        rng = torch.Generator().manual_seed(17)
        reference = torch.utils.data.DataLoader(
            dataset, 7, shuffle=shuffle, generator=rng
        )
        expected = list(reference)
        end_state = rng.get_state()
        rng.manual_seed(17)
        actual = list(_batches(dataset, 7, shuffle=shuffle, generator=rng))
        assert torch.equal(rng.get_state(), end_state)
        assert len(expected) == len(actual)
        for old, new in zip(expected, actual):
            if split == "pretrain":
                assert torch.equal(new, old)
            else:
                assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])


def test_masked_reconstruction_and_transition_probabilities():
    torch.manual_seed(0)
    mask = geometric_mask(torch.ones(800, 24, 12))
    assert mask.float().mean().item() == pytest.approx(0.15, abs=0.005)
    end = mask[:, :-1] & ~mask[:, 1:]
    assert mask[:, :-1].sum() / end.sum() == pytest.approx(3, abs=0.1)
    x = torch.tensor([1.0, 3.0, 9.0])
    hidden = torch.tensor([True, True, False])
    assert masked_loss(nn.Identity(), x, hidden) == 5


def test_weighted_average_preserves_frozen_layers():
    avg = FedAvg()
    model = nn.Linear(1, 1)
    model.bias.requires_grad_(False)
    for weight, samples in ((1, 2), (4, 1)):
        with torch.no_grad():
            model.weight.fill_(weight)
            model.bias.fill_(weight)
        avg.add(model, samples)
    avg.apply(model)
    assert model.weight.item() == 2
    assert model.bias.item() == 4


def test_equation_6_and_detached_references():
    current = torch.tensor([1.0, 2.0], requires_grad=True)
    global_prompt = torch.tensor([0.0, 0.0], requires_grad=True)
    personal = torch.tensor([2.0, 2.0], requires_grad=True)
    neighbors = torch.tensor([[1.0, 0.0], [3.0, 4.0]], requires_grad=True)
    penalty = prompt_penalty(current, global_prompt, personal, neighbors, 0.5, 0.25)
    # Squared distances are 5, 1, and the average of 4 and 8.
    assert penalty.item() == pytest.approx(4 * (5 + 1) + 16 * 6 - 12)
    penalty.backward()
    torch.testing.assert_close(current.grad, torch.tensor([-32.0, 16.0]))
    assert all(p.grad is None for p in (global_prompt, personal, neighbors))
    weights = torch.tensor([[1.0, 0.2, 0.5, 0.3]] * 4)
    assert neighbors_of(weights, 0, 2).tolist() == [2]
    assert neighbors_of(weights, 0, 4).numel() == 0


def test_round_isolation_and_validation_does_not_change_training():
    torch.manual_seed(8)
    cfg = Schedule(batch_size=64, local_epochs=1, fraction=0.5, graph_epochs=2)
    data = WeatherData(*load_data(None), target=3)
    backbone = FoundationModel(12, 12, width=32, heads=4, layers=1)
    old_weights = {k: p.clone() for k, p in backbone.state_dict().items()}
    model = PromptForecaster(backbone, 12, 1, step=6)
    trainer = Federation(model, data, cfg)
    before = trainer.uploads.clone()
    participants = trainer.round()
    assert len(participants) == 2
    for i in range(data.clients):
        assert torch.equal(before[i], trainer.uploads[i]) == (i not in participants)
    torch.testing.assert_close(
        trainer.personal.flatten(1), trainer.weights @ trainer.uploads.flatten(1)
    )
    torch.testing.assert_close(trainer.personal.mean(0), model.prompts())
    torch.testing.assert_close(backbone.state_dict(), old_weights)
    original = model.prompts().detach().clone()
    rng = torch.random.get_rng_state()
    metrics = evaluate(model, trainer.personal, data, "val", batch_size=7)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert model.training and not backbone.training
    torch.testing.assert_close(model.prompts(), original)
    assert metrics["mae"] <= metrics["rmse"]
    assert metrics["mae_x100"] == metrics["mae"] * 100


@pytest.mark.parametrize("task", [1, 2])
def test_cli_round_trip(tmp_path, task):
    output = tmp_path / "fit"
    demo = ["--demo", "--device", "cpu"]
    args = arguments(
        [
            *demo,
            "--task",
            str(task),
            "--step",
            "6",
            "--batch-size",
            "7",
            "--output",
            str(output),
        ]
    )
    metrics = run(args)
    report = json.loads((output / "metrics.json").read_text())
    assert len(report["validation"]) == 2
    assert report["test"] == metrics
    restored = run(arguments([*demo, "--evaluate", str(output / "best.pt")]))
    assert restored == metrics
    with pytest.raises(FileExistsError):
        run(args)
    if task == 1:
        values, coords = load_data(None)
        np.save(tmp_path / "Percipition.npy", values.permute(2, 1, 0).numpy())
        np.save(tmp_path / "coords.npy", coords.numpy())
        prepared = ["--data", str(tmp_path / "Percipition.npy"), "--device", "cpu"]
        new_run = run(
            arguments(
                [
                    *prepared,
                    "--task",
                    "2",
                    "--backbone",
                    str(output / "backbone.pt"),
                    "--output",
                    str(tmp_path / "adapt"),
                    "--local-epochs",
                    "1",
                    "--rounds",
                    "1",
                    "--step",
                    "6",
                    "--protocol",
                    "submission",
                    "--raw-distances",
                ]
            )
        )
        assert math.isfinite(new_run["mae"])
        assert not (tmp_path / "adapt" / "backbone.pt").exists()
        np.save(tmp_path / "coords.npy", coords.flip(0).numpy())
        with pytest.raises(ValueError, match="coords"):
            run(arguments([*prepared, "--evaluate", str(output / "best.pt")]))


def test_task_selection_is_explicit_for_prepared_data():
    with pytest.raises(SystemExit):
        arguments(["--data", "observations.npz", "--task", "1"])
    with pytest.raises(SystemExit):
        arguments(["--demo", "--task", "2", "--target", "3"])
