import pytest
import torch

from fedpod.model import FoundationModel, PromptForecaster, load_foundation


def test_pretraining_reconstruction_and_gradients():
    encoder = FoundationModel(variables=3, window=6, width=16, heads=2, layers=1)
    x = torch.randn(2, 12, 3)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 1:4, 0] = True
    out = encoder(x.masked_fill(mask, 0))
    assert out.shape == x.shape
    (out[mask] - x[mask]).square().mean().backward()
    assert encoder.pos_enc.pe.grad[6:].abs().sum() > 0
    assert encoder.project_inp.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("legacy", [False, True])
def test_load_foundation(tmp_path, legacy):
    if legacy:
        encoder = FoundationModel(variables=12, window=12, width=128)
        checkpoint = {"epoch": 1, "state_dict": encoder.state_dict()}
    else:
        encoder = FoundationModel(3, 6, width=32, heads=4, layers=2, dropout=0.1)
        checkpoint = {"config": encoder.config, "state_dict": encoder.state_dict()}
    encoder.eval()
    path = tmp_path / "encoder.pth"
    torch.save(checkpoint, path)
    loaded = load_foundation(path)
    assert not loaded.training
    assert loaded.config == encoder.config
    assert loaded.transformer_encoder.layers[0].norm1.num_groups == 16
    assert loaded.pos_enc.pe.size(0) == 2 * loaded.window
    x = torch.randn(2, 2 * loaded.window, loaded.variables)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), encoder(x))


def test_load_foundation_rejects_missing_weights(tmp_path):
    path = tmp_path / "incomplete.pth"
    torch.save({"epoch": 1}, path)
    with pytest.raises(ValueError, match="state_dict"):
        load_foundation(path)


@pytest.mark.parametrize("outputs", [1, 3])
def test_prompt_updates_leave_encoder_frozen(outputs):
    torch.manual_seed(1)
    encoder = FoundationModel(variables=3, window=6, width=16, heads=2, layers=1)
    model = PromptForecaster(encoder, horizon=5, outputs=outputs, step=2).train()
    assert not encoder.training
    x = torch.randn(2, 6, 3)
    pred = model(x, torch.tensor([41.0, -80.0]))
    assert pred.shape == (2, 5, outputs)
    assert not torch.allclose(pred, model(x, torch.tensor([1.0, 20.0])))
    pred.square().mean().backward()
    for param in encoder.parameters():
        assert not param.requires_grad and param.grad is None
    for param in (*model.prompt_parameters(), model.wt, model.wv):
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


@pytest.mark.parametrize("step", [1, 2, 3, 4, 6, 12])
def test_progressive_prompt_blocks_on_both_axes(step):
    encoder = FoundationModel(12, 12, width=16, heads=2, layers=1)
    model = PromptForecaster(encoder, horizon=12, outputs=12, step=step)
    assert isinstance(model.head, torch.nn.Identity)
    inputs = []
    hook = encoder.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    x = torch.randn(1, 12, 12)
    with torch.no_grad():
        out = model(x, torch.tensor([0.0, 0.0]))
    hook.remove()
    lengths = list(range(12 + step, 25, step))
    assert [s.size(1) for s in inputs] == lengths + lengths + [12]
    torch.testing.assert_close(inputs[0][:, :12], x)
    torch.testing.assert_close(inputs[len(lengths)][:, :12], x.transpose(1, 2))
    assert out.shape == (1, 12, 12)


def test_prompt_exchange_preserves_parameters_and_autograd():
    encoder = FoundationModel(3, 6, width=16, heads=2, layers=1)
    model = PromptForecaster(encoder, horizon=5, outputs=1, step=2)
    params = model.prompt_parameters()
    incoming = torch.randn(3, 6, 3)
    model.load_prompts_(incoming)
    incoming[2, :, 2:] = 0
    torch.testing.assert_close(model.prompts(), incoming)
    model.prompts().square().sum().backward()
    for param, value in zip(params, incoming):
        torch.testing.assert_close(param.grad, 2 * value[:, : param.size(1)])
    with pytest.raises(ValueError):
        model.load_prompts_(incoming[:2])


def test_client_predictions_are_independent_of_batch_order():
    encoder = FoundationModel(3, 6, width=16, heads=2, layers=1)
    model = PromptForecaster(encoder, horizon=6, outputs=1, step=2).eval()
    x = torch.randn(3, 6, 3)
    coords = torch.tensor([35.0, -90.0])
    with torch.no_grad():
        predictions = model(x, coords)
        torch.testing.assert_close(model(x[1:2], coords), predictions[1:2])
        torch.testing.assert_close(model(x.flip(0), coords), predictions.flip(0))
