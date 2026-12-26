import numpy as np
import pytest
import torch

from fedpod.data import WeatherData, from_grid, load_data


def test_demo_is_reproducible_and_does_not_reset_global_rng():
    state = torch.random.get_rng_state()
    values, coords = load_data(None)
    assert torch.equal(state, torch.random.get_rng_state())
    assert values.shape == (4, 336, 12)
    assert coords.shape == (4, 2)
    torch.testing.assert_close(values, load_data(None, seed=42)[0])
    assert not torch.equal(values, load_data(None, seed=43)[0])
    data = WeatherData(values, coords)
    assert (data.clients, data.variables, data.outputs) == (4, 12, 12)
    loader = torch.utils.data.DataLoader(data.dataset(0, "pretrain"), batch_size=3)
    assert next(iter(loader)).shape == (3, 24, 12)
    for split in ("train", "val", "test"):
        x, y = data.dataset(0, split)[0]
        assert x.shape == y.shape == (12, 12)


def test_npz_cast_and_validation(tmp_path):
    path = tmp_path / "hourly.npz"
    values = np.arange(300).reshape(1, 150, 2)
    np.savez(path, values=values, coords=[[35.5, -80.0]])
    x, coords = load_data(path)
    assert x.dtype == coords.dtype == torch.float32
    assert x.device.type == coords.device.type == "cpu"
    torch.testing.assert_close(x, torch.tensor(values, dtype=torch.float32))
    torch.testing.assert_close(coords, torch.tensor([[35.5, -80.0]]))
    np.savez(path, values=values)
    with pytest.raises(ValueError, match="coords"):
        load_data(str(path))


@pytest.mark.parametrize("protocol", ["chronological", "submission"])
def test_metepfl_array_and_directory(tmp_path, protocol):
    values, coords = load_data(None)
    path = tmp_path / "Percipition.npy"
    np.save(path, values.numpy().transpose(2, 1, 0).copy())
    with pytest.raises(ValueError, match="coords.npy"):
        load_data(path)
    np.save(tmp_path / "coords.npy", coords.numpy())
    for source in (path, tmp_path):
        raw, positions = load_data(source)
        torch.testing.assert_close(raw, values)
        torch.testing.assert_close(positions, coords)
        data = WeatherData(raw, positions, protocol=protocol)
        for split in ("pretrain", "train", "val", "test"):
            assert len(data.dataset(0, split)) > 0
    np.save(tmp_path / "Surface_temp.npy", values.numpy().transpose(2, 1, 0))
    with pytest.raises(ValueError, match="single MetePFL"):
        load_data(tmp_path)
    torch.testing.assert_close(load_data(path)[0], values)
    np.save(tmp_path / "coords.npy", np.array([[None]], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_data(path)


@pytest.mark.parametrize("order", ["lat_lon", "lon_lat"])
def test_from_grid_preserves_cell_order(order):
    lat, lon = np.array([34, 35]), np.array([-90, -88, -86])
    grid = np.arange(300 * 2 * 2 * 3).reshape(300, 2, 2, 3)
    if order == "lon_lat":
        grid = grid.swapaxes(2, 3)
    values, coords = from_grid(grid, lat, lon, order=order)
    assert values.shape == (6, 300, 2)
    assert coords.shape == (6, 2)
    assert values.dtype == coords.dtype == torch.float32
    for i, j in np.ndindex(grid.shape[2:]):
        idx = i * grid.shape[3] + j
        location = [lat[i], lon[j]] if order == "lat_lon" else [lat[j], lon[i]]
        assert coords[idx].tolist() == location
        np.testing.assert_array_equal(values[idx].numpy(), grid[:, :, i, j])


@pytest.mark.parametrize("target", [None, 1])
def test_task_columns_split_boundaries_and_original_units(target):
    values = torch.arange(2 * 300 * 3).reshape(2, 300, 3).float()
    values[1, :, 1] *= 2
    raw = values.clone()
    data = WeatherData(values, torch.zeros(2, 2), target=target)
    torch.testing.assert_close(values, raw)
    torch.testing.assert_close(data.mean, raw[:, :240].mean(1))
    torch.testing.assert_close(data.std, raw[:, :240].std(1, correction=0))
    columns = slice(None) if target is None else slice(1, 2)
    for client in (0, 1):
        pretrain = data.dataset(client, "pretrain")
        assert pretrain.shape == (127, 24, 3)
        torch.testing.assert_close(
            pretrain[-1] * data.std[client] + data.mean[client], raw[client, 126:150]
        )
        for split, start, end in (
            ("train", 150, 240),
            ("val", 240, 270),
            ("test", 270, 300),
        ):
            windows = data.dataset(client, split)
            assert len(windows) == end - start - 24 + 1
            x, y = windows[0]
            assert x.shape == (12, 3)
            assert y.shape == (12, 3 if target is None else 1)
            x = x * data.std[client] + data.mean[client]
            torch.testing.assert_close(x, raw[client, start : start + 12])
            ends = torch.stack([y, windows[-1][1]])
            expected = torch.stack(
                [
                    raw[client, start + 12 : start + 24, columns],
                    raw[client, end - 12 : end, columns],
                ]
            )
            torch.testing.assert_close(data.denormalize(ends, client), expected)
            with pytest.raises(IndexError):
                windows[len(windows)]


def test_submission_matches_full_series_scaling_and_supervised_indices():
    values, coords = load_data(None)
    values[0, :, 2] = 17
    data = WeatherData(values, coords, protocol="submission", target=9)
    raw = values[0].numpy()
    normalized = (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-6)
    reference = np.stack([normalized[i : i + 24] for i in range(313)])
    np.testing.assert_allclose(data.dataset(0, "pretrain").numpy(), reference[:156])
    # Of 313 starts, reserve 156 for pretraining. Cut the remaining 157
    # at 94 and 125, then remove 24 starts per supervised block.
    for split, start, end in (
        ("train", 156, 226),
        ("test", 250, 257),
        ("val", 281, 289),
    ):
        dataset = data.dataset(0, split)
        assert len(dataset) == end - start
        for offset, (x, y) in enumerate(dataset):
            expected = reference[start + offset]
            np.testing.assert_allclose(x.numpy(), expected[:12])
            np.testing.assert_allclose(y.numpy(), expected[12:, 9:10])
    values[0, 5, 2] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        WeatherData(values, coords, protocol="submission")


def test_imputation_is_per_variable_and_split_local():
    values = torch.arange(1, 401).float()[None, :, None].repeat(1, 1, 2)
    block = values[0, 320:360, 0]
    block[[0, 2, 4, 5, -1]] = torch.nan
    block[7:10] = torch.nan
    block[11:24] = torch.nan
    data = WeatherData(values, torch.zeros(1, 2), window=1, horizon=1)
    windows = data.dataset(0, "val")
    actual = torch.cat([windows[0][0], *(y for _, y in windows)])
    expected = torch.arange(321, 361).float()[:, None].repeat(1, 2)
    expected[[0, -1], 0] = 0
    expected[7:10, 0] = 0
    expected[11:24, 0] = 0
    torch.testing.assert_close(data.denormalize(actual, 0), expected)


def test_interpolation_does_not_copy_future_readings_into_a_forecast():
    values = torch.ones(1, 300, 2)
    values[0, 250:252, 0] = torch.nan
    values[0, 251, 1] = torch.nan
    values[0, 252] = 19
    data = WeatherData(values, torch.zeros(1, 2))
    x, y = data.dataset(0, "val")[0]
    torch.testing.assert_close(data.std, torch.ones(1, 2))
    torch.testing.assert_close(
        data.denormalize(x[-2:], 0), torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(data.denormalize(y[0], 0), torch.tensor([19.0, 19.0]))
    later, _ = data.dataset(0, "val")[1]
    torch.testing.assert_close(
        data.denormalize(later[-2], 0), torch.tensor([13.0, 10.0])
    )


@pytest.mark.parametrize(
    "values, coords, kwargs, error",
    [
        (torch.ones(3, 120), [[0, 0]], {}, "values"),
        (torch.ones(2, 120, 1), [[0, 0]], {}, "coords"),
        (torch.ones(1, 120, 1), [[91, 0]], {}, "latitude"),
        (torch.ones(1, 120, 1), [[0, float("nan")]], {}, "longitude"),
        (torch.ones(1, 114, 1), [[0, 0]], {}, "split"),
        (torch.ones(1, 150, 1), [[0, 0]], {"target": 1}, "target"),
        (torch.ones(1, 150, 1), [[0, 0]], {"window": 0}, "window"),
        (torch.ones(1, 300, 1), [[0, 0]], {"protocol": "other"}, "protocol"),
    ],
)
def test_bad_inputs(values, coords, kwargs, error):
    with pytest.raises(ValueError, match=error):
        WeatherData(values, torch.tensor(coords), **kwargs)
