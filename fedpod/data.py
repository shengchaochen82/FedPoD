"""Hourly sensor data and chronological windows for the two FedPoD tasks."""

from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


def _check_shapes(values: Tensor, coords: Tensor) -> None:
    if values.ndim != 3 or min(values.shape) == 0:
        raise ValueError("values must have nonempty shape [clients, hours, variables]")
    if coords.shape != (values.shape[0], 2):
        raise ValueError("coords must contain [latitude, longitude] for each client")
    if (
        not torch.isfinite(coords).all()
        or (coords.abs() > torch.tensor([90, 180])).any()
    ):
        raise ValueError(
            "Expected finite latitude in [-90, 90] and longitude in [-180, 180]"
        )


def load_data(path: str | Path | None, *, seed: int = 42) -> tuple[Tensor, Tensor]:
    """Read a packaged NPZ, a MetePFL NPY file, or generate synthetic observations.

    NPZ stores values [clients, hours, variables] and coords [clients, 2].
    For a MetePFL array [variables, hours, clients], pass its .npy path or
    a directory containing one such array. Place a numeric coords.npy beside
    it in the same client order, with latitude and longitude in degrees.
    """
    if path is None:
        rng = torch.Generator().manual_seed(seed)
        coords = torch.tensor(
            [[35.0, -90.0], [35.2, -90.1], [37.5, -87.0], [37.7, -87.1]]
        )
        hour = torch.arange(336)[None, :, None]
        phase = torch.arange(12)[None, None, :] * 0.3
        location = torch.arange(4)[:, None, None] * 0.4
        daily = torch.sin(hour * (2 * torch.pi / 24) + phase + location)
        trend = 0.5 * torch.cos(hour * (2 * torch.pi / 72) + location)
        noise = torch.randn(4, 336, 12, generator=rng) * 0.1
        return (daily + trend + noise).float(), coords.float()

    path = Path(path)
    if path.is_dir():
        files = [
            p for p in path.glob("*.npy") if p.name != "coords.npy" and p.is_file()
        ]
        if len(files) != 1:
            raise ValueError(
                "Pass a single MetePFL .npy file when the directory "
                "does not contain exactly one data array"
            )
        path = files[0]
    if path.suffix.lower() == ".npy":
        coord_path = path.with_name("coords.npy")
        if path == coord_path or not coord_path.is_file():
            raise ValueError(
                "MetePFL input needs a data .npy file and a separate coords.npy"
            )
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 3:
            raise ValueError(
                "MetePFL input must have shape [variables, hours, clients]"
            )
        values = torch.from_numpy(raw.astype(np.float32, copy=False)).permute(2, 1, 0)
        coords = torch.from_numpy(
            np.load(coord_path, allow_pickle=False).astype(np.float32, copy=False)
        )
        _check_shapes(values, coords)
        return values, coords

    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise TypeError("Expected an NPZ archive with 'values' and 'coords'")
    with archive:
        if not {"values", "coords"}.issubset(archive.files):
            raise ValueError("The NPZ archive must contain both 'values' and 'coords'")
        values = torch.from_numpy(archive["values"].astype(np.float32, copy=False))
        coords = torch.from_numpy(archive["coords"].astype(np.float32, copy=False))
    _check_shapes(values, coords)
    return values, coords


def from_grid(
    values: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    order: str = "lat_lon",
) -> tuple[Tensor, Tensor]:
    """Flatten numeric [hours, variables, lat, lon] grids into one client per cell.

    Pass separate 1D coordinate arrays in degrees. Use order='lon_lat' for
    grids with the spatial axes reversed. Clients follow the original grid's
    row-major order. Coordinates always come back as latitude, longitude.
    """
    grid = torch.as_tensor(values, dtype=torch.float32, device="cpu")
    lat = torch.as_tensor(latitudes, dtype=torch.float32, device="cpu")
    lon = torch.as_tensor(longitudes, dtype=torch.float32, device="cpu")
    if order not in ("lat_lon", "lon_lat"):
        raise ValueError("order must be 'lat_lon' or 'lon_lat'")
    axes = (lat, lon) if order == "lat_lon" else (lon, lat)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("latitudes and longitudes must be one-dimensional")
    if grid.ndim != 4 or grid.shape[2:] != (len(axes[0]), len(axes[1])):
        raise ValueError("Grid shape does not match the coordinate axes")
    coords = torch.cartesian_prod(*axes)
    if order == "lon_lat":
        coords = coords.flip(1)
    series = grid.flatten(2).permute(2, 0, 1)
    _check_shapes(series, coords)
    return series, coords


def _intervals(hours: int, width: int, protocol: str) -> dict[str, slice]:
    """Map each split to a slice of raw hours, ready for stride-one windows."""
    if protocol == "chronological":
        halfway = hours // 2
        train_end = halfway + (hours - halfway) * 3 // 5
        val_end = halfway + (hours - halfway) * 4 // 5
        intervals = {
            "pretrain": slice(0, halfway),
            "train": slice(halfway, train_end),
            "val": slice(train_end, val_end),
            "test": slice(val_end, hours),
        }
    elif protocol == "submission":
        # The original runner partitions window starts, then constructs each
        # supervised loader with range(len(split) - width). A block [a, b)
        # therefore uses raw hours [a, b - 1), with b - a - width windows.
        count = hours - width + 1
        halfway = count // 2
        train_end = halfway + (count - halfway) * 3 // 5
        test_end = halfway + (count - halfway) * 4 // 5
        intervals = {
            "pretrain": slice(0, halfway + width - 1),
            "train": slice(halfway, train_end - 1),
            "test": slice(train_end, test_end - 1),
            "val": slice(test_end, count - 1),
        }
    else:
        raise ValueError("protocol must be 'chronological' or 'submission'")
    if any(s.stop - s.start < width for s in intervals.values()):
        raise ValueError(f"Each split must contain at least one {width}-hour window")
    return intervals


def _fill_gaps(series: Tensor) -> Tensor | None:
    """Fill one client's split in place and return the original missing mask.

    Appendix A.2 specifies interpolation for 1–2 hours and zeros beyond 12.
    We also use zero for unspecified 3–12 hour gaps and unbounded edge gaps.
    Each variable is treated independently. Nonfinite readings count as missing.
    """
    missing = ~torch.isfinite(series)
    if not missing.any():
        return None
    series[missing] = 0
    for length in (1, 2):
        if len(series) < length + 2:
            break
        spans = missing.unfold(0, length + 2, 1)
        bounded = ~spans[..., 0] & ~spans[..., -1] & spans[..., 1:-1].all(-1)
        t, v = bounded.nonzero(as_tuple=True)
        left, right = series[t, v], series[t + length + 1, v]
        for step in range(1, length + 1):
            series[t + step, v] = torch.lerp(left, right, step / (length + 1))
    return missing


class _Windows(Dataset):
    """Slice overlapping windows on demand from a single normalized time series."""

    def __init__(
        self,
        series: Tensor,
        missing: Tensor | None,
        zero: Tensor,
        window: int,
        horizon: int,
        columns: slice,
    ):
        # Views share the normalized series. Indexing with a batch of starts
        # gathers only the requested histories and target columns.
        windows = series.unfold(0, window + horizon, 1).transpose(1, 2)
        self.history = windows[:, :window]
        self.targets = windows[:, window:, columns]
        self.zero = zero
        self.trailing = self.previous = None
        if missing is not None:
            self.trailing = missing[window - 1 : -horizon]
            if window > 1:
                self.previous = self.trailing & missing[window - 2 : -horizon - 1]

    def __len__(self) -> int:
        return len(self.history)

    def __getitem__(self, index: int | list[int]) -> tuple[Tensor, Tensor]:
        x = self.history[index]
        if self.trailing is not None:
            # At the forecast boundary, interpolation of a one- or two-hour
            # gap could use the first target. Never modify an overlapping view.
            if not isinstance(index, list):
                x = x.clone()
            x[..., -1, :] = torch.where(self.trailing[index], self.zero, x[..., -1, :])
            if self.previous is not None:
                x[..., -2, :] = torch.where(
                    self.previous[index], self.zero, x[..., -2, :]
                )
        return x, self.targets[index]


class WeatherData:
    """Create pretraining and forecasting windows for each client.

    Inputs have shape [clients, hours, variables]. For Task 1, set target to
    the zero-based output column (3, 3, 8 in Table 8 order for AvePRE, SurTEMP,
    SurUPS, or 9, 9, 10 for the submission arrays with location enabled).
    For Task 2, leave target=None. Both tasks use all input variables.

    Chronological mode reserves the first half of the hours for pretraining
    and splits the rest 60/20/20 for training, validation and testing. Only
    pretraining and training hours contribute to normalization.

    Submission mode mirrors the supervised runner: it normalizes all hours,
    reserves the first half of the windows for pretraining, splits the rest
    60/20/20 in train/test/validation order, and trims one window length of
    starts from each supervised block. Pretraining and training share up to
    window + horizon - 1 hours, and full-series statistics leak future data.
    Use this protocol only for comparison with the original implementation.
    """

    def __init__(
        self,
        values: Tensor,
        coords: Tensor,
        *,
        window: int = 12,
        horizon: int = 12,
        target: int | None = None,
        protocol: str = "chronological",
    ):
        values = torch.as_tensor(values, dtype=torch.float32, device="cpu").detach()
        self.coords = torch.as_tensor(
            coords, dtype=torch.float32, device="cpu"
        ).detach()
        _check_shapes(values, self.coords)
        self.clients, hours, self.variables = values.shape
        if any(not isinstance(n, Integral) or n < 1 for n in (window, horizon)):
            raise ValueError("window and horizon must be positive integers")
        if target is not None and (
            not isinstance(target, Integral) or not 0 <= target < self.variables
        ):
            raise ValueError(
                f"target must be a column index from 0 to {self.variables - 1}"
            )
        self.outputs = self.variables if target is None else 1
        self._columns = slice(None) if target is None else slice(target, target + 1)
        width = window + horizon
        splits = _intervals(hours, width, protocol)
        self.protocol = protocol
        self.mean = torch.empty(self.clients, self.variables, dtype=torch.float32)
        self.std = torch.empty_like(self.mean)
        self._datasets: dict[str, list[Tensor | _Windows]] = {
            name: [] for name in splits
        }
        for client in range(self.clients):
            series = values[client].clone(memory_format=torch.contiguous_format)
            if protocol == "submission":
                if not torch.isfinite(series).all():
                    raise ValueError(
                        "The submission protocol requires finite, preprocessed data"
                    )
                raw = series.numpy()
                mean = torch.from_numpy(raw.mean(axis=0))
                std = torch.from_numpy(raw.std(axis=0) + 1e-6)
                masks = {}
            else:
                masks = {name: _fill_gaps(series[s]) for name, s in splits.items()}
                train = series[: splits["train"].stop]
                std, mean = torch.std_mean(train, dim=0, correction=0)
                std[std == 0] = 1
            self.mean[client], self.std[client] = mean, std
            series.sub_(mean).div_(std)
            zero = -mean / std
            for name, interval in splits.items():
                part = series[interval]
                if name == "pretrain":
                    self._datasets[name].append(
                        part.unfold(0, width, 1).transpose(1, 2)
                    )
                else:
                    self._datasets[name].append(
                        _Windows(
                            part, masks.get(name), zero, window, horizon, self._columns
                        )
                    )

    def dataset(self, client: int, split: str) -> Dataset | Tensor:
        """Return full windows for pretrain or (history, forecast) for other splits."""
        if split not in self._datasets:
            raise ValueError("split must be 'pretrain', 'train', 'val', or 'test'")
        if not 0 <= client < self.clients:
            raise IndexError(client)
        return self._datasets[split][client]

    def denormalize(self, y: Tensor, client: int) -> Tensor:
        """Restore a client's predictions or targets to their original units."""
        if not 0 <= client < self.clients:
            raise IndexError(client)
        if y.shape[-1] != self.outputs:
            raise ValueError(f"Expected {self.outputs} output variables")
        return y * self.std[client, self._columns].to(y) + self.mean[
            client, self._columns
        ].to(y)
