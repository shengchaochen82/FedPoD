[← FedPoD](../README.md)

# Training and data guide

The [IJCAI paper](https://www.ijcai.org/proceedings/2024/0638.pdf) describes the two algorithms. [Appendices A and B](https://arxiv.org/pdf/2305.14244#page=8) describe the data and training schedule. This implementation simulates all clients in one process.

## Prepare one dataset

Each client needs 12 hourly variables and one latitude/longitude pair in degrees. Keep the client order consistent between the array and coordinates. The [loader](../fedpod/data.py) accepts two layouts.

| Input | Observations | Coordinates |
| :--- | :--- | :--- |
| MetePFL | `.npy` with shape `(12, hours, clients)` | Adjacent `coords.npy` with shape `(clients, 2)` |
| NumPy archive | `values` with shape `(clients, hours, 12)` | `coords` with shape `(clients, 2)` in the same archive |

To convert a gridded dataset with separate numeric axes, use the following example. Pass `order="lon_lat"` for a grid whose last two dimensions are longitude then latitude.

```python
import numpy as np
from fedpod.data import from_grid

values, coords = from_grid(
    np.load("grid.npy"),       # hours, variables, latitude, longitude
    np.load("latitude.npy"),
    np.load("longitude.npy"),
)
np.savez("weather.npz", values=values.numpy(), coords=coords.numpy())
```

**Task 1** predicts one variable. Choose `--target` according to the column order in the file. **Task 2** predicts all variables and takes no target index.

| Dataset | Table 8 order | Submitted grid order with two coordinate columns appended |
| :--- | ---: | ---: |
| AvePRE | 3 | 9 |
| SurTEMP | 3 | 9 |
| SurUPS | 8 | 10 |

These are zero-based indices. For SurUPS, the bold entry in Table 8 is downlink shortwave flux without aerosols, while Appendix A.2 describes an upstream longwave target. Select the physical variable you intend to forecast and check the metadata of your array.

### Time splits

- **Default**. The first half of each time series supplies 24-hour pretraining windows. The remaining hours are split 60/20/20 for training, validation and testing. Normalization uses the pretraining and training periods only. No window crosses a split boundary. Bounded gaps of one or two hours are interpolated. Other missing values are filled with zero before normalization. The loader prevents interpolation from using a future target at the forecast boundary.
- **`--protocol submission`**. For comparisons with the original preprocessing, use finite arrays. It standardizes the full series by client and variable, takes the first half of the sliding windows for pretraining, and divides the rest 60/20/20 in train, test, validation order. Each supervised split drops its final 24 window starts. Full-series statistics include future observations and the first two periods share 23 hours.

## Training settings

| Stage | Full run |
| :--- | :--- |
| Encoder | 4 layers, 8 heads, 256-wide feedforward block, ReLU, GroupNorm, learned positions, dropout 0.3 |
| [Masked pretraining](../fedpod/training.py) | 20 rounds, 20 local epochs, 50% participation, FedAvg, Adam at 0.001 |
| Masking | Per-variable geometric runs, 15% masked, mean run length 3, masked MSE |
| Local adaptation | 50 rounds, 25 local epochs, 30% participation, batch size 256, AdamW at 0.01, weight decay 0.0001 |
| Prompt regularization | Equation 6 with ξ = 0.7 and τ = 0.3. All other clients are neighbors at subgraph step 1. |
| Graph update | 40 SGD steps at 0.001 per round, α = 0.99 |
| Selection | Lowest validation MAE, checked every 10 rounds and after the final round |

The submitted TSFormerB checkpoints use **128** embedding dimensions, the default for full runs. Set `--width 256` for Table 9. Supply `--backbone path/to/encoder.pth` to load TSFormerB weights or a saved `backbone.pt`. Reuse weights only with matching input columns, scaling and training periods.

### From a local forecast to the next round

1. [The client](../fedpod/model.py) freezes the encoder, including dropout. Each new temporal or variable block adds a reconstruction from the frozen encoder conditioned on the preceding blocks. Use `--step` for both axes or override the variable axis with `--variable-step`. The model combines both outputs with learned weights and jointly normalizes the prompts, coordinates and observations before projection. A linear head predicts a single variable. Task 2 uses the multivariate reconstruction directly.
2. Each client shares one set of prompt matrices across examples, so predictions are independent of batch order. This changes the trainable parameter count from the batch-indexed submission. The spatial prompt has two columns and travels zero-padded alongside the other prompts. The local objective keeps gradients on the current prompts and fixes the global, personalized and neighboring references throughout a round.
3. [The server](../fedpod/graph.py) keeps the last upload from each inactive client. It fits gated attention graphs for all prompts, temporal and variable prompts together, and spatial prompts alone. It uses the spatial view for the spatial graph as specified in Section 4. Equation 9 combines these views with the geographic graph.
4. By default, a Gaussian kernel converts Euclidean and Haversine distances to similarities with the mean pairwise distance as the scale. The temporal and variable view uses rescaled cosine similarity. This gives nearby clients stronger targets. Use `--raw-distances` to compare the submitted distance targets and off-diagonal cosine scores. The graph produces a new prompt set per client. Their mean becomes the global reference. Shared layers use sample-weighted averaging of the participants.

## Evaluation

`best.pt` contains the forecast model, personalized prompts, coordinates, normalization statistics and configuration. Keep it local if station locations are sensitive. Use the same inputs and ordering with `--evaluate`. Evaluation uses the batch size saved in the checkpoint. Set `--batch-size` to override it. The evaluator pools errors over all target values before taking the RMSE square root. It records standardized MAE and RMSE alongside their 100× display values.

```bash
python -m fedpod --data weather.npz --task 2 --output runs/weather
python -m fedpod --data weather.npz --evaluate runs/weather/best.pt
```

Run the tests from the repository root.

```bash
python -m pip install pytest
python -m pytest -q
```

The [banner](fedpod.svg) uses [Natural Earth river data](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-rivers-lake-centerlines/). The contours and station markers are illustrative. The two points at 36.59° N, 90.45° W and 37.27° N, 87.93° W are about 236 km apart by the Haversine formula.
