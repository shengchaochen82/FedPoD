![FedPoD · IJCAI 2024 — two illustrative locations 236 km apart in the AvePRE region](docs/fedpod.svg)

<p align="center">
  <strong>Federated Prompt Learning for<br>
  Weather Foundation Models on Devices</strong>
</p>
<p align="center">
  Shengchao&nbsp;Chen, Guodong&nbsp;Long, Tao&nbsp;Shen, Jing&nbsp;Jiang,&nbsp;and&nbsp;Chengqi&nbsp;Zhang
</p>
<p align="center">
  <a href="https://www.ijcai.org/proceedings/2024/638">Paper</a> ·
  <a href="https://arxiv.org/abs/2305.14244">arXiv</a> ·
  <a href="#results">Results</a> ·
  <a href="#code">Code</a> ·
  <a href="#data">Data</a> ·
  <a href="#citation">Citation</a>
</p>

This is the official repository for **FedPoD**. Each weather station adapts a frozen Transformer to local conditions using temporal, inter-variable and spatial prompts. The server measures distances between stations from their latitude and longitude, then combines that geographic information with the learned prompts to personalize each forecast.

<details>
<summary>Explore the FedPoD framework</summary>

1. [Adaptive prompt tuning](fedpod/model.py) refines prompts along the time and variable axes, then combines them with location information.
2. [Local training](fedpod/training.py) balances forecast error with three penalties that compare local prompts to global, personalized and neighboring prompts.
3. [Dynamic graph modeling](fedpod/graph.py) updates the connections between stations and returns personalized prompts for the next round.

[View the conference poster](IJCAI_Poster_New.pdf) · [Read the implementation notes](docs/implementation.md)

</details>

## Results

Given **12 hours of observations**, FedPoD forecasts the next **12 hours** for one variable (Task 1) or all 12 variables (Task 2). [Table 2 of the IJCAI 2024 paper](https://www.ijcai.org/proceedings/2024/0638.pdf#page=6) reports MAE / RMSE × 100. Lower is better.

| Dataset | Task 1 ↓ | Task 2 ↓ |
| :--- | ---: | ---: |
| AvePRE | 23.7 / 32.9 | 44.3 / 65.5 |
| SurTEMP | 35.7 / 55.0 | 51.4 / 71.2 |
| SurUPS | 43.9 / 62.5 | 45.2 / 63.9 |

## Code

Use Python 3.10 or later. Run the following commands from the repository root to try both tasks on four simulated stations.

```bash
python -m pip install -r requirements.txt
python -m fedpod --demo --task 1
python -m fedpod --demo --task 2
```

Each demo runs masked pretraining, two federated rounds and a held-out evaluation. The run directory under `runs/` contains the configuration, checkpoints and `metrics.json`.

<details>
<summary>Train on weather data and reuse an encoder</summary>

Prepare the [data](#data) first. These examples assume AvePRE columns follow Table 8 in the appendix.

```bash
python -m fedpod --data data/avepre/Percipition.npy --task 1 --target 3 \
  --output runs/avepre-t1

python -m fedpod --data data/avepre/Percipition.npy --task 2 \
  --backbone runs/avepre-t1/backbone.pt --output runs/avepre-t2

python -m fedpod --data data/avepre/Percipition.npy \
  --evaluate runs/avepre-t2/best.pt
```

The first command pretrains the encoder. The second reuses it, and the third evaluates the checkpoint with the lowest validation MAE. Run `python -m fedpod --help` for all options.

</details>

## Data

FedPoD uses the same [NASA datasets as MetePFL](https://github.com/shengchaochen82/MetePFL#data). [Appendix A.2 and Table 8](https://arxiv.org/pdf/2305.14244#page=8) give the geographic bounds, dates and variables.

| Dataset | Sites | MetePFL array |
| :--- | ---: | :--- |
| AvePRE | 88 | `Percipition.npy` |
| SurTEMP | 525 | `Surface_temp.npy` |
| SurUPS | 238 | `Upstream_flux.npy` |

Place each array `(12, hours, stations)` in its own directory with a numeric `coords.npy` of shape `(stations, 2)`. Each row gives **latitude, longitude** in degrees, in the same station order as the weather array.

For Task 1, pass the zero-based column index with `--target`. Check the variable order in your array before training. See the [data formats and training settings](docs/implementation.md) for NPZ input, target selection and checkpoint compatibility.

## Citation

```bibtex
@inproceedings{chen2024federated,
  title     = {Federated Prompt Learning for Weather Foundation Models on Devices},
  author    = {Chen, Shengchao and Long, Guodong and Shen, Tao and
               Jiang, Jing and Zhang, Chengqi},
  booktitle = {Proceedings of the Thirty-Third International Joint Conference
               on Artificial Intelligence, {IJCAI-24}},
  pages     = {5772--5780},
  year      = {2024},
  doi       = {10.24963/ijcai.2024/638}
}
```

**Contact** · [shengchao.chen.uts@gmail.com](mailto:shengchao.chen.uts@gmail.com)
