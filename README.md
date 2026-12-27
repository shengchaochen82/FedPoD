[![FedPoD · IJCAI 2024 — two illustrative locations 236 km apart in the AvePRE region](docs/fedpod.svg)](https://www.ijcai.org/proceedings/2024/638)

<p align="center">
  <strong>Federated Prompt Learning for Weather Foundation Models on Devices</strong><br>
  Shengchao&nbsp;Chen, Guodong&nbsp;Long, Tao&nbsp;Shen, Jing&nbsp;Jiang, and Chengqi&nbsp;Zhang
</p>

<p align="center">
  <a href="https://www.ijcai.org/proceedings/2024/0638.pdf"><strong>Paper</strong></a> ·
  <a href="https://arxiv.org/abs/2305.14244">arXiv</a> ·
  <a href="IJCAI_Poster_New.pdf">Poster</a> ·
  <a href="#code">Run the demo</a> ·
  <a href="#results">Results</a> ·
  <a href="#data">Data</a> ·
  <a href="#citation">Cite</a>
</p>

**FedPoD** uses the **distance between weather stations** to personalize forecasts. Each station learns temporal, inter-variable and spatial prompts for a frozen Transformer. The server combines these learned relationships with great-circle distances computed from latitude and longitude.

![Stations supply observations and coordinates. Three prompt graphs and a geographic graph produce a personalized update.](docs/method.svg)

## Code

With **Python 3.10+**, run both tasks from the repository root. The demos simulate four stations using synthetic observations and require no external data.

```bash
python -m pip install -r requirements.txt
python -m fedpod --demo --task 1
python -m fedpod --demo --task 2
```

Each run pretrains a small encoder, completes two federated rounds and evaluates the best checkpoint. Open `runs/<timestamp>/metrics.json` for the validation history and test scores.

<details>
<summary>Train on weather data, reuse the encoder and evaluate a checkpoint</summary>

Prepare [AvePRE](#data) first. This example assumes the variable order in Table 8 of the appendix. Use a fresh output directory for each training run.

```bash
python -m fedpod --data data/avepre/Percipition.npy --task 1 --target 3 \
  --output runs/avepre-t1

python -m fedpod --data data/avepre/Percipition.npy --task 2 \
  --backbone runs/avepre-t1/backbone.pt --output runs/avepre-t2

python -m fedpod --data data/avepre/Percipition.npy \
  --evaluate runs/avepre-t2/best.pt
```

The first command saves the pretrained encoder. The second reuses it for Task 2. The third loads the checkpoint with the lowest validation MAE and uses its saved batch size unless you pass `--batch-size`.

</details>

<details>
<summary>Follow one communication round</summary>

1. [Prompt tuning](fedpod/model.py) refines prompts along the time and variable axes, then combines them with location information.
2. [Local training](fedpod/training.py) balances forecast error with penalties that compare local prompts to global, personalized and neighboring prompts.
3. [Graph aggregation](fedpod/graph.py) learns three views of the uploaded prompts and uses station distances to compute a new prompt set for each client.

See the [training settings](docs/implementation.md#training-settings) for the encoder widths, masking schedule, graph targets and original checkpoint format.

</details>

## Results

Given **12 hours of observations**, FedPoD forecasts the **next 12 hours**. Task 1 predicts a single variable. Task 2 predicts all 12. [Table 2 of the paper](https://www.ijcai.org/proceedings/2024/0638.pdf#page=6) reports **MAE / RMSE × 100**. Lower is better for both metrics.

| Dataset | Task 1 | Task 2 |
| :--- | ---: | ---: |
| AvePRE | 23.7 / 32.9 | 44.3 / 65.5 |
| SurTEMP | 35.7 / 55.0 | 51.4 / 71.2 |
| SurUPS | 43.9 / 62.5 | 45.2 / 63.9 |

## Data

FedPoD uses the [MetePFL weather arrays](https://github.com/shengchaochen82/MetePFL#data) plus one **latitude, longitude** pair per station. Keep each dataset in its own directory.

```text
data/avepre/
├── Percipition.npy   (12, hours, stations)
└── coords.npy        (stations, 2)
```

Row `i` of `coords.npy` must describe station `i` on the last axis of the weather array. Supply both coordinates in degrees.

| Dataset and sites | Weather file |
| :--- | :--- |
| AvePRE (88) | `Percipition.npy` |
| SurTEMP (525) | `Surface_temp.npy` |
| SurUPS (238) | `Upstream_flux.npy` |

For Task 1, set `--target` to the zero-based index of the desired variable in your file. Check the [target columns and NPZ format](docs/implementation.md#prepare-one-dataset) against [Appendix A.2 and Table 8](https://arxiv.org/pdf/2305.14244#page=8).

[Training guide](docs/implementation.md) · [Time splits](docs/implementation.md#time-splits) · [Evaluation](docs/implementation.md#evaluation)

## Citation

[IJCAI 2024 · pp. 5772–5780](https://doi.org/10.24963/ijcai.2024/638)

<details>
<summary>Copy BibTeX</summary>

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

</details>

[Contact the authors](mailto:shengchao.chen.uts@gmail.com) · [Weather and climate models](https://github.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate#collection) · [Back to code](#code)
