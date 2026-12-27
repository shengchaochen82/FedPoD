"""Run FedPoD on prepared hourly observations or a small synthetic example."""

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import torch

from .data import WeatherData, load_data
from .model import FoundationModel, PromptForecaster, load_foundation
from .training import Federation, Schedule, evaluate, pretrain


def arguments(argv=None):
    p = argparse.ArgumentParser(prog="python -m fedpod", description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic observations and a short schedule",
    )
    source.add_argument(
        "--data",
        type=Path,
        help="NPZ archive or a MetePFL NPY array with adjacent coords.npy",
    )
    p.add_argument(
        "--task",
        type=int,
        choices=(1, 2),
        default=1,
        help="Predict one variable (1) or all variables (2)",
    )
    p.add_argument("--target", type=int, help="Zero-based target column for Task 1")
    p.add_argument(
        "--protocol",
        choices=("chronological", "submission"),
        default="chronological",
        help="Split by raw time (default) or by window as in the submitted runner",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--output", type=Path, help="New run directory (default: runs/<timestamp>)"
    )
    encoder = p.add_mutually_exclusive_group()
    encoder.add_argument(
        "--backbone", type=Path, help="Load a pretrained encoder and skip pretraining"
    )
    encoder.add_argument(
        "--width",
        type=int,
        choices=(128, 256),
        help="Encoder width (submission 128, paper Table 9 256)",
    )
    encoder.add_argument(
        "--evaluate",
        type=Path,
        help="Evaluate best.pt on the same data using its stored settings",
    )
    p.add_argument(
        "--step",
        type=int,
        default=1,
        choices=(1, 2, 3, 4, 6, 12),
        help="Temporal prompt block size (also the default for variables)",
    )
    p.add_argument(
        "--variable-step",
        type=int,
        choices=(1, 2, 3, 4, 6, 12),
        help="Override the inter-variable prompt block size",
    )
    p.add_argument(
        "--raw-distances",
        action="store_true",
        help="Use unconverted distance targets from the submitted graph code",
    )
    p.add_argument(
        "--validate-every", type=int, help="Rounds per validation (default 10, demo 1)"
    )
    group = p.add_argument_group(
        "training schedule (overrides both full and demo defaults)"
    )
    for name, default in vars(Schedule()).items():
        group.add_argument(
            "--" + name.replace("_", "-"),
            type=type(default),
            help=f"Full run default: {default}",
        )
    args = p.parse_args(argv)
    if args.evaluate is None:
        if args.task == 2 and args.target is not None:
            p.error("--target is only used for Task 1")
        if args.task == 1 and args.target is None:
            if not args.demo:
                p.error("Task 1 requires --target (zero-based column index)")
            args.target = 3
    if args.validate_every is None:
        args.validate_every = 1 if args.demo else 10
    if args.validate_every < 1:
        p.error("--validate-every must be positive")
    return args


def schedule(args) -> Schedule:
    defaults = Schedule()
    if args.demo:
        defaults = replace(
            defaults,
            pretrain_rounds=1,
            pretrain_epochs=1,
            local_epochs=1,
            rounds=2,
            batch_size=64,
            fraction=0.75,
            graph_epochs=3,
        )
    overrides = {k: vars(args)[k] for k in vars(defaults) if vars(args)[k] is not None}
    return replace(defaults, **overrides)


def build_data(path, seed, target, protocol):
    values, coords = load_data(path, seed=seed)
    return WeatherData(values, coords, target=target, protocol=protocol)


def evaluate_checkpoint(state: dict, data: WeatherData, device: str, batch_size: int):
    for name in ("coords", "mean", "std"):
        if state[name].shape != getattr(data, name).shape or not torch.allclose(
            state[name], getattr(data, name)
        ):
            raise ValueError(f"Dataset {name} does not match this checkpoint")
    model = PromptForecaster(
        FoundationModel(**state["encoder"]),
        12,
        data.outputs,
        state["step"],
        state["variable_step"],
    )
    model.load_state_dict(state["model"])
    return evaluate(model.to(device), state["prompts"], data, "test", batch_size)


def run(args):
    cfg = schedule(args)
    if args.demo and args.device == "cpu":
        torch.set_num_threads(1)
    if args.evaluate is not None:
        state = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        data = build_data(args.data, state["seed"], state["target"], state["protocol"])
        batch_size = args.batch_size
        if batch_size is None:
            batch_size = state.get("schedule", {}).get("batch_size", cfg.batch_size)
        return evaluate_checkpoint(state, data, args.device, batch_size)

    torch.manual_seed(args.seed)
    data = build_data(args.data, args.seed, args.target, args.protocol)
    if data.variables != 12:
        raise ValueError("FedPoD expects 12 weather variables per client")
    output = args.output or Path("runs") / datetime.now().astimezone().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    print(
        f"{'Synthetic' if args.demo else 'Prepared'} data, {data.clients} clients, Task {args.task}, {args.device}"
    )
    print(f"Writing run to {output}", flush=True)
    if args.backbone:
        backbone = load_foundation(args.backbone, args.device)
        if backbone.variables != data.variables or backbone.window != 12:
            raise ValueError(
                "Expected an encoder for 12 hours and 12 weather variables"
            )
    else:
        small = args.demo and args.width is None
        backbone = FoundationModel(
            data.variables,
            12,
            width=args.width or (32 if small else 128),
            heads=4 if small else 8,
            layers=1 if small else 4,
            feedforward=32 if small else 256,
        ).to(args.device)
        pretrain(backbone, data, cfg)
        torch.save(
            {"config": backbone.config, "state_dict": backbone.state_dict()},
            output / "backbone.pt",
        )

    model = PromptForecaster(
        backbone, 12, data.outputs, args.step, args.variable_step
    ).to(args.device)
    federation = Federation(model, data, cfg, raw_distances=args.raw_distances)
    settings = {
        "seed": args.seed,
        "task": args.task,
        "target": args.target,
        "step": args.step,
        "variable_step": args.variable_step or args.step,
        "protocol": args.protocol,
        "validate_every": args.validate_every,
        "raw_distances": args.raw_distances,
        "encoder": backbone.config,
        "demo": args.demo,
        "loaded_backbone": bool(args.backbone),
        "schedule": asdict(cfg),
    }
    (output / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    history = []
    best = float("inf")
    for r in range(1, cfg.rounds + 1):
        selected = federation.round()
        print(f"FedPoD {r}/{cfg.rounds} ({len(selected)} clients)", flush=True)
        if r % args.validate_every and r != cfg.rounds:
            continue
        metrics = evaluate(model, federation.personal, data, "val", cfg.batch_size)
        history.append({"round": r, **metrics})
        print(
            f"Validation MAE {metrics['mae']:.5f}, RMSE {metrics['rmse']:.5f}",
            flush=True,
        )
        if metrics["mae"] < best:
            best, best_round = metrics["mae"], r
            torch.save(
                {
                    **settings,
                    "round": r,
                    "model": model.state_dict(),
                    "prompts": federation.personal,
                    "coords": data.coords,
                    "mean": data.mean,
                    "std": data.std,
                },
                output / "best.pt",
            )
    state = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    test = evaluate_checkpoint(state, data, args.device, cfg.batch_size)
    report = {"best_round": best_round, "validation": history, "test": test}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return test


def main():
    args = arguments()
    try:
        result = run(args)
    except (TypeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Test metrics (standardized)", json.dumps(result))


if __name__ == "__main__":
    main()
