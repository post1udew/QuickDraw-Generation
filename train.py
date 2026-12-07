"""Train one conditional generator, with EMA and resumable step checkpoints."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from common import CLASSES, DATA_PATH, NFE, RUN_PATH, positive_int, write_json
from methods import METHODS
from models import BACKBONES, build_model
from runtime import (
    QuickDraw,
    checkpoint_path,
    environment,
    git_commit,
    load_config,
    normalize,
    pick_device,
    run_lock,
    synchronize,
    torch_save,
)


class TrainingBatches:
    """Derive the data order from the absolute step for exact resume."""

    def __init__(self, images, labels, size, seed):
        self.images = normalize(images)
        self.labels = torch.from_numpy(labels)
        self.size = size
        self.seed = seed
        self.epoch_steps = math.ceil(len(images) / size)
        self.epoch = None
        self.order = None

    def __getitem__(self, step):
        epoch, index = divmod(step, self.epoch_steps)
        if self.epoch != epoch:
            self.order = torch.randperm(len(self.labels), generator=torch.Generator().manual_seed(self.seed + epoch))
            self.epoch = epoch
        indices = self.order[index * self.size:(index + 1) * self.size]
        return self.images[indices], self.labels[indices]


def run_directory(args, config):
    if args.run_dir is not None:
        return args.run_dir
    seed = config["train"]["seed"]
    classes = "all" if config["classes"] == list(CLASSES) else "-".join(config["classes"])
    if (
        config["backbone"] == "unet" and classes == "all" and seed == 42
        and args.config is None and args.meanflow_equal_fraction is None
    ):
        return RUN_PATH
    name = args.config.stem if args.config is not None else config["backbone"]
    return RUN_PATH.parent / name / classes / f"seed-{seed}"


def train(args):
    config = load_config(args.method, args.config, backbone=args.backbone, classes=args.classes)
    method = config["method"]
    settings = config["train"]
    for key in ("steps", "seed", "batch_size", "save_every", "log_every"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.meanflow_equal_fraction is not None:
        if method != "meanflow":
            raise ValueError("--meanflow-equal-fraction is available for meanflow")
        config["options"]["equal_time_fraction"] = args.meanflow_equal_fraction
    for key in ("steps", "batch_size", "save_every", "log_every"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"train.{key} must be a positive integer")
    seed = settings["seed"]
    run_dir = run_directory(args, config)
    directory = run_dir / method
    device = torch.device("cpu") if args.dry_run else pick_device(args.device)
    torch.manual_seed(seed)
    model = build_model(config).to(device)
    denoiser = METHODS[method](**config["options"])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if args.dry_run:
        print(json.dumps({"config": config, "output": str(directory), "parameters": parameter_count}, indent=2))
        return
    dataset = QuickDraw(args.data)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batches = TrainingBatches(*dataset.split("train", config["classes"]), settings["batch_size"], seed)
    metadata = {
        "format": 1, "config": config, "method": method, "seed": seed,
        "dataset_sha256": dataset.fingerprint, "environment": environment(device),
        "parameters": parameter_count, "training_samples": len(batches.labels),
        "git_commit": git_commit(),
    }
    stable_settings = ("seed", "batch_size", "learning_rate", "weight_decay", "ema_decay", "grad_clip")

    with run_lock(directory):
        try:
            previous = checkpoint_path(run_dir, method)
        except FileNotFoundError:
            previous = None
        if bool(previous) != args.resume:
            raise ValueError("Use --resume for an existing run, or choose a fresh --run-dir")
        step = 0
        elapsed = 0.0
        peak = 0
        if previous:
            state = torch.load(previous, map_location="cpu", weights_only=True)
            old = state["metadata"]
            old_config = state["config"]
            if (
                old_config["method"] != method
                or old_config.get("backbone", "unet") != config["backbone"]
                or old_config.get("classes", list(CLASSES)) != config["classes"]
                or old_config["model"] != config["model"]
                or old_config["options"] != config["options"]
                or any(old_config["train"][key] != settings[key] for key in stable_settings)
                or old["dataset_sha256"] != dataset.fingerprint
                or old["environment"] != metadata["environment"]
            ):
                raise ValueError("The checkpoint and current data, model, settings or device differ")
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            step, elapsed, peak = old["step"], old["train_seconds"], old["peak_allocated_bytes"]
            del state
            if step > settings["steps"]:
                raise ValueError(f"The checkpoint is already at step {step}")
        write_json(directory / "config.json", config)
        start_step = step
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        print(json.dumps({**metadata, "start_step": step}), flush=True)
        parameters = tuple(model.parameters())
        ema_parameters = tuple(ema.parameters())
        synchronize(device)
        with (directory / "steps.jsonl").open("a", encoding="utf-8") as log:
            while step < settings["steps"]:
                images, labels = batches[step]
                tick = perf_counter()
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, raw_mse = denoiser.loss(model, images, labels)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, settings["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_parameters, parameters, 1 - settings["ema_decay"])
                synchronize(device)
                elapsed += perf_counter() - tick
                step += 1

                if step == start_step + 1 or step % settings["log_every"] == 0 or step == settings["steps"]:
                    if device.type == "cuda":
                        peak = max(peak, torch.cuda.max_memory_allocated(device))
                    row = {
                        "step": step, "loss": loss.item(), "regression_mse": raw_mse.item(),
                        "gradient_norm": gradient_norm.item(), "train_seconds": elapsed,
                        "peak_allocated_bytes": peak,
                    }
                    line = json.dumps(row, allow_nan=False)
                    print(line, flush=True)
                    log.write(line + "\n")
                    log.flush()
                if step % settings["save_every"] == 0 or step == settings["steps"]:
                    if device.type == "cuda":
                        peak = max(peak, torch.cuda.max_memory_allocated(device))
                    result = {**metadata, "step": step, "train_seconds": elapsed, "peak_allocated_bytes": peak}
                    torch_save(directory / f"step_{step:09d}.pt", {
                        "format": 1, "config": config, "metadata": result,
                        "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    })
                    write_json(directory / "training.json", result)
        print(f"{method}: completed step {step}; active training {elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", "--method", dest="method", choices=tuple(NFE))
    parser.add_argument("--backbone", choices=tuple(BACKBONES))
    parser.add_argument("--classes", help="all or comma-separated QuickDraw class names")
    parser.add_argument("--config", type=Path, help="YAML or JSON experiment settings")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--run-dir", type=Path, help="override the output directory for this experiment")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--save-every", type=positive_int)
    parser.add_argument("--log-every", type=positive_int)
    parser.add_argument("--meanflow-equal-fraction", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved config and parameter count")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
