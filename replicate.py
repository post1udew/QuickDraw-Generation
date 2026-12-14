"""Evaluate a training seed on fresh paired noise. Run from the repository root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common import CLASSES, sha256_file
from evaluation.classifier import extract, load_classifier
from evaluation.metrics import SketchMMD, feature_diversity
from runtime import QuickDraw, load_generator, pick_device
from sample import generate_setting

NOISE_SEED = 20261217
MIDPOINTS = (0.1, 0.3, 0.5, 0.7, 0.9)


class TwoSteps:
    """Integrate the learned interval field without clipping the intermediate state."""

    def __init__(self, mid):
        if not 0 < mid < 1:
            raise ValueError("midpoint must be interior")
        self.mid = mid

    def trajectory(self, model, noise, labels, steps):
        if steps != 2:
            raise ValueError("only two steps supported")
        mid = noise.new_full((len(noise),), self.mid)
        state = noise - (1 - mid[:, None, None, None]) * model(noise, mid, torch.ones_like(mid), labels)
        yield state
        yield state - mid[:, None, None, None] * model(state, torch.zeros_like(mid), mid, labels)


def conditions(method, sampler):
    for nfe in (1, 2, 4, 8):
        yield nfe, 0.5 if nfe == 2 and method == "meanflow" else None, sampler
    if method == "meanflow":
        for mid in MIDPOINTS:
            if mid != 0.5:
                yield 2, mid, TwoSteps(mid)


def check_model(meta, dataset, seed, backbone, method):
    cfg = meta["config"]
    check = (
        meta["dataset_sha256"] == dataset.fingerprint and meta["step"] == 6000
        and meta["seed"] == seed and cfg["method"] == method
        and cfg.get("classes", list(CLASSES)) == list(CLASSES)
        and cfg.get("backbone", "unet") == backbone and cfg["train"]["batch_size"] == 128
    )
    if method == "meanflow":
        check = (check and cfg["options"]["interval_time_distribution"] == "uniform"
                 and cfg["options"]["equal_time_fraction"] == 0.75)
    if not check:
        raise ValueError(f"Unexpected training settings for {backbone}/{method}/{seed}")


def run(args):
    dev = pick_device(args.device)
    dataset = QuickDraw(Path("data/quickdraw.npz"))
    classifier = Path("runs/main/classifier/best.pt")
    cnn, _ = load_classifier(classifier, dev, dataset)
    real, y = dataset.split("test")
    rf, rp = extract(cnn, real, dev, 256)
    score = SketchMMD(rf)
    ref = np.mean([feature_diversity(rf[y == k]) for k in range(len(CLASSES))])
    count = dataset.metadata["per_class"]["test"]
    labels = torch.arange(len(CLASSES)).repeat_interleave(count)
    noise = torch.randn(len(labels), 1, 28, 28, generator=torch.Generator().manual_seed(NOISE_SEED))
    folder = args.study / f"seed-{args.seed}"
    out = folder / "paired"
    out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "data": dataset.fingerprint, "classifier": sha256_file(classifier),
        "noise": hashlib.sha256(noise.numpy().tobytes()).hexdigest(), "noise_seed": NOISE_SEED,
        "classes": list(CLASSES), "samples": len(labels), "real_accuracy": float(np.mean(y == rp)),
        "real_diversity": float(ref), "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "checkpoints": {},
    }
    rows = []
    for backbone in ("unet", "attention-unet"):
        for method in ("fm", "meanflow"):
            path = folder / backbone / method / "step_000006000.pt"
            model, sampler, meta = load_generator(path, method, dev)
            check_model(meta, dataset, args.seed, backbone, method)
            key = f"{backbone}-{method}"
            provenance["checkpoints"][key] = sha256_file(path)
            if method == "meanflow":
                z, c = noise[:4].to(dev), labels[:4].to(dev)
                with torch.inference_mode():
                    actual = list(TwoSteps(0.5).trajectory(model, z, c, 2))
                    standard = list(sampler.trajectory(model, z, c, 2))
                    torch.testing.assert_close(actual, standard)
            for steps, mid, field in conditions(method, sampler):
                images, timing = generate_setting(model, field, noise, labels, steps, dev, 128, 15)
                feat, pred = extract(cnn, images, dev, 256)
                hit = (pred == labels.numpy()).reshape(len(CLASSES), count)
                row = dict(seed=args.seed, backbone=backbone, method=method, nfe=steps,
                           midpoint=mid, accuracy=hit.mean(), mmd2=score(feat),
                           diversity=np.mean([feature_diversity(f) for f in feat.chunk(len(CLASSES))]),
                           p50_ms=timing["single_median_ms"], images_s=timing["images_per_second"],
                           train_s=meta["train_seconds"], peak_mib=meta["peak_allocated_bytes"] / 2**20)
                row.update(zip(CLASSES, hit.mean(1)))
                rows.append(row)
                print(key, steps, mid, row["accuracy"], row["mmd2"], flush=True)
                np.savez_compressed(out / f"{key}-{steps}-{mid}.npz", images=images, pred=pred, labels=labels.numpy())
            del model
    with (out / "scores.tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (out / "scores.tmp").replace(out / "scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
