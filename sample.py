"""Generate a balanced set per method/NFE with one shared bank of initial noise."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import (
    CLASSES,
    DATA_PATH,
    IMAGE_SIZE,
    RUN_PATH,
    add_selection_args,
    positive_int,
    settings,
    sha256_file,
    write_npz,
)
from runtime import (
    QuickDraw,
    checkpoint_path,
    environment,
    generate,
    load_generator,
    pick_device,
    run_lock,
    synchronize,
    to_bitmaps,
)


def noise_bank(out, dataset, split, count, seed):
    path = out / "noise.npz"
    labels = np.repeat(np.arange(len(CLASSES), dtype=np.int64), count)
    shape = (len(labels), 1, IMAGE_SIZE, IMAGE_SIZE)
    request = {"dataset_sha256": dataset.fingerprint, "split": split, "seed": seed, "per_class": count}
    if path.is_file():
        with np.load(path, allow_pickle=False) as bank:
            noise = bank["noise"]
            if (json.loads(bank["metadata"].item()) != request or noise.shape != shape
                    or noise.dtype != np.float32 or not np.array_equal(bank["labels"], labels)):
                raise ValueError(f"{path} uses a different noise configuration. Choose a new --out.")
    else:
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).numpy()
        write_npz(path, metadata=request, noise=noise, labels=labels)
    return torch.from_numpy(noise), torch.from_numpy(labels), sha256_file(path)


def timed_generate(model, denoiser, noise, labels, nfe, device):
    synchronize(device)
    start = perf_counter()
    output, _ = generate(model, denoiser, noise, labels, nfe)
    synchronize(device)
    return output, perf_counter() - start


def generate_setting(model, denoiser, noise, labels, nfe, device, batch_size, repeats):
    latency = []
    one_noise, one_label = noise[:1].to(device), labels[:1].to(device)
    for _ in range(3):
        generate(model, denoiser, one_noise, one_label, nfe)
    for _ in range(repeats):
        _, elapsed = timed_generate(model, denoiser, one_noise, one_label, nfe, device)
        latency.append(1000 * elapsed)
    chunks = []
    total_seconds = 0.0
    # Warm up the batch-size path separately for the throughput measurement.
    generate(model, denoiser, noise[:batch_size].to(device), labels[:batch_size].to(device), nfe)
    for source, targets in zip(noise.split(batch_size), labels.split(batch_size)):
        output, elapsed = timed_generate(model, denoiser, source.to(device), targets.to(device), nfe, device)
        if not torch.isfinite(output).all():
            raise FloatingPointError(f"Non-finite samples at {nfe} NFE")
        chunks.append(to_bitmaps(output))
        total_seconds += elapsed
    return np.concatenate(chunks), {
        "batch_size": min(batch_size, len(noise)), "batch_seconds": total_seconds,
        "images_per_second": len(noise) / total_seconds,
        "single_median_ms": float(np.median(latency)), "single_p90_ms": float(np.percentile(latency, 90)),
        "single_repeats": repeats,
    }


def overrides(values, selected):
    result = {}
    for value in values:
        method, separator, path = value.partition("=")
        if not separator or method not in selected or not path or method in result:
            raise ValueError("Each --checkpoint must be a unique selected METHOD=PATH")
        result[method] = Path(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_args(parser)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--run-dir", type=Path, default=RUN_PATH)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--per-class", type=positive_int)
    parser.add_argument("--noise-seed", type=int, default=2026)
    parser.add_argument("--timing-repeats", type=positive_int, default=15)
    parser.add_argument("--checkpoint-step", type=positive_int)
    parser.add_argument("--checkpoint", action="append", default=[], help="override with METHOD=PATH")
    args = parser.parse_args()
    selected = settings(args)
    custom = overrides(args.checkpoint, selected)
    paths = {
        method: custom[method] if method in custom else checkpoint_path(args.run_dir, method, args.checkpoint_step)
        for method in selected
    }
    dataset = QuickDraw(args.data)
    device = pick_device(args.device)
    out = args.out or args.run_dir / "samples" / args.split
    count = args.per_class or dataset.metadata["per_class"][args.split]
    with run_lock(out):
        noise, labels, bank_id = noise_bank(out, dataset, args.split, count, args.noise_seed)
        for method, step_counts in selected.items():
            path = paths[method]
            model, denoiser, train = load_generator(path, method, device)
            if train["dataset_sha256"] != dataset.fingerprint:
                raise ValueError(f"{path} was trained on a different split")
            checkpoint_id = sha256_file(path)
            for nfe in step_counts:
                images, timing = generate_setting(model, denoiser, noise, labels, nfe, device, args.batch_size, args.timing_repeats)
                metadata = {
                    "format": 1, "method": method, "nfe": nfe, "split": args.split,
                    "dataset_sha256": dataset.fingerprint, "sample_bank_sha256": bank_id,
                    "checkpoint": str(path), "checkpoint_sha256": checkpoint_id, "training": train,
                    "timing": timing, "environment": environment(device),
                }
                destination = out / method / f"nfe{nfe:02d}.npz"
                write_npz(destination, metadata=metadata, images=images, labels=labels.numpy())
                print(f"{destination}  n={len(images)}  {timing['single_median_ms']:.2f} ms  "
                      f"{timing['images_per_second']:.1f} images/s", flush=True)
            del model, denoiser


if __name__ == "__main__":
    main()
