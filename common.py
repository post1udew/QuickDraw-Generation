import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


CLASSES = ("circle", "triangle", "umbrella", "airplane", "eyeglasses", "bicycle", "cat", "dog")
GROUPS = {
    "geometry": ("circle", "triangle"),
    "objects": ("umbrella", "airplane"),
    "composite": ("eyeglasses", "bicycle"),
    "animals": ("cat", "dog"),
}
CLASS_ZH = ("圆形", "三角形", "雨伞", "飞机", "眼镜", "自行车", "猫", "狗")
IMAGE_SIZE = 28
PIXELS = IMAGE_SIZE ** 2
DATA_PATH = Path("data/quickdraw.npz")
RUN_PATH = Path("runs/main")
SPLITS = ("train", "val", "test")
NFE = {"ddpm": (1, 2, 4, 8, 16, 32, 64), "fm": (1, 2, 4, 8, 16, 32, 64), "meanflow": (1, 2, 4, 8)}
METHOD_NAMES = {"ddpm": "DDIM", "fm": "Flow Matching", "meanflow": "MeanFlow"}


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def add_selection_args(parser):
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="use all three methods")
    selection.add_argument("--method", choices=tuple(NFE))
    parser.add_argument("--steps", help="comma-separated subset of NFE values")


def settings(args):
    methods = tuple(NFE) if args.all else (args.method,)
    requested = None
    if args.steps:
        requested = {int(part) for part in args.steps.split(",")}
        allowed = set().union(*(NFE[method] for method in methods))
        if not requested <= allowed:
            raise ValueError(f"Unsupported NFE values {sorted(requested - allowed)}")
    result = {
        method: tuple(step for step in NFE[method] if requested is None or step in requested)
        for method in methods
    }
    if any(not steps for steps in result.values()):
        raise ValueError("Select at least one supported NFE for each chosen method.")
    return result


def sha256_file(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_npz(path, *, metadata, **arrays):
    with atomic_path(path) as temporary, temporary.open("wb") as handle:
        np.savez_compressed(handle, metadata=json.dumps(metadata, ensure_ascii=False), **arrays)


def write_json(path, data):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, columns=None):
    with atomic_path(path) as temporary, temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
