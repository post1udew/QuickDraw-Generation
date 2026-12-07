"""Prepare balanced QuickDraw bitmap splits using only official bitmap files."""

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from common import (
    CLASSES,
    DATA_PATH,
    IMAGE_SIZE,
    PIXELS,
    SPLITS,
    atomic_path,
    positive_int,
    sha256_file,
    write_npz,
)

BITMAP_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"


def bitmap_rows(path):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != PIXELS:
        raise ValueError(f"{path} is not a QuickDraw uint8 bitmap array with {PIXELS} pixels per row")
    return data


def load_source(name, raw_dir, offline):
    path = raw_dir / f"{name}.npy"
    if path.is_file():
        return path, bitmap_rows(path)
    if offline:
        raise FileNotFoundError(f"Missing local bitmap {path}")
    url = BITMAP_URL + quote(path.name)
    for attempt in range(3):
        try:
            with atomic_path(path) as temporary:
                with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                    length = response.headers.get("Content-Length")
                    if length is not None and output.tell() != int(length):
                        raise OSError(f"Incomplete download of {url}")
                bitmap_rows(temporary)
            return path, bitmap_rows(path)
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise
            print(f"{name}: download attempt {attempt + 1} failed ({error}); retrying", flush=True)
            time.sleep(2 ** attempt)


def unique_rows(raw, used):
    """Find one source index per exact bitmap, excluding blanks and previously selected images."""
    lookup = {}
    counts = Counter()
    for start in range(0, len(raw), 8192):
        chunk = raw[start:start + 8192]
        nonblank = np.flatnonzero(chunk.any(axis=1))
        counts["blank"] += len(chunk) - len(nonblank)
        for offset in nonblank.tolist():
            digest = hashlib.sha256(chunk[offset]).digest()
            if digest in used:
                counts["excluded_across_classes"] += 1
            elif digest in lookup:
                counts["duplicates_within_class"] += 1
            else:
                lookup[digest] = start + offset
    return lookup, counts


def prepare(path, raw_dir, seed, sizes, offline=False, force=False):
    request = {"classes": list(CLASSES), "seed": seed, "per_class": sizes, "format": 1}
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as existing:
            manifest = json.loads(existing["metadata"].item())
        if any(manifest.get(key) != value for key, value in request.items()):
            raise ValueError(f"{path} already exists with a different split. Choose another --data path.")
        print(f"Reusing {path} (SHA-256 {sha256_file(path)})")
        return

    groups = {split: {"images": [], "labels": [], "row_ids": []} for split in SPLITS}
    used = set()
    sources = []
    for label, name in enumerate(CLASSES):
        source_path, raw = load_source(name, raw_dir, offline)
        representatives, counts = unique_rows(raw, used)
        count = sum(sizes.values())
        if len(representatives) < count:
            raise ValueError(f"{name} has {len(representatives)} eligible bitmaps, need {count}")
        digests = list(representatives)
        rng = np.random.default_rng(np.random.SeedSequence([seed, label]))
        picked = [digests[index] for index in rng.choice(len(digests), size=count, replace=False)]
        row_ids = np.array([representatives[digest] for digest in picked], dtype=np.int64)
        used.update(picked)
        start = 0
        for split in SPLITS:
            end = start + sizes[split]
            indices = row_ids[start:end]
            groups[split]["images"].append(raw[indices].reshape(-1, IMAGE_SIZE, IMAGE_SIZE))
            groups[split]["labels"].append(np.full(len(indices), label, dtype=np.int64))
            groups[split]["row_ids"].append(indices)
            start = end
        sources.append({
            "class": name, "url": BITMAP_URL + quote(source_path.name), "sha256": sha256_file(source_path),
            "rows": len(raw), "unique_eligible": len(representatives), **counts,
        })
        print(f"{name}: {len(raw):,} source, {len(representatives):,} eligible, {count:,} selected", flush=True)

    arrays = {}
    for split, parts in groups.items():
        arrays.update({f"{split}_{key}": np.concatenate(value) for key, value in parts.items()})
    write_npz(path, metadata={**request, "sources": sources}, **arrays)
    print(f"Saved {path} with {len(used):,} distinct bitmaps (SHA-256 {sha256_file(path)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-class", type=positive_int, default=2000)
    parser.add_argument("--val-per-class", type=positive_int, default=250)
    parser.add_argument("--test-per-class", type=positive_int, default=500)
    parser.add_argument("--offline", action="store_true", help="require local .npy source files")
    parser.add_argument("--force", action="store_true", help="replace the prepared dataset")
    args = parser.parse_args()
    sizes = {split: getattr(args, f"{split}_per_class") for split in SPLITS}
    prepare(args.data, args.raw_dir, args.seed, sizes, args.offline, args.force)


if __name__ == "__main__":
    main()
