"""Export blinded bicycle ratings or combine two independently completed forms."""

import argparse
import csv
import tempfile
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from common import (
    CLASSES,
    DATA_PATH,
    RUN_PATH,
    positive_int,
    sha256_file,
    write_csv,
    write_json,
)
from evaluation.metrics import read_samples
from runtime import QuickDraw

CRITERIA = ("two_wheels", "connected_frame", "recognizable")
CONDITIONS = (("ddpm", 64), ("fm", 1), ("fm", 64), ("meanflow", 1))
GUIDE = """# 自行车结构盲评

请打开 `index.html` 按编号看图，在一份评分表的三个项目中填写 0 或 1。

- `two_wheels` 可以辨识出两个轮子。
- `connected_frame` 可以辨识出连接两轮的车架。
- `recognizable` 整体可以辨认为自行车。

符合填 1，其余填 0。保留 sample_id 和列名。评分人各自填写一份表。
"""


def gallery(path, sample_ids):
    pictures = "".join(
        f'<figure><img src="images/{escape(sample_id)}.png" alt="{escape(sample_id)}" loading="lazy">'
        f"<figcaption>{escape(sample_id)}</figcaption></figure>" for sample_id in sample_ids
    )
    path.write_text(
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>自行车结构盲评</title>
<style>
body { margin: 2rem auto; padding: 0 1rem; max-width: 70rem; color: #18302c; background: #f7faf9;
       font: 1rem/1.5 system-ui, sans-serif; }
main { display: grid; grid-template-columns: repeat(auto-fit, minmax(8rem, 1fr)); gap: .85rem; }
figure { margin: 0; padding: .5rem; text-align: center; background: white; border: 1px solid #dbe7e3; }
img { width: 100%; max-width: 168px; height: auto; }
figcaption { font-variant-numeric: tabular-nums; }
</style>
<h1>自行车结构盲评</h1>
<p>按图下编号填写评分表。每张图判断两个轮子、连接两轮的车架、整体能否辨认为自行车。</p>
<main>""" + pictures + "</main></html>\n",
        encoding="utf-8",
    )


def export(args):
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists")
    dataset = QuickDraw(args.data)
    sample_dir = args.run_dir / "samples" / "test"
    bank = sha256_file(sample_dir / "noise.npz")
    label = CLASSES.index("bicycle")
    test, test_labels = dataset.split("test")
    pools = [("real", test, test_labels)]
    for method, nfe in CONDITIONS:
        path = sample_dir / method / f"nfe{nfe:02d}.npz"
        images, labels, info = read_samples(path, dataset.fingerprint, "test", method, nfe)
        if info["sample_bank_sha256"] != bank:
            raise ValueError(f"{path} has a different noise bank")
        pools.append((f"{method}-{nfe}", images, labels))
    rng = np.random.default_rng(args.seed)
    records = []
    for name, images, labels in pools:
        pool = np.flatnonzero(labels == label)
        if len(pool) < args.per_source:
            raise ValueError(f"{name} only contains {len(pool)} bicycle images")
        records.extend((name, int(index), images[index]) for index in rng.choice(pool, size=args.per_source, replace=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".blind-") as temporary:
        staged = Path(temporary) / "packet"
        blind = staged / "blind"
        (blind / "images").mkdir(parents=True)
        key, form = [], []
        for serial, index in enumerate(rng.permutation(len(records)), 1):
            source, source_index, pixels = records[index]
            sample_id = f"Q{serial:03d}"
            Image.fromarray(255 - pixels).resize((168, 168), Image.Resampling.NEAREST).save(blind / "images" / f"{sample_id}.png")
            key.append({"sample_id": sample_id, "source": source, "index": source_index})
            form.append({"sample_id": sample_id, **dict.fromkeys(CRITERIA, "")})
        (blind / "评分说明.md").write_text(GUIDE, encoding="utf-8")
        gallery(blind / "index.html", [row["sample_id"] for row in form])
        write_csv(blind / "rater_a.csv", form)
        write_csv(blind / "rater_b.csv", form)
        write_csv(staged / "source_key.csv", key)
        write_json(staged / "packet.json", {
            "dataset_sha256": dataset.fingerprint, "noise_bank_sha256": bank,
            "seed": args.seed, "per_source": args.per_source, "samples": len(records),
        })
        staged.rename(args.out)
    print(f"{len(records)} blinded drawings in {args.out / 'blind'}")


def read_form(path, sample_ids):
    scores = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sample_id = (row.get("sample_id") or "").strip()
            values = [(row.get(field) or "").strip() for field in CRITERIA]
            if sample_id in scores or any(value not in ("0", "1") for value in values):
                raise ValueError(f"{path}: duplicate ID or invalid score at {sample_id}")
            scores[sample_id] = [int(value) for value in values]
    if scores.keys() != set(sample_ids):
        raise ValueError(f"{path}: IDs must exactly match the blind packet")
    return np.array([scores[sample_id] for sample_id in sample_ids], dtype=np.int64)


def agreement(first, second, levels):
    frequency = np.outer(np.bincount(first, minlength=levels), np.bincount(second, minlength=levels))
    weights = np.square(np.arange(levels)[:, None] - np.arange(levels)[None, :])
    expected = (frequency * weights).sum() / len(first) ** 2
    observed = float(np.square(first - second).mean())
    return {
        "exact_agreement": float((first == second).mean()),
        "cohen_kappa": None if expected == 0 else float(1 - observed / expected),
    }


def summarize(args):
    if args.ratings[0].resolve() == args.ratings[1].resolve():
        raise ValueError("Pass the two independently completed rating files")
    with (args.packet / "source_key.csv").open(newline="", encoding="utf-8") as handle:
        key = list(csv.DictReader(handle))
    sample_ids = [entry["sample_id"] for entry in key]
    first, second = (read_form(path, sample_ids) for path in args.ratings)
    categories = np.array([entry["source"] for entry in key])
    summary = {}
    for category, count in Counter(categories.tolist()).items():
        selected = categories == category
        pooled = np.concatenate((first[selected], second[selected]))
        totals = pooled.sum(axis=1)
        summary[category] = {
            "images": count, "ratings": len(pooled), "mean_score_out_of_3": float(totals.mean()),
            "all_criteria_pass_rate": float((totals == len(CRITERIA)).mean()),
            "criterion_pass_rates": dict(zip(CRITERIA, pooled.mean(axis=0).tolist())),
        }
    result = {
        "by_source": summary,
        "criterion_agreement": {name: agreement(first[:, index], second[:, index], 2)
                                for index, name in enumerate(CRITERIA)},
        "total_score_quadratic_agreement": agreement(first.sum(axis=1), second.sum(axis=1), 4),
    }
    path = args.packet / "scored.json"
    write_json(path, result)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    prepare = subcommands.add_parser("prepare")
    prepare.add_argument("--data", type=Path, default=DATA_PATH)
    prepare.add_argument("--run-dir", type=Path, default=RUN_PATH)
    prepare.add_argument("--out", type=Path, default=RUN_PATH / "manual")
    prepare.add_argument("--per-source", type=positive_int, default=30)
    prepare.add_argument("--seed", type=int, default=85)
    combine = subcommands.add_parser("summarize")
    combine.add_argument("--packet", type=Path, default=RUN_PATH / "manual")
    combine.add_argument("ratings", nargs=2, type=Path)
    args = parser.parse_args()
    (export if args.action == "prepare" else summarize)(args)


if __name__ == "__main__":
    main()
