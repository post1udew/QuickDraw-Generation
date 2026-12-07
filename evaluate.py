"""Score saved generations and render the QuickDraw comparison figures."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import (
    CLASSES,
    DATA_PATH,
    GROUPS,
    METHOD_NAMES,
    RUN_PATH,
    add_selection_args,
    positive_int,
    settings,
    sha256_file,
    write_csv,
    write_json,
)
from evaluation.classifier import extract, load_classifier
from evaluation.metrics import (
    SketchMMD,
    confusion_matrix,
    feature_diversity,
    read_samples,
    to_class_indices,
)
from evaluation.visualize import class_heatmaps, quality_curves, sketch_panel
from models import BACKBONE_NAMES
from runtime import QuickDraw, pick_device, run_lock


def summary_path(sample_dir, method, nfe):
    return sample_dir / method / f"nfe{nfe:02d}.npz"


def class_scores(images, labels, features, predictions, by_class, real_class_mmd, reference, averages, real_mae):
    rows = []
    for label, indices in by_class.items():
        mask = labels == label
        class_features = features[indices]
        pixels = images[mask].astype(np.float32)
        rows.append({
            "class": CLASSES[label], "samples": int(mask.sum()), "accuracy": float((predictions[mask] == label).mean()),
            "sketch_mmd": real_class_mmd[label](class_features),
            "diversity": feature_diversity(class_features), "reference_diversity": reference[label],
            "pixel_mae_to_train_mean": float(np.abs(pixels - averages[label]).mean() / 255),
            "reference_pixel_mae": real_mae[label],
        })
    return rows


def draw_one_step(generated, averages, out):
    if not all((method, 1) in generated for method in ("fm", "meanflow")):
        return False
    rng = np.random.default_rng(73)
    rows = []
    for label, average in averages.items():
        images = [average]
        for method in ("fm", "meanflow"):
            bitmaps, labels, _ = generated[method, 1]
            choices = bitmaps[labels == label]
            picked = rng.choice(len(choices), size=2, replace=False)
            images.extend([choices.mean(axis=0), *choices[picked]])
        rows.append((CLASSES[label], images))
    sketch_panel(
        rows, ["Train mean", "FM-1 mean", "FM-1", "FM-1", "MeanFlow-1 mean", "MeanFlow-1", "MeanFlow-1"],
        out / "one_step.png",
    )
    return True


def draw_neighbors(model, training, train_labels, generated, label_ids, device, batch_size, out):
    candidates = tuple(condition for condition in (("ddpm", 64), ("fm", 64), ("meanflow", 1)) if condition in generated)
    if not candidates:
        return False
    train_features, _ = extract(model, training, device, batch_size)
    rng = np.random.default_rng(93)
    rows, receipt = [], []
    for label in label_ids:
        name = CLASSES[label]
        subset = np.flatnonzero(train_labels == label)
        train_class = train_features[torch.as_tensor(subset, device=device)]
        pairs = []
        for method, nfe in candidates:
            images, labels, vectors = generated[method, nfe]
            index = int(rng.choice(np.flatnonzero(labels == label)))
            delta = torch.linalg.vector_norm(train_class - vectors[index], dim=1)
            nearest = int(delta.argmin())
            train_index = int(subset[nearest])
            pairs.extend((images[index], training[train_index]))
            receipt.append({
                "method": method, "nfe": nfe, "class": name, "generated_index": index,
                "train_split_index": train_index, "feature_distance": delta[nearest].item(),
                "bitmap_equal": bool(np.array_equal(images[index], training[train_index])),
            })
        rows.append((name, pairs))
    columns = [label for method, nfe in candidates for label in (f"{METHOD_NAMES[method]}-{nfe}", "Nearest train")]
    sketch_panel(rows, columns, out / "train_neighbors.png")
    write_csv(out / "train_neighbors.csv", receipt)
    return True


def render_report(out, split, classes, metrics, classifier, one_step, neighbors):
    title = "测试集" if split == "test" else "验证集"
    lines = [
        f"# QuickDraw {title}生成评测", "",
        f"评测类别为 {', '.join(classes)}。评价 CNN 保持原有八类输出。", "",
        (f"评价 CNN 在{title} {classifier['samples']:,} 张真实图上的分类准确率为 **{classifier['accuracy']:.2%}**。"
         f"权重按验证集准确率选取，选中第 {classifier['selected_epoch']} 轮。"), "",
        "| 方法 | 骨架 | NFE | 训练步数 | 分类准确率 | Sketch-MMD² | 单张 P50 (ms) | 批量 images/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        lines.append(
            f"| {METHOD_NAMES[row['method']]} | {BACKBONE_NAMES[row['backbone']]} | {row['nfe']} | "
            f"{row['train_steps']:,} | {row['accuracy']:.2%} | "
            f"{row['sketch_mmd']:.5f} | {row['single_median_ms']:.2f} | {row['images_per_second']:.1f} |"
        )
    lines += ["", "![采样步数、延迟和质量](quality.png)", "", "![分类别热力图](classes.png)", ""]
    if one_step:
        lines += ["![训练类平均图、FM 一步和 MeanFlow 一步](one_step.png)", ""]
    if neighbors:
        lines += ["![生成图与同类最近训练图](train_neighbors.png)", ""]
    lines += [
        "分类别结果和类内特征距离见 [by_class.csv](by_class.csv)，结构组内所选类别的宏平均见 [by_group.csv](by_group.csv)。",
        ("训练耗时为同步后的训练步累计墙钟时间。显存为本进程 PyTorch 分配峰值。"
         "单张延迟按预热后的 batch 1 计时，吞吐量使用批量采样。"),
        "Sketch-MMD² 采用三次多项式核的无偏估计。有限样本下估计值可以为负。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args):
    selected = settings(args)
    device = pick_device(args.device)
    dataset = QuickDraw(args.data)
    sample_dir = args.sample_dir or args.run_dir / "samples" / args.split
    out = args.out or args.run_dir / "evaluation" / args.split
    classifier_path = args.classifier
    if classifier_path is None:
        candidate = args.run_dir / "classifier" / "best.pt"
        classifier_path = candidate if candidate.is_file() else RUN_PATH / "classifier" / "best.pt"
    bank = sample_dir / "noise.npz"
    noise_id = sha256_file(bank)
    with np.load(bank, allow_pickle=False) as archive:
        bank_labels = archive["labels"]
    if (bank_labels.ndim != 1 or bank_labels.dtype != np.int64 or not len(bank_labels)
            or np.any((bank_labels < 0) | (bank_labels >= len(CLASSES)))):
        raise ValueError(f"{bank} has invalid class labels")
    label_ids = np.unique(bank_labels).tolist()
    classes = [CLASSES[label] for label in label_ids]
    paths = {(method, nfe): summary_path(sample_dir, method, nfe) for method, values in selected.items() for nfe in values}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run sample.py for these settings first: " + ", ".join(missing))

    model, classifier = load_classifier(classifier_path, device, dataset)
    real, real_labels = dataset.split(args.split, classes)
    training, train_labels = dataset.split("train")
    averages = {label: training[train_labels == label].mean(axis=0, dtype=np.float32) for label in label_ids}
    real_features, real_predictions = extract(model, real, device, args.batch_size)
    real_classes = {label: real_features[indices] for label, indices in to_class_indices(real_labels, device).items()}
    real_mmd = SketchMMD(real_features)
    class_mmd = {label: SketchMMD(vectors) for label, vectors in real_classes.items()}
    real_diversity = {label: feature_diversity(vectors) for label, vectors in real_classes.items()}
    real_mae = {
        label: float(np.abs(real[real_labels == label].astype(np.float32) - averages[label]).mean() / 255)
        for label in label_ids
    }
    classifier_stats = {
        "samples": len(real), "accuracy": float((real_labels == real_predictions).mean()),
        "selected_epoch": classifier["epoch"], "selected_val_accuracy": classifier["val_accuracy"],
        "confusion": confusion_matrix(real_labels, real_predictions),
        "checkpoint_sha256": sha256_file(classifier_path),
    }
    overall, by_class, by_group = [], [], []
    checkpoints, confusions, kept = {}, {}, {}
    visualized = {(method, nfe) for method, steps in selected.items() for nfe in (steps[0], steps[-1])}
    rng = np.random.default_rng(71)

    with run_lock(out):
        for (method, nfe), path in paths.items():
            images, labels, metadata = read_samples(path, dataset.fingerprint, args.split, method, nfe)
            if metadata["sample_bank_sha256"] != noise_id or not np.array_equal(labels, bank_labels):
                raise ValueError(f"{path} was sampled with a different noise bank")
            previous = checkpoints.setdefault(method, metadata["checkpoint_sha256"])
            if previous != metadata["checkpoint_sha256"]:
                raise ValueError(f"{method} has mixed checkpoint versions in {sample_dir}")
            by_label = to_class_indices(labels, device)
            if any(len(indices) < 2 for indices in by_label.values()):
                raise ValueError("Generate at least two images per class to estimate MMD and diversity")
            features, predicted = extract(model, images, device, args.batch_size)
            method_classes = class_scores(
                images, labels, features, predicted, by_label, class_mmd, real_diversity, averages, real_mae,
            )
            train = metadata["training"]
            condition = {"method": method, "nfe": nfe, "backbone": train["config"].get("backbone", "unet")}
            by_class.extend({**condition, **row} for row in method_classes)
            for group, names in GROUPS.items():
                pair = [row for row in method_classes if row["class"] in names]
                if not pair:
                    continue
                by_group.append({
                    **condition, "group": group, "classes": len(pair),
                    **{field: float(np.mean([row[field] for row in pair])) for field in (
                        "accuracy", "sketch_mmd", "diversity", "reference_diversity",
                        "pixel_mae_to_train_mean", "reference_pixel_mae",
                    )},
                })
            row = {
                **condition, "samples": len(images), "accuracy": float((labels == predicted).mean()),
                "sketch_mmd": real_mmd(features),
                **{field: float(np.mean([item[field] for item in method_classes])) for field in (
                    "diversity", "reference_diversity", "pixel_mae_to_train_mean", "reference_pixel_mae",
                )},
                "train_steps": train["step"], "parameters": train["parameters"], "train_seconds": train["train_seconds"],
                "peak_allocated_mib": train["peak_allocated_bytes"] / 2 ** 20, **metadata["timing"],
                "gpu": metadata["environment"]["hardware"],
            }
            overall.append(row)
            confusions[f"{method}-{nfe}"] = confusion_matrix(labels, predicted)
            if (method, nfe) in visualized:
                kept[method, nfe] = (images, labels, features)
                count = min(6, min(len(index) for index in by_label.values()))
                gallery = [(CLASSES[label], images[rng.choice(np.flatnonzero(labels == label), size=count, replace=False)])
                           for label in label_ids]
                sketch_panel(gallery, [str(index + 1) for index in range(count)], out / "samples" / f"{method}-{nfe}.png")
            print(f"{method} {nfe:2d} NFE | accuracy {row['accuracy']:.2%} | Sketch-MMD² {row['sketch_mmd']:.6f}", flush=True)
        write_csv(out / "metrics.csv", overall)
        write_csv(out / "by_class.csv", by_class)
        write_csv(out / "by_group.csv", by_group)
        write_json(out / "summary.json", {
            "data_sha256": dataset.fingerprint, "noise_bank_sha256": noise_id, "split": args.split,
            "classes": classes, "classifier": classifier_stats, "results": overall,
            "confusion": confusions, "checkpoints": checkpoints,
        })
        quality_curves(overall, out / "quality.png")
        class_heatmaps(by_class, out / "classes.png")
        one_step = draw_one_step(kept, averages, out)
        neighbors = draw_neighbors(model, training, train_labels, kept, label_ids, device, args.batch_size, out)
        render_report(out, args.split, classes, overall, classifier_stats, one_step, neighbors)
    print(f"Saved evaluation to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_args(parser)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--run-dir", type=Path, default=RUN_PATH)
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=256)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
