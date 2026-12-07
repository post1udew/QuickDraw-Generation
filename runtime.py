import fcntl
import json
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from common import CLASSES, IMAGE_SIZE, atomic_path, class_ids, resolve_classes, sha256_file
from methods import METHODS
from models import BACKBONES, build_model

CONFIGS = Path(__file__).resolve().parent / "configs"
CHECKPOINT = re.compile(r"step_(\d{9})\.pt$")


def load_config(method=None, override=None, *, backbone=None, classes=None):
    custom = yaml.safe_load(override.read_text()) if override is not None else {}
    keys = {"method", "backbone", "classes", "model", "train", "options"}
    if not isinstance(custom, dict) or set(custom) - keys:
        raise ValueError(f"Config keys must be chosen from {', '.join(sorted(keys))}")
    if method is not None and custom.get("method", method) != method:
        raise ValueError("The config and --algorithm disagree")
    if backbone is not None and custom.get("backbone", backbone) != backbone:
        raise ValueError("The config and --backbone disagree")
    method = method or custom.get("method")
    backbone = backbone or custom.get("backbone", "unet")
    if method not in METHODS:
        raise ValueError(f"Choose an algorithm from {', '.join(METHODS)}")
    if backbone not in BACKBONES:
        raise ValueError(f"Choose a backbone from {', '.join(BACKBONES)}")
    base = yaml.safe_load((CONFIGS / "base.yaml").read_text())
    config = yaml.safe_load((CONFIGS / f"{method}.yaml").read_text())
    config.update({
        "backbone": backbone,
        "classes": resolve_classes(classes if classes is not None else custom.get("classes")),
        "model": yaml.safe_load((CONFIGS / "backbones" / f"{backbone}.yaml").read_text()),
        "train": base["train"],
    })
    for group in ("model", "train", "options"):
        values = custom.get(group, {})
        if not isinstance(values, dict):
            raise ValueError(f"Config section {group} must be a mapping")
        if group == "train" and set(values) - set(config[group]):
            raise ValueError(f"Unknown training options {sorted(set(values) - set(config[group]))}")
        config[group].update(values)
    return config


def sampling_classes(checkpoints, selection=None):
    shared = set(CLASSES)
    for metadata in checkpoints:
        shared.intersection_update(resolve_classes(metadata["config"].get("classes")))
    chosen = resolve_classes(selection) if selection is not None else [name for name in CLASSES if name in shared]
    if not chosen:
        raise ValueError("Selected checkpoints have no classes in common")
    if not set(chosen) <= shared:
        raise ValueError(f"Every selected checkpoint must support {', '.join(sorted(set(chosen) - shared))}")
    return chosen


class QuickDraw:
    def __init__(self, path):
        self.path = path
        self.fingerprint = sha256_file(path)
        with np.load(path, allow_pickle=False) as archive:
            self.metadata = json.loads(archive["metadata"].item())
        if self.metadata.get("classes") != list(CLASSES):
            raise ValueError(f"{path}: unexpected class order")

    def split(self, split, classes=None):
        with np.load(self.path, allow_pickle=False) as archive:
            images = archive[f"{split}_images"]
            labels = archive[f"{split}_labels"]
        count = self.metadata["per_class"][split]
        if images.shape != (len(CLASSES) * count, IMAGE_SIZE, IMAGE_SIZE) or images.dtype != np.uint8:
            raise ValueError(f"{self.path}: invalid {split} images")
        if labels.shape != (len(images),) or labels.dtype != np.int64:
            raise ValueError(f"{self.path}: invalid {split} labels")
        if not np.array_equal(np.bincount(labels, minlength=len(CLASSES)), [count] * len(CLASSES)):
            raise ValueError(f"{self.path}: unbalanced or unknown {split} labels")
        if classes is not None and classes != list(CLASSES):
            selected = np.isin(labels, class_ids(classes))
            return images[selected], labels[selected]
        return images, labels


def normalize(images):
    return torch.as_tensor(images).float().unsqueeze(1).div_(127.5).sub_(1)


def to_bitmaps(tensor):
    return tensor.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).squeeze(1).cpu().numpy()


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose cpu or cuda[:index]")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment")
        torch.cuda.set_device(device.index if device.index is not None else 0)
        device = torch.device("cuda", torch.cuda.current_device())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment(device):
    return {
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "float32",
        "tf32": False,
    }


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is writing {directory}") from None
        yield


def torch_save(path, state):
    with atomic_path(path) as temporary:
        torch.save(state, temporary)


def checkpoint_path(run_dir, method, step=None):
    directory = run_dir / method
    if step is None:
        candidates = sorted(path for path in directory.glob("step_*.pt") if CHECKPOINT.fullmatch(path.name))
        if candidates:
            return candidates[-1]
    else:
        path = directory / f"step_{step:09d}.pt"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No {method} checkpoint at {directory} for step {step or 'latest'}")


def load_generator(path, method, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != 1 or state["config"]["method"] != method:
        raise ValueError(f"{path} does not contain a {method} checkpoint")
    model = build_model(state["config"])
    model.load_state_dict(state["ema"])
    denoiser = METHODS[method](**state["config"]["options"])
    return model.to(device).eval(), denoiser, state["metadata"]


@torch.inference_mode()
def generate(model, denoiser, noise, labels, steps, trace=False):
    history = [noise] if trace else []
    for state in denoiser.trajectory(model, noise, labels, steps):
        if trace:
            history.append(state)
    return state, history
