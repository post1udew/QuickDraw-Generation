"""Load EMA checkpoints in the QuickDraw Studio comparison interface."""

import argparse
from pathlib import Path
from time import perf_counter

import gradio as gr
import numpy as np
import torch
from PIL import Image

from common import (
    CLASS_ZH,
    CLASSES,
    IMAGE_SIZE,
    METHOD_NAMES,
    NFE,
    RUN_PATH,
    checkpoint_overrides,
    positive_int,
)
from models import BACKBONE_NAMES
from runtime import (
    checkpoint_path,
    generate,
    load_generator,
    pick_device,
    sampling_classes,
    synchronize,
    to_bitmaps,
)

DEFAULT_STEPS = {"ddpm": 32, "fm": 16, "meanflow": 1}


def draw_image(bitmap, size):
    return Image.fromarray(255 - bitmap).resize((size, size), Image.Resampling.NEAREST)


def make_demo(run_dir, device, checkpoint_step=None, *, method=None, classes=None, checkpoints=()):
    requested = (method,) if method else tuple(NFE)
    overrides = checkpoint_overrides(checkpoints, requested)
    generators = {}
    for name in requested:
        path = overrides.get(name)
        if path is None:
            try:
                path = checkpoint_path(run_dir, name, checkpoint_step)
            except FileNotFoundError:
                if method:
                    raise
                continue
        generators[name] = load_generator(path, name, device)
    if not generators:
        raise FileNotFoundError(f"No Studio checkpoints in {run_dir}")
    dataset_ids = {metadata["dataset_sha256"] for _, _, metadata in generators.values()}
    if len(dataset_ids) != 1:
        raise ValueError("All Studio checkpoints must use the same QuickDraw split")
    allowed = sampling_classes((metadata for _, _, metadata in generators.values()), classes)
    default_class = "bicycle" if "bicycle" in allowed else allowed[0]
    warmup = torch.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), device=device)
    label = torch.tensor([CLASSES.index(default_class)], device=device)
    for model, denoiser, _ in generators.values():
        generate(model, denoiser, warmup, label, 1)
    synchronize(device)

    def draw(category, seed, trace, *nfe_values):
        if seed is None or int(seed) != seed or not 0 <= seed < 2 ** 32:
            raise gr.Error("请输入 0 至 4,294,967,295 之间的整数。")
        if category not in allowed:
            raise gr.Error("请选择已训练的类别。")
        label = torch.tensor([CLASSES.index(category)], device=device)
        generator = torch.Generator().manual_seed(int(seed))
        noise = torch.randn((1, 1, IMAGE_SIZE, IMAGE_SIZE), generator=generator).to(device)
        response = []
        for method, steps in zip(generators, nfe_values, strict=True):
            if steps not in NFE[method]:
                raise gr.Error("请选择支持的采样步数。")
            model, denoiser, metadata = generators[method]
            steps = int(steps)
            synchronize(device)
            begin = perf_counter()
            image, trajectory = generate(model, denoiser, noise, label, steps, trace=trace)
            synchronize(device)
            milliseconds = 1000 * (perf_counter() - begin)
            frames = []
            if trace:
                indices = np.unique(np.rint(np.linspace(0, steps, min(steps + 1, 6))).astype(int))
                frames = [(draw_image(to_bitmaps(trajectory[index])[0], 112), f"{index} NFE") for index in indices]
            response.extend((
                draw_image(to_bitmaps(image)[0], 280),
                f"**{steps} NFE** · {milliseconds:.1f} ms · 权重 {metadata['step']:,} 步",
                gr.update(value=frames, visible=bool(frames)),
            ))
        return response

    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
    with gr.Blocks(title="QuickDraw Studio", theme=theme, analytics_enabled=False) as studio:
        gr.Markdown("# QuickDraw Studio")
        with gr.Row():
            category = gr.Dropdown(
                [(f"{CLASS_ZH[CLASSES.index(name)]} · {name}", name) for name in allowed],
                value=default_class, label="生成类别",
            )
            seed = gr.Number(value=42, precision=0, minimum=0, maximum=2 ** 32 - 1, label="共享噪声种子")
            trace = gr.Checkbox(False, label="显示采样过程")
        action = gr.Button("生成并比较", variant="primary")
        timings, panels = [], []
        with gr.Row(equal_height=True):
            for method, (_, _, metadata) in generators.items():
                backbone = BACKBONE_NAMES[metadata["config"].get("backbone", "unet")]
                with gr.Column(variant="panel", min_width=247):
                    gr.Markdown(f"## {METHOD_NAMES[method]} · {backbone}")
                    timings.append(gr.Dropdown(list(NFE[method]), value=DEFAULT_STEPS[method], label="采样步数"))
                    picture = gr.Image(show_label=False, interactive=False, format="png", height=244)
                    details = gr.Markdown()
                    frames = gr.Gallery(label="采样过程", visible=False, columns=3, object_fit="contain")
                    panels.extend((picture, details, frames))
        action.click(draw, [category, seed, trace, *timings], panels, api_name="generate", concurrency_limit=1)
    return studio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_PATH)
    parser.add_argument("--checkpoint-step", type=positive_int)
    parser.add_argument("--algorithm", "--method", dest="method", choices=tuple(NFE))
    parser.add_argument("--classes", help="class names supported by all selected checkpoints")
    parser.add_argument("--checkpoint", action="append", default=[], help="override with ALGORITHM=PATH")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=positive_int, default=7860)
    args = parser.parse_args()
    studio = make_demo(
        args.run_dir, pick_device(args.device), args.checkpoint_step,
        method=args.method, classes=args.classes, checkpoints=args.checkpoint,
    )
    studio.queue().launch(
        server_name="127.0.0.1", server_port=args.port, share=False, show_error=True,
    )


if __name__ == "__main__":
    main()
