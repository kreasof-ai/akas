"""Render README image-generation latency and output-comparison figures.

Run from the repository root after producing the local image benchmark report:

    python -m tools.image_showcase

The default input is build/native/final/report.json. Figures are written below
docs/assets/image-generation/. The benchmark payloads remain local; only the
compact README assets are intended to be tracked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "build/native/final/report.json"
DEFAULT_OUTPUT = ROOT / "docs/assets/image-generation"
MODELS = {
    "qwen21": ("Qwen-Image-2.1", "qwen-image-2.1"),
    "flux3": ("FLUX.3 Image Klein", "flux-3-image-klein"),
    "moss": ("MOSS-Image-SFT", "moss-image-sft"),
}
RESOLUTIONS = (512, 1024, 2048)
AKAS = "#2563eb"
BASELINE = "#ea580c"


def _cases(report, model):
    selected = {
        int(case["resolution"]): case
        for case in report["cases"]
        if case["model"] == model and case.get("complete")
    }
    if set(selected) != set(RESOLUTIONS):
        raise ValueError(f"{model} requires complete 512/1024/2048 cases")
    return [selected[resolution] for resolution in RESOLUTIONS]


def _latency(case, runtime):
    if runtime == "akas":
        return float(case["native"]["inference_seconds_excluding_weight_uploads"])
    return float(case["baseline"]["compute_seconds_excluding_tensor_loads"])


def _plot_latency(name, slug, cases, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "svg.fonttype": "path",
            "svg.hashsalt": f"akas-{slug}-latency",
        }
    )
    figure, axis = plt.subplots(figsize=(10.5, 6.0))
    positions = list(range(len(RESOLUTIONS)))
    width = 0.35
    akas = [_latency(case, "akas") for case in cases]
    baseline = [_latency(case, "baseline") for case in cases]
    baseline_bars = axis.bar(
        [position - width / 2 for position in positions],
        baseline,
        width,
        label="stable-diffusion.cpp",
        color=BASELINE,
    )
    akas_bars = axis.bar(
        [position + width / 2 for position in positions],
        akas,
        width,
        label="AKAS",
        color=AKAS,
    )
    axis.bar_label(
        baseline_bars,
        labels=[f"{value:,.1f}s" for value in baseline],
        padding=3,
        fontsize=9,
    )
    axis.bar_label(
        akas_bars,
        labels=[f"{value:,.1f}s" for value in akas],
        padding=3,
        fontsize=9,
    )
    axis.set_xticks(positions, [f"{resolution}²" for resolution in RESOLUTIONS])
    axis.set_xlabel("Output resolution", labelpad=10)
    axis.set_ylabel("Latency in seconds · lower is better", labelpad=10)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_ylim(bottom=0, top=max(akas + baseline) * 1.2)
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#cbd5e1")
    axis.tick_params(colors="#475569")
    axis.legend(frameon=False, loc="upper left")
    steps = cases[0]["native"]["request"]["steps"]
    figure.suptitle(
        f"{name} on NVIDIA L4",
        x=0.07,
        y=0.97,
        ha="left",
        fontsize=22,
        fontweight="bold",
        color="#0f172a",
    )
    figure.text(
        0.07,
        0.895,
        f"Q4_K_M denoiser  ·  1 request × {steps} Euler steps  ·  "
        "seed 42  ·  CUDA  ·  December 2026",
        fontsize=11,
        color="#475569",
    )
    figure.text(
        0.07,
        0.055,
        "Latency covers text encoding, denoising and VAE decode; model loads, weight "
        "uploads and compilation are excluded.\n"
        "Baseline: stable-diffusion.cpp f036d77 with --offload-to-cpu. "
        "2048² VAE uses 1024² tiles with 0.5 overlap.",
        fontsize=9,
        color="#475569",
        linespacing=1.5,
    )
    figure.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.24)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for extension in (".svg", ".png"):
            figure.savefig(
                output.with_suffix(extension),
                dpi=160,
                facecolor="white",
                metadata={"Date": None} if extension == "svg" else None,
            )
        svg = output.with_suffix(".svg")
        svg.write_text(
            "\n".join(
                line
                for line in svg.read_text(encoding="utf-8").splitlines()
                if "<dc:date>" not in line
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        plt.close(figure)


def _font(size):
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    return ImageFont.truetype(path, size=size)


def _rgb(path):
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(image)
        return background.convert("RGB")


def _centered(draw, box, text, font, fill="#0f172a"):
    left, top, right, bottom = box
    bounds = draw.textbbox((0, 0), text, font=font)
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    draw.text(
        (left + (right - left - width) / 2, top + (bottom - top - height) / 2),
        text,
        font=font,
        fill=fill,
    )


def _output_comparison(name, cases, root, output, tile=288):
    from PIL import Image, ImageDraw

    margin = 20
    label_width = 82
    column_gap = 12
    row_gap = 10
    header_height = 96
    footer_height = 28
    width = margin * 2 + label_width + tile * 2 + column_gap
    height = header_height + len(cases) * (tile + row_gap) + footer_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(21)
    header_font = _font(16)
    row_font = _font(15)
    note_font = _font(12)
    draw.text((margin, 16), f"{name} output comparison", font=title_font, fill="#0f172a")
    prompt = cases[0]["prompt"]
    draw.text(
        (margin, 51),
        f"{prompt}  ·  seed 42  ·  same request",
        font=note_font,
        fill="#475569",
    )
    columns = (
        (margin + label_width, "stable-diffusion.cpp"),
        (margin + label_width + tile + column_gap, "AKAS"),
    )
    for left, label in columns:
        _centered(draw, (left, 72, left + tile, 92), label, header_font)
    for row, case in enumerate(cases):
        top = header_height + row * (tile + row_gap)
        if row % 2:
            draw.rectangle(
                (0, top - row_gap // 2, width, top + tile + row_gap // 2),
                fill="#f8fafc",
            )
        _centered(
            draw,
            (margin, top, margin + label_width - 8, top + tile),
            f"{case['resolution']}²",
            row_font,
            fill="#475569",
        )
        for (left, _), key in zip(columns, ("baseline_image", "native_image"), strict=True):
            image = _rgb(root / case[key])
            image = image.resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(image, (left, top))
            draw.rectangle(
                (left, top, left + tile - 1, top + tile - 1),
                outline="#e2e8f0",
            )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def render(report_path=DEFAULT_REPORT, output_dir=DEFAULT_OUTPUT, root=ROOT):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    root = Path(root)
    written = []
    for model, (name, slug) in MODELS.items():
        cases = _cases(report, model)
        directory = Path(output_dir) / slug
        _plot_latency(name, slug, cases, directory / "latency.svg")
        _output_comparison(name, cases, root, directory / "outputs.png")
        written.append(directory)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for directory in render(args.report, args.output_dir, args.root):
        print(directory)


if __name__ == "__main__":
    main()