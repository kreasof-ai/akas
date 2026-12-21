"""Plot native vision-run latency from retained benchmark reports."""

import argparse
import json
from pathlib import Path


def load(path):
    path = Path(path)
    if path.is_dir():
        path /= "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def medians(report):
    return {
        row["case"]["id"]: row["median_ms"]
        for row in report.get("results", ())
        if row.get("status") == "ok"
    }


def plot(spec, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import StrMethodFormatter

    data = json.loads(Path(spec).read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "path",
            "svg.hashsalt": "akas-vision-showcase",
        }
    )
    cases = data.get("cases", ["image-seed-17", "image-seed-29"])
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 6.2), sharey=True)
    if len(cases) == 1:
        axes = [axes]
    labels = [row["label"] for row in data["models"]]
    positions = np.arange(len(labels))
    width = 0.36
    for axis, case in zip(axes, cases, strict=True):
        webgpu, hip = [], []
        for row in data["models"]:
            web = medians(load(row["webgpu"])) if row.get("webgpu") else {}
            hip_values = medians(load(row["hip"]))
            webgpu.append(web.get(case, np.nan))
            hip.append(hip_values[case])
        axis.bar(
            positions - width / 2,
            webgpu,
            width,
            label="WebGPU",
            color="#ea580c",
        )
        bars = axis.bar(
            positions + width / 2,
            hip,
            width,
            label="HIP",
            color="#2563eb",
        )
        for index, (bar, value) in enumerate(zip(bars, hip, strict=True)):
            base = webgpu[index]
            if np.isfinite(base):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{base / value:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#0f172a",
                )
        axis.set_title(case, loc="left", fontsize=14, fontweight="bold", pad=12)
        axis.set_yscale("log", base=10)
        axis.set_xticks(positions, labels, rotation=45, ha="right")
        axis.set_ylabel("Latency (ms, log scale)")
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#cbd5e1")
        axis.tick_params(colors="#475569")
    fig.suptitle(
        data.get("title", "LoopDVR on AMD Radeon RX 6700 XT"),
        x=0.07,
        y=0.97,
        ha="left",
        fontsize=22,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.07,
        0.895,
        data.get(
            "subtitle",
            "FP32 · 640×640 deterministic RGB fixtures · three repetitions per seed",
        ),
        fontsize=11,
        color="#475569",
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.15),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.07,
        0.045,
        "Bars show median full-forward latency; labels above HIP bars are WebGPU / HIP speedups.\n"
        "Missing WebGPU bars mean no qualified WebGPU run is retained for that variant.",
        fontsize=9,
        color="#475569",
        linespacing=1.5,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.31, wspace=0.12)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".svg", ".png"):
        fig.savefig(
            output.with_suffix(extension),
            dpi=160,
            facecolor="white",
            metadata={"Date": None} if extension == ".svg" else None,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.spec, args.output)


if __name__ == "__main__":
    main()
