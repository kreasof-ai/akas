"""Matched archived-WebGPU reference for the LFM2.5 HIP comparison."""

from dataclasses import replace
from pathlib import Path

from tools.lfm2_hip_benchmark import PROFILE as HIP_PROFILE
from tools.model_benchmark import main


PROFILE = replace(
    HIP_PROFILE,
    program=Path("build/hip-lfm2-comparison/webgpu-best-reconstructed"),
    binary=Path("build/baselines/llama-vulkan/llama-server.exe"),
    provider="webgpu",
    script=__file__,
)


if __name__ == "__main__":
    main(PROFILE)
