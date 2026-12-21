"""LFM3-1.7B QAD Q4_0 HIP benchmark on the canonical long-context workload."""

from dataclasses import replace
from pathlib import Path

from tools.lfm3_benchmark import PROFILE as BASE_PROFILE
from tools.model_benchmark import main


PROFILE = replace(
    BASE_PROFILE,
    program=Path("build/hip-lfm3-comparison/program"),
    binary=Path("build/baselines/llama-hip/llama-server.exe"),
    optimized_options={},
    trials=4,
    chunk=512,
    provider="hip",
    script=__file__,
)


if __name__ == "__main__":
    main(PROFILE)
