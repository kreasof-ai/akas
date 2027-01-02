"""LFM2.5-2.6B Q4_0 HIP benchmark on the canonical long-context workload."""

from pathlib import Path

from tools.model_benchmark import Profile, main


PROFILE = Profile(
    id="lfm2.5-2.6b",
    model="LiquidAI/LFM2.5-2.6B",
    source=dict(
        repo="LiquidAI/LFM2.5-2.6B-GGUF",
        revision="e7caca5d835a3901a8e0d63e94009429bafafdfc",
        file="LFM2.5-2.6B-Q4_0.gguf",
    ),
    checkpoint_sha256="e1a61bf937bc60726e18626e97f7ee9bfd2574d95744c2ed909de98b78006fbe",
    definition="akas.models.lfm2:LFM2",
    weight_format="q4_0",
    file_type=2,
    checkpoint=Path("build/checkpoints/lfm2.5-2.6b/q4_0.gguf"),
    program=Path("build/hip-lfm2-comparison/program-best"),
    binary=Path("build/baselines/llama-hip/llama-server.exe"),
    vocab=128000,
    optimized_options={},
    trials=8,
    chunk=512,
    provider="hip",
    script=__file__,
)


if __name__ == "__main__":
    main(PROFILE)
