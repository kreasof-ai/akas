# LoopDVR vision inference

[All showcases](README.md)

## Radeon RX 6700 XT: HIP and WebGPU

**LoopDet, LoopSeg and LoopPose · S/M/L/X · FP32 · 640×640 deterministic RGB fixtures · AMD Radeon RX 6700 XT**

All twelve model variants have retained, deterministic HIP runs. LoopSeg uses
the exact-reference arithmetic path and `matrix_exact` attention with per-row
block statistics. Each run retained three repetitions per fixture; every
logits, box, and mask check passed its independent reference tolerance.

The table adds the HIP latency beside the fastest retained WebGPU latency for
each seed. Speedup is WebGPU milliseconds divided by HIP milliseconds; higher
is better. Archived LoopSeg-S and LoopSeg-X WebGPU attempts did not pass, so
there is no qualified WebGPU comparator for those two variants.

![LoopDet, LoopSeg and LoopPose latency on the AMD Radeon RX 6700 XT comparing WebGPU and HIP.](../assets/loopdvr/hip-webgpu.svg)

| Model | WebGPU seed 17 | HIP seed 17 | HIP speed | WebGPU seed 29 | HIP seed 29 | HIP speed | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LoopDet-S | 41.76 ms | 21.11 ms | 1.9787× | 41.36 ms | 21.33 ms | 1.9389× | [HIP](https://github.com/kreasof-ai/akas/blob/718df12ae493a788f3f60ebae6124a12f3fdcc24/benchmarks/runs/20261218111001001447-92dcf18f/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201113137556382-be9649cb/report.json) |
| LoopSeg-S | — | 112.47 ms | — | — | 112.06 ms | — | [HIP](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210517924181-20f59596/report.json) |
| LoopPose-S | 42.32 ms | 20.67 ms | 2.0469× | 42.08 ms | 20.66 ms | 2.0366× | [HIP](https://github.com/kreasof-ai/akas/blob/ffd11def0fbb827b7a6cc132a69d2e2726a1471f/benchmarks/runs/20261218112527736431-32fd3ef1/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201113752023532-b5e2a2e1/report.json) |
| LoopDet-M | 63.31 ms | 32.65 ms | 1.9394× | 64.21 ms | 32.62 ms | 1.9684× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218113209637880-c5201628/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201114048789887-c0296536/report.json) |
| LoopSeg-M | 246.55 ms | 77.48 ms | 3.1822× | 249.12 ms | 76.65 ms | 3.2503× | [HIP](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210537143530-1c81bf5a/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102233264691-9bbca851/report.json) |
| LoopPose-M | 63.90 ms | 33.69 ms | 1.8965× | 64.04 ms | 33.55 ms | 1.9090× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218114552533051-716e828a/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/afe545b69cceb4ab5b0e001a1c2849a0117191db/benchmarks/runs/20261201114539319528-a5a396a7/report.json) |
| LoopDet-L | 93.39 ms | 46.46 ms | 2.0104× | 93.53 ms | 46.46 ms | 2.0133× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115103374116-4b06bd9a/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/370e3b6e3366c29eba34b36ec5a44b577c1a03c1/benchmarks/runs/20261201114830121283-85cdabb5/report.json) |
| LoopSeg-L | 123.01 ms | 55.63 ms | 2.2114× | 116.95 ms | 55.58 ms | 2.1042× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115550834493-61374d84/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/aeec6affd6492acb9bc9ed4d17d62a9afa8d76a8/benchmarks/runs/20261201115056206241-cd8d6afa/report.json) |
| LoopPose-L | 96.01 ms | 47.75 ms | 2.0107× | 95.79 ms | 47.96 ms | 1.9974× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115709473789-4b1e20ba/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115155174158-c616e64c/report.json) |
| LoopDet-X | 114.42 ms | 55.05 ms | 2.0782× | 114.28 ms | 55.46 ms | 2.0604× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115838308110-c1dd677a/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115306372756-2d7ed738/report.json) |
| LoopSeg-X | — | 818.32 ms | — | — | 818.27 ms | — | [HIP](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210553625413-d90ae464/report.json) |
| LoopPose-X | 121.00 ms | 56.56 ms | 2.1393× | 121.94 ms | 57.14 ms | 2.1340× | [HIP](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218120406673135-2465a622/report.json) · [WebGPU](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261201115636506161-91237463/report.json) |

The original LoopDet and LoopPose runs come from the 12-model campaign. The
three exact LoopSeg S/M/X runs are the final requalification campaign; LoopSeg-L
passed in the original campaign. Fetch any run to inspect its source snapshot,
reference fixture, vision program, phase manifests, kernel evidence, and raw
samples. For example:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220210517924181-20f59596
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261218111001001447-92dcf18f
```

The showcase uses archived evidence, not a local `build/` bundle or campaign
directory. The plot manifest at `docs/assets/loopdvr/plot.json` maps each model
to its archived run IDs. Regenerate the plot after fetching those runs:

```sh
uv run --no-sync python -m tools.vision_plot \
  docs/assets/loopdvr/plot.json \
  docs/assets/loopdvr/hip-webgpu.svg
```
