# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **0/2**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopseg-s-f32-webgpu-default-vision | — | — | — | unqualified | [20261201104023042498-8f0f3e99](https://github.com/kreasof-ai/akas/blob/680ad002b00d31c5a0cfad57845646fc6682145c/benchmarks/runs/20261201104023042498-8f0f3e99/report.json) |
| loopseg-x-f32-webgpu-default-vision | — | — | — | unqualified | [20261201104051213041-1384a70f](https://github.com/kreasof-ai/akas/blob/6972762e48243c553d90ae923c61dea270763d4e/benchmarks/runs/20261201104051213041-1384a70f/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: ValueError: search checkpoint frontier mismatch
- loopseg-x-f32-webgpu-default-vision: ValueError: search checkpoint frontier mismatch
