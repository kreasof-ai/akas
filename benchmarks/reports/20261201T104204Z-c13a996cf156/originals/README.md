# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **0/2**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopseg-s-f32-webgpu-default-vision | image-seed-17 | 309.171 | 0.027359 | unqualified | [20261201104209800966-fe639ecb](../../runs/20261201104209800966-fe639ecb/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-29 | 307.522 | 0.037369 | unqualified | [20261201104209800966-fe639ecb](../../runs/20261201104209800966-fe639ecb/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-17 | 974.121 | 0.82005 | unqualified | [20261201104324214322-e24291a3](../../runs/20261201104324214322-e24291a3/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-29 | 971.674 | 0.19478 | unqualified | [20261201104324214322-e24291a3](../../runs/20261201104324214322-e24291a3/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: full-model reference parity or repeat check failed
- loopseg-x-f32-webgpu-default-vision: full-model reference parity or repeat check failed
