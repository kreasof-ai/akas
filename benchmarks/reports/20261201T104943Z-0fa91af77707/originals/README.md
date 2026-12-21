# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **0/2**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopseg-s-f32-webgpu-default-vision | image-seed-17 | 173.345 | 0.11012 | unqualified | [20261201104949105998-f04315ec](../../runs/20261201104949105998-f04315ec/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-29 | 173.405 | 0.021347 | unqualified | [20261201104949105998-f04315ec](../../runs/20261201104949105998-f04315ec/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-17 | 410.430 | 0.86562 | unqualified | [20261201105220467775-6adc3032](../../runs/20261201105220467775-6adc3032/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-29 | 407.149 | 0.1622 | unqualified | [20261201105220467775-6adc3032](../../runs/20261201105220467775-6adc3032/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: full-model reference parity or repeat check failed
- loopseg-x-f32-webgpu-default-vision: full-model reference parity or repeat check failed
