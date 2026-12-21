# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **0/1**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-webgpu-default-vision | image-seed-17 | 42.833 | 7.6267 | unqualified | [20261201112421798669-fb1ff6b9](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201112421798669-fb1ff6b9/report.json) |
| loopdet-s-f32-webgpu-default-vision | image-seed-29 | 43.071 | 6.6608 | unqualified | [20261201112421798669-fb1ff6b9](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201112421798669-fb1ff6b9/report.json) |

## Unqualified configurations

- loopdet-s-f32-webgpu-default-vision: full-model reference parity or repeat check failed
