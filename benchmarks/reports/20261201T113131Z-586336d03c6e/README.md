# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **9/12**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-webgpu-default-vision | image-seed-17 | 41.765 | 0.0011559 | passed | [20261201113137556382-be9649cb](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201113137556382-be9649cb/report.json) |
| loopdet-s-f32-webgpu-default-vision | image-seed-29 | 41.360 | 0.00040483 | passed | [20261201113137556382-be9649cb](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201113137556382-be9649cb/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-17 | 63.708 | 0.042786 | unqualified | [20261201113634116075-048c98a1](https://github.com/kreasof-ai/akas/blob/b9b5d31a925c3fcd10b0fce2b1e72d0703082165/benchmarks/runs/20261201113634116075-048c98a1/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-29 | 65.010 | 0.032547 | unqualified | [20261201113634116075-048c98a1](https://github.com/kreasof-ai/akas/blob/b9b5d31a925c3fcd10b0fce2b1e72d0703082165/benchmarks/runs/20261201113634116075-048c98a1/report.json) |
| looppose-s-f32-webgpu-default-vision | image-seed-17 | 42.318 | 5.1022e-05 | passed | [20261201113752023532-b5e2a2e1](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201113752023532-b5e2a2e1/report.json) |
| looppose-s-f32-webgpu-default-vision | image-seed-29 | 42.084 | 1.812e-05 | passed | [20261201113752023532-b5e2a2e1](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201113752023532-b5e2a2e1/report.json) |
| loopdet-m-f32-webgpu-default-vision | image-seed-17 | 63.314 | 0.00064659 | passed | [20261201114048789887-c0296536](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201114048789887-c0296536/report.json) |
| loopdet-m-f32-webgpu-default-vision | image-seed-29 | 64.211 | 0.00060081 | passed | [20261201114048789887-c0296536](https://github.com/kreasof-ai/akas/blob/4ffc76d4607246a186df35465450ce09bf504e32/benchmarks/runs/20261201114048789887-c0296536/report.json) |
| loopseg-m-f32-webgpu-default-vision | image-seed-17 | 87.403 | 0.0058582 | unqualified | [20261201114422224487-6b2e89b1](https://github.com/kreasof-ai/akas/blob/8fdf83cedeab2469f3092ae32a7259cbeeeef351/benchmarks/runs/20261201114422224487-6b2e89b1/report.json) |
| loopseg-m-f32-webgpu-default-vision | image-seed-29 | 87.803 | 0.0027099 | unqualified | [20261201114422224487-6b2e89b1](https://github.com/kreasof-ai/akas/blob/8fdf83cedeab2469f3092ae32a7259cbeeeef351/benchmarks/runs/20261201114422224487-6b2e89b1/report.json) |
| looppose-m-f32-webgpu-default-vision | image-seed-17 | 63.898 | 5.8174e-05 | passed | [20261201114539319528-a5a396a7](https://github.com/kreasof-ai/akas/blob/afe545b69cceb4ab5b0e001a1c2849a0117191db/benchmarks/runs/20261201114539319528-a5a396a7/report.json) |
| looppose-m-f32-webgpu-default-vision | image-seed-29 | 64.036 | 6.7234e-05 | passed | [20261201114539319528-a5a396a7](https://github.com/kreasof-ai/akas/blob/afe545b69cceb4ab5b0e001a1c2849a0117191db/benchmarks/runs/20261201114539319528-a5a396a7/report.json) |
| loopdet-l-f32-webgpu-default-vision | image-seed-17 | 93.394 | 0.0036688 | passed | [20261201114830121283-85cdabb5](https://github.com/kreasof-ai/akas/blob/370e3b6e3366c29eba34b36ec5a44b577c1a03c1/benchmarks/runs/20261201114830121283-85cdabb5/report.json) |
| loopdet-l-f32-webgpu-default-vision | image-seed-29 | 93.534 | 0.00089836 | passed | [20261201114830121283-85cdabb5](https://github.com/kreasof-ai/akas/blob/370e3b6e3366c29eba34b36ec5a44b577c1a03c1/benchmarks/runs/20261201114830121283-85cdabb5/report.json) |
| loopseg-l-f32-webgpu-default-vision | image-seed-17 | 123.009 | 0.00078011 | passed | [20261201115056206241-cd8d6afa](https://github.com/kreasof-ai/akas/blob/aeec6affd6492acb9bc9ed4d17d62a9afa8d76a8/benchmarks/runs/20261201115056206241-cd8d6afa/report.json) |
| loopseg-l-f32-webgpu-default-vision | image-seed-29 | 116.953 | 0.00076103 | passed | [20261201115056206241-cd8d6afa](https://github.com/kreasof-ai/akas/blob/aeec6affd6492acb9bc9ed4d17d62a9afa8d76a8/benchmarks/runs/20261201115056206241-cd8d6afa/report.json) |
| looppose-l-f32-webgpu-default-vision | image-seed-17 | 96.014 | 4.7207e-05 | passed | [20261201115155174158-c616e64c](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115155174158-c616e64c/report.json) |
| looppose-l-f32-webgpu-default-vision | image-seed-29 | 95.792 | 6.3419e-05 | passed | [20261201115155174158-c616e64c](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115155174158-c616e64c/report.json) |
| loopdet-x-f32-webgpu-default-vision | image-seed-17 | 114.417 | 4.6253e-05 | passed | [20261201115306372756-2d7ed738](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115306372756-2d7ed738/report.json) |
| loopdet-x-f32-webgpu-default-vision | image-seed-29 | 114.279 | 3.5286e-05 | passed | [20261201115306372756-2d7ed738](https://github.com/kreasof-ai/akas/blob/34f48fe08e865818736f8864961eccb8723d4f21/benchmarks/runs/20261201115306372756-2d7ed738/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-17 | 141.901 | 0.54799 | unqualified | [20261201115532540161-d8917bfb](https://github.com/kreasof-ai/akas/blob/9a719661a1437e23f061db8d4ebf36f7346fcfeb/benchmarks/runs/20261201115532540161-d8917bfb/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-29 | 139.292 | 0.19086 | unqualified | [20261201115532540161-d8917bfb](https://github.com/kreasof-ai/akas/blob/9a719661a1437e23f061db8d4ebf36f7346fcfeb/benchmarks/runs/20261201115532540161-d8917bfb/report.json) |
| looppose-x-f32-webgpu-default-vision | image-seed-17 | 121.003 | 5.3883e-05 | passed | [20261201115636506161-91237463](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261201115636506161-91237463/report.json) |
| looppose-x-f32-webgpu-default-vision | image-seed-29 | 121.936 | 9.8228e-05 | passed | [20261201115636506161-91237463](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261201115636506161-91237463/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: full-model reference parity or repeat check failed
- loopseg-m-f32-webgpu-default-vision: full-model reference parity or repeat check failed
- loopseg-x-f32-webgpu-default-vision: full-model reference parity or repeat check failed
