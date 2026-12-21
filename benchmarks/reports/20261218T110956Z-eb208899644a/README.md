# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **9/12**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-hip-default-vision | image-seed-17 | 21.107 | 0.0012074 | passed | [20261218111001001447-92dcf18f](https://github.com/kreasof-ai/akas/blob/718df12ae493a788f3f60ebae6124a12f3fdcc24/benchmarks/runs/20261218111001001447-92dcf18f/report.json) |
| loopdet-s-f32-hip-default-vision | image-seed-29 | 21.332 | 0.00038815 | passed | [20261218111001001447-92dcf18f](https://github.com/kreasof-ai/akas/blob/718df12ae493a788f3f60ebae6124a12f3fdcc24/benchmarks/runs/20261218111001001447-92dcf18f/report.json) |
| loopseg-s-f32-hip-default-vision | image-seed-17 | 29.827 | 0.12272 | unqualified | [20261218112252290226-c96e0dd2](https://github.com/kreasof-ai/akas/blob/83fc9ec6f1cb41fc7bb2575e0d6d9c7ee9aafe15/benchmarks/runs/20261218112252290226-c96e0dd2/report.json) |
| loopseg-s-f32-hip-default-vision | image-seed-29 | 30.144 | 0.022629 | unqualified | [20261218112252290226-c96e0dd2](https://github.com/kreasof-ai/akas/blob/83fc9ec6f1cb41fc7bb2575e0d6d9c7ee9aafe15/benchmarks/runs/20261218112252290226-c96e0dd2/report.json) |
| looppose-s-f32-hip-default-vision | image-seed-17 | 20.675 | 6.175e-05 | passed | [20261218112527736431-32fd3ef1](https://github.com/kreasof-ai/akas/blob/ffd11def0fbb827b7a6cc132a69d2e2726a1471f/benchmarks/runs/20261218112527736431-32fd3ef1/report.json) |
| looppose-s-f32-hip-default-vision | image-seed-29 | 20.664 | 4.9591e-05 | passed | [20261218112527736431-32fd3ef1](https://github.com/kreasof-ai/akas/blob/ffd11def0fbb827b7a6cc132a69d2e2726a1471f/benchmarks/runs/20261218112527736431-32fd3ef1/report.json) |
| loopdet-m-f32-hip-default-vision | image-seed-17 | 32.647 | 0.00034809 | passed | [20261218113209637880-c5201628](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218113209637880-c5201628/report.json) |
| loopdet-m-f32-hip-default-vision | image-seed-29 | 32.621 | 0.00041485 | passed | [20261218113209637880-c5201628](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218113209637880-c5201628/report.json) |
| loopseg-m-f32-hip-default-vision | image-seed-17 | 42.050 | 0.0038278 | unqualified | [20261218114343553458-569937d8](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218114343553458-569937d8/report.json) |
| loopseg-m-f32-hip-default-vision | image-seed-29 | 41.919 | 0.0022111 | unqualified | [20261218114343553458-569937d8](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218114343553458-569937d8/report.json) |
| looppose-m-f32-hip-default-vision | image-seed-17 | 33.693 | 6.8665e-05 | passed | [20261218114552533051-716e828a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218114552533051-716e828a/report.json) |
| looppose-m-f32-hip-default-vision | image-seed-29 | 33.545 | 4.4823e-05 | passed | [20261218114552533051-716e828a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218114552533051-716e828a/report.json) |
| loopdet-l-f32-hip-default-vision | image-seed-17 | 46.455 | 0.0060568 | passed | [20261218115103374116-4b06bd9a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115103374116-4b06bd9a/report.json) |
| loopdet-l-f32-hip-default-vision | image-seed-29 | 46.458 | 0.00073528 | passed | [20261218115103374116-4b06bd9a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115103374116-4b06bd9a/report.json) |
| loopseg-l-f32-hip-default-vision | image-seed-17 | 55.625 | 0.00032759 | passed | [20261218115550834493-61374d84](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115550834493-61374d84/report.json) |
| loopseg-l-f32-hip-default-vision | image-seed-29 | 55.580 | 0.000494 | passed | [20261218115550834493-61374d84](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115550834493-61374d84/report.json) |
| looppose-l-f32-hip-default-vision | image-seed-17 | 47.751 | 7.3433e-05 | passed | [20261218115709473789-4b1e20ba](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115709473789-4b1e20ba/report.json) |
| looppose-l-f32-hip-default-vision | image-seed-29 | 47.958 | 4.7684e-05 | passed | [20261218115709473789-4b1e20ba](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115709473789-4b1e20ba/report.json) |
| loopdet-x-f32-hip-default-vision | image-seed-17 | 55.055 | 6.0081e-05 | passed | [20261218115838308110-c1dd677a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115838308110-c1dd677a/report.json) |
| loopdet-x-f32-hip-default-vision | image-seed-29 | 55.465 | 6.1035e-05 | passed | [20261218115838308110-c1dd677a](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218115838308110-c1dd677a/report.json) |
| loopseg-x-f32-hip-default-vision | image-seed-17 | 63.951 | 0.32076 | unqualified | [20261218120243428022-6baa0ace](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218120243428022-6baa0ace/report.json) |
| loopseg-x-f32-hip-default-vision | image-seed-29 | 64.440 | 0.16134 | unqualified | [20261218120243428022-6baa0ace](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218120243428022-6baa0ace/report.json) |
| looppose-x-f32-hip-default-vision | image-seed-17 | 56.562 | 6.628e-05 | passed | [20261218120406673135-2465a622](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218120406673135-2465a622/report.json) |
| looppose-x-f32-hip-default-vision | image-seed-29 | 57.140 | 8.8215e-05 | passed | [20261218120406673135-2465a622](https://github.com/kreasof-ai/akas/blob/246e73463df9ca0af03d5478c46284c6d9a758c7/benchmarks/runs/20261218120406673135-2465a622/report.json) |

## Unqualified configurations

- loopseg-s-f32-hip-default-vision: full-model reference parity or repeat check failed
- loopseg-m-f32-hip-default-vision: full-model reference parity or repeat check failed
- loopseg-x-f32-hip-default-vision: full-model reference parity or repeat check failed
