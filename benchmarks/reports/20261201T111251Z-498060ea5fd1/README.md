# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **1/1**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-webgpu-default-vision | image-seed-17 | 49.604 | 0.00062084 | passed | [20261201111257325477-36418d70](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201111257325477-36418d70/report.json) |
| loopdet-s-f32-webgpu-default-vision | image-seed-29 | 50.093 | 0.00093555 | passed | [20261201111257325477-36418d70](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201111257325477-36418d70/report.json) |
