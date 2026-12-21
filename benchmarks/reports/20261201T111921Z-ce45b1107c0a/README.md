# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **1/1**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-webgpu-default-vision | image-seed-17 | 52.184 | 0.00071239 | passed | [20261201111926760035-6834fa0a](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201111926760035-6834fa0a/report.json) |
| loopdet-s-f32-webgpu-default-vision | image-seed-29 | 52.025 | 0.00069666 | passed | [20261201111926760035-6834fa0a](https://github.com/kreasof-ai/akas/blob/bfd419f62339d4381c14c1f26dcd96dc22105e04/benchmarks/runs/20261201111926760035-6834fa0a/report.json) |
