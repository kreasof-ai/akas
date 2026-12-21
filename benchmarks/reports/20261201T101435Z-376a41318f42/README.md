# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **10/12**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopdet-s-f32-webgpu-default-vision | image-seed-17 | 144.965 | 0.0017729 | passed | [20261201101441661633-2ee442ee](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101441661633-2ee442ee/report.json) |
| loopdet-s-f32-webgpu-default-vision | image-seed-29 | 143.109 | 0.00035572 | passed | [20261201101441661633-2ee442ee](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101441661633-2ee442ee/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-17 | 173.213 | 0.061325 | unqualified | [20261201101631543311-684bd862](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101631543311-684bd862/report.json) |
| loopseg-s-f32-webgpu-default-vision | image-seed-29 | 172.294 | 0.020691 | unqualified | [20261201101631543311-684bd862](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101631543311-684bd862/report.json) |
| looppose-s-f32-webgpu-default-vision | image-seed-17 | 149.761 | 2.5988e-05 | passed | [20261201101721273489-0b37787b](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101721273489-0b37787b/report.json) |
| looppose-s-f32-webgpu-default-vision | image-seed-29 | 148.738 | 4.3154e-05 | passed | [20261201101721273489-0b37787b](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101721273489-0b37787b/report.json) |
| loopdet-m-f32-webgpu-default-vision | image-seed-17 | 229.664 | 0.00053024 | passed | [20261201101835382794-f77eb2fe](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101835382794-f77eb2fe/report.json) |
| loopdet-m-f32-webgpu-default-vision | image-seed-29 | 230.092 | 0.00054646 | passed | [20261201101835382794-f77eb2fe](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201101835382794-f77eb2fe/report.json) |
| loopseg-m-f32-webgpu-default-vision | image-seed-17 | 246.553 | 0.0023603 | passed | [20261201102233264691-9bbca851](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102233264691-9bbca851/report.json) |
| loopseg-m-f32-webgpu-default-vision | image-seed-29 | 249.121 | 0.0017343 | passed | [20261201102233264691-9bbca851](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102233264691-9bbca851/report.json) |
| looppose-m-f32-webgpu-default-vision | image-seed-17 | 224.175 | 6.9618e-05 | passed | [20261201102349536805-b0e0967e](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102349536805-b0e0967e/report.json) |
| looppose-m-f32-webgpu-default-vision | image-seed-29 | 224.847 | 7.3433e-05 | passed | [20261201102349536805-b0e0967e](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102349536805-b0e0967e/report.json) |
| loopdet-l-f32-webgpu-default-vision | image-seed-17 | 347.605 | 0.0044546 | passed | [20261201102601551422-c265c5a9](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102601551422-c265c5a9/report.json) |
| loopdet-l-f32-webgpu-default-vision | image-seed-29 | 344.169 | 0.0012569 | passed | [20261201102601551422-c265c5a9](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102601551422-c265c5a9/report.json) |
| loopseg-l-f32-webgpu-default-vision | image-seed-17 | 373.645 | 0.00085068 | passed | [20261201102754106865-092c3e00](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102754106865-092c3e00/report.json) |
| loopseg-l-f32-webgpu-default-vision | image-seed-29 | 371.063 | 0.00037384 | passed | [20261201102754106865-092c3e00](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102754106865-092c3e00/report.json) |
| looppose-l-f32-webgpu-default-vision | image-seed-17 | 347.931 | 9.1076e-05 | passed | [20261201102843029722-ffe64f6f](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102843029722-ffe64f6f/report.json) |
| looppose-l-f32-webgpu-default-vision | image-seed-29 | 346.411 | 3.7193e-05 | passed | [20261201102843029722-ffe64f6f](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102843029722-ffe64f6f/report.json) |
| loopdet-x-f32-webgpu-default-vision | image-seed-17 | 380.816 | 4.4823e-05 | passed | [20261201102941251663-75bd6db3](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102941251663-75bd6db3/report.json) |
| loopdet-x-f32-webgpu-default-vision | image-seed-29 | 380.977 | 7.1049e-05 | passed | [20261201102941251663-75bd6db3](https://github.com/kreasof-ai/akas/blob/9158c03d9410de8239ebc93bd930f61feab13d26/benchmarks/runs/20261201102941251663-75bd6db3/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-17 | 423.354 | 0.79091 | unqualified | [20261201103142414304-33b694a3](https://github.com/kreasof-ai/akas/blob/680ad002b00d31c5a0cfad57845646fc6682145c/benchmarks/runs/20261201103142414304-33b694a3/report.json) |
| loopseg-x-f32-webgpu-default-vision | image-seed-29 | 406.357 | 0.18409 | unqualified | [20261201103142414304-33b694a3](https://github.com/kreasof-ai/akas/blob/680ad002b00d31c5a0cfad57845646fc6682145c/benchmarks/runs/20261201103142414304-33b694a3/report.json) |
| looppose-x-f32-webgpu-default-vision | image-seed-17 | 383.166 | 9.4414e-05 | passed | [20261201103235029577-609cc595](https://github.com/kreasof-ai/akas/blob/680ad002b00d31c5a0cfad57845646fc6682145c/benchmarks/runs/20261201103235029577-609cc595/report.json) |
| looppose-x-f32-webgpu-default-vision | image-seed-29 | 377.927 | 7.7724e-05 | passed | [20261201103235029577-609cc595](https://github.com/kreasof-ai/akas/blob/680ad002b00d31c5a0cfad57845646fc6682145c/benchmarks/runs/20261201103235029577-609cc595/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: full-model reference parity or repeat check failed
- loopseg-x-f32-webgpu-default-vision: full-model reference parity or repeat check failed
