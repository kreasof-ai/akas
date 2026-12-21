# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **3/3**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopseg-s-f32-hip-default-vision | image-seed-17 | 112.473 | 0.0012169 | passed | [20261220210517924181-20f59596](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210517924181-20f59596/report.json) |
| loopseg-s-f32-hip-default-vision | image-seed-29 | 112.061 | 9.1553e-05 | passed | [20261220210517924181-20f59596](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210517924181-20f59596/report.json) |
| loopseg-m-f32-hip-default-vision | image-seed-17 | 77.479 | 0.00068045 | passed | [20261220210537143530-1c81bf5a](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210537143530-1c81bf5a/report.json) |
| loopseg-m-f32-hip-default-vision | image-seed-29 | 76.645 | 0.000494 | passed | [20261220210537143530-1c81bf5a](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210537143530-1c81bf5a/report.json) |
| loopseg-x-f32-hip-default-vision | image-seed-17 | 818.316 | 0.00015259 | passed | [20261220210553625413-d90ae464](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210553625413-d90ae464/report.json) |
| loopseg-x-f32-hip-default-vision | image-seed-29 | 818.265 | 0.00087738 | passed | [20261220210553625413-d90ae464](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220210553625413-d90ae464/report.json) |
