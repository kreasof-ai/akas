# Image forward optimization

Synchronized full forward includes input upload and raw output readback. Numerical checks compare the exact compiled binary with independent upstream FP32 output on the fixed normalized RGB fixtures; this is not COCO AP measurement.

Workload: `vision-640-v1`. Qualified configurations: **0/2**.

| Configuration | Case | Median ms | Maximum abs. error | Qualification | Run |
| --- | --- | ---: | ---: | --- | --- |
| loopseg-s-f32-webgpu-default-vision | — | — | — | unqualified | [20261201104838923539-0d7dd777](https://github.com/kreasof-ai/akas/blob/e9175cc934b6b0de4850fc5811ab7771b16e93aa/benchmarks/runs/20261201104838923539-0d7dd777/report.json) |
| loopseg-x-f32-webgpu-default-vision | — | — | — | unqualified | [20261201104910292507-cb8f4e55](https://github.com/kreasof-ai/akas/blob/e9175cc934b6b0de4850fc5811ab7771b16e93aa/benchmarks/runs/20261201104910292507-cb8f4e55/report.json) |

## Unqualified configurations

- loopseg-s-f32-webgpu-default-vision: FileNotFoundError: [Errno 2] No such file or directory: 'D:\\Workspace\\kreasof-ai\\github\\akas\\build\\loopdvr-segmentation-reference-order\\loopseg-s-f32-webgpu-default-vision\\candidate\\program\\search-cache\\f40471e0ea62a8019584980234a4ed5366e59220e9e900e864f936f1555a48df.progress.json.a37649119a88442581c96b92a7bc8670.tmp'
- loopseg-x-f32-webgpu-default-vision: FileNotFoundError: [Errno 2] No such file or directory: 'D:\\Workspace\\kreasof-ai\\github\\akas\\build\\loopdvr-segmentation-reference-order\\loopseg-x-f32-webgpu-default-vision\\candidate\\program\\search-cache\\3c5c60ef2efef66ce334b8d205a10aaf20f92fa58c54931feec8a7f0a95d1019.progress.json.8b20ece0440142ec983a7cc1abe5c635.tmp'
