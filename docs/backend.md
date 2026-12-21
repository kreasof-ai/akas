# Execution backends

AKAS can compile and run the same model declaration on CUDA, WebGPU, or HIP.
Select the backend with `--provider` on the command line or with `provider` in
the compile configuration. Programs are tied to their provider and target;
recompile rather than moving a bundle between backends.

| Backend | Typical hardware | Provider name | Target example |
| --- | --- | --- | --- |
| CUDA | NVIDIA GPUs | `cuda` | `sm_89` |
| WebGPU | Vulkan, Metal, or D3D12 devices | `webgpu` | adapter-dependent |
| HIP | AMD GPUs through ROCm or TheRock | `hip` | `gfx1031` |

`akas optimize --backend auto` detects the available backend. Use
`--backend cuda`, `--backend webgpu`, or `--backend hip` to select one
explicitly. See the [optimization guide](optimization.md) for deployment
searches and the [benchmarking guide](benchmarking.md) for reproducible
measurements.

## Compile and generate

Compilation runs kernel search by default. Choose an output directory for the
compiled bundle, then pass the same model definition and checkpoint to
`generate`:

```sh
uv run --no-sync akas compile \
  --definition akas.models.lfm2.model:LFM2 \
  --checkpoint /path/to/model.gguf \
  --out build/my-lfm2-cuda \
  --config '{"geometries":[[1,1],[1,128]],"max_requests":1,"max_context":4096,"provider":"cuda","target":"sm_89"}'

uv run --no-sync akas generate \
  --definition akas.models.lfm2.model:LFM2 \
  --model /path/to/model.gguf \
  --bundle build/my-lfm2-cuda \
  --provider cuda --prompt "Hello" --max-tokens 32
```

For WebGPU or HIP, change both the configuration and `--provider`:

```sh
uv run --no-sync akas compile \
  --definition akas.models.lfm2.model:LFM2 \
  --checkpoint /path/to/model.gguf \
  --out build/my-lfm2-webgpu \
  --config '{"geometries":[[1,1],[1,128]],"max_requests":1,"max_context":4096,"provider":"webgpu"}'

uv run --no-sync akas generate \
  --definition akas.models.lfm2.model:LFM2 \
  --model /path/to/model.gguf \
  --bundle build/my-lfm2-webgpu \
  --provider webgpu --prompt "Hello" --max-tokens 32
```

Compiled bundles under `build/` are local working artifacts, not source files.
Use any output directory that suits your workspace; they do not need to be
committed. A precompiled bundle can run without the compiler packages, but it
still requires its matching checkpoint, provider, and target.

## Backend setup

### CUDA

Install the CUDA compiler toolchain and point AKAS at it when NVRTC is not in a
standard location:

```sh
export TENSOR_NVRTC_HOME="$PWD/build/nvrtc-12.9"
```

Pass the NVIDIA compute capability as `target`, for example `sm_89` for an L40S.

### WebGPU

Install the `webgpu` extra. On systems with multiple graphics APIs, select the
Vulkan backend before running:

```powershell
$env:WGPU_BACKEND_TYPE = "Vulkan"
```

The WebGPU provider uses the adapter exposed by the platform. No CUDA or ROCm
compiler is needed.

### HIP

The AMD path uses TheRock HIP tools or a ROCm installation. For the RX 6700 XT,
the target is `gfx1031`. Set the toolchain before compiling:

```powershell
$env:TENSOR_HIP_HOME = "D:\path\to\therock-gfx1031"
$env:TENSOR_HIPCC = "$env:TENSOR_HIP_HOME\Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe"
$env:TENSOR_HIP = "1"
$env:AKAS_COMPILE_WORKERS = "4"  # optional parallel kernel compilation
```

Then compile with `provider` set to `hip` and `target` set to the GPU
architecture:

```sh
uv run --no-sync akas compile \
  --definition akas.models.lfm3:LFM3 \
  --checkpoint /path/to/lfm3-q4_0.gguf \
  --out build/my-lfm3-hip \
  --config '{"geometries":[[1,1],[1,32]],"max_requests":1,"max_context":4096,"provider":"hip","target":"gfx1031"}'

uv run --no-sync akas generate \
  --definition akas.models.lfm3:LFM3 \
  --model /path/to/lfm3-q4_0.gguf \
  --bundle build/my-lfm3-hip \
  --provider hip --prompt "Hello" --max-tokens 8
```

`akas.compilation.targets.resolve_target("hip")` queries the active HIP device
and falls back to `gfx1031` for GPU-free builds. Pass an explicit target when
cross-building for another AMDGPU.

## Numerical and performance checks

A successful compile is not a qualification. Benchmark the exact bundle and
checkpoint with the canonical workload, then compare against a compatible
historical run using the same timing protocol. Preserve the run records and
qualification evidence rather than relying on a one-off latency probe. See
[benchmarking](benchmarking.md), [operations](operations.md), and the retained
model pages under [showcase](showcase/README.md) for reproduction commands.
