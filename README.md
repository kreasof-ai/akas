<p align="center">
  <img src="logo/logo-black.svg#gh-light-mode-only" alt="AKAS" width="420">
  <img src="logo/logo-white.svg#gh-dark-mode-only" alt="AKAS" width="420">
</p>

<h1 align="center">Compiler-first model inference.</h1>

<p align="center">
  <a href="https://deepwiki.com/kreasof-ai/akas"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
  <a href="https://kreasof.my.id/projects/tensor"><img alt="Documentation" src="https://img.shields.io/website/http/kreasof.my.id/projects/akas.svg?down_color=red&down_message=offline&up_message=online"></a>
</p>


<p align="center">
  Compose models in pure Python, fuse a whole model at compile time. <br> 
  Serve AOT-compiled .tbin programs without PyTorch or TileLang at runtime.
</p>

<p align="center">
  <code>Model Graph</code> → <code>Graph Compiler</code> → <code>akas optimize</code> → <code>akas serve</code>
</p>


AKAS is an inference engine built on [Tensor](https://github.com/kreasof-ai/tensor).
It owns model definitions, checkpoint loading, request scheduling, persistent state,
generation and serving. Tensor provides compilation and device execution.

[Benchmark showcases](docs/showcase/README.md) ·
[Tiered cache on SWE-bench](docs/showcase/cache-backend.md) ·
[Guides](docs/README.md)

[Boot the SenseNova camera provider on a fresh L40S](src/akas/models/sensenova_decision/README.md#fresh-l40s-provider)

## Getting started

Use Python 3.12. `uv.lock` pins Tensor to a published Git revision.

```sh
uv sync --locked --extra compiler --extra serving
uv run --no-sync python tools/bootstrap_nvrtc.py --out build/nvrtc-12.9
export TENSOR_NVRTC_HOME="$PWD/build/nvrtc-12.9"
```

The compiler is needed to build programs. Precompiled programs run without compiler
packages. Optional extras are `webgpu`, `serving`, `reference`, and `cloud`.

Optimize a serving deployment by giving the checkpoint, workload and time budget.
AKAS detects the model/backend and chooses inference settings:

```sh
akas optimize --model /path/to/model.gguf --workload standard-v1 \
  --budget 30m --out build/deployment
akas serve --deployment build/deployment/deployment.json
```

Install the `serving` extra for this workflow. See the
[optimization guide](docs/optimization.md) for resource constraints, measurements
and resuming a search. To control compilation directly, use the model definition
and shared compiler. Kernel beam search runs by default:

```sh
akas compile --definition akas.models.lfm2.model:LFM2 \
  --checkpoint /path/to/model.gguf --out build/model \
  --config '{"geometries":[[1,1],[1,128]],"max_requests":1,"max_context":4096,"provider":"cuda","target":"sm_89"}'
akas generate --definition akas.models.lfm2.model:LFM2 \
  --model /path/to/model.gguf --bundle build/model --prompt Hello --max-tokens 32
```

Supported checkpoint formats and operation implementations depend on the model
and provider. See the [model declarations](src/akas/models/README.md).

Use `akas bench` for repeated prompt/decode measurements across batch sizes and
context lengths. `akas bench --help` lists compilation, timing, baseline comparison
and scaling regression options. `akas serve --factory module:callable` runs the
shared HTTP server with a caller-supplied service factory.

For an existing compiled token program, use the built-in service factory:

```sh
akas serve --factory akas.serving.http:service --config '{
  "definition":"akas.models.lfm2.model:LFM2MoE", "model_id":"lfm",
  "checkpoint":"build/checkpoints/lfm2.5-24b-a2b-fp8",
  "bundle":"build/lfm25-sealkv-staged",
  "scheduler":{"prefill_chunk":2048,"prefill_priority":false},
  "cache":{"gpu_slots":1,"ram_bytes":8589934592}
}'
```

Point an OpenAI client at `http://127.0.0.1:8103/v1` with model `lfm`.
`GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`
support model discovery and single greedy text requests (`temperature: 0`).
Use a string or token IDs for completions, or text role/content messages for
chat. Set `stream: true` for SSE deltas and `stream_options.include_usage: true`
for a final usage chunk with `prompt_tokens_details.cached_tokens`. Text
requires a decoder; chat also requires a ChatML tokenizer or service formatter.
Sampling, string stops, tool calling and logprobs are unsupported.

`POST /generate` accepts `input_ids` or `text` and `sampling_params` with
`max_new_tokens`, `ignore_eos` and `stop_token_ids`. It streams cumulative IDs
by default; use `stream: false` for JSON. `/tokenize` and `/detokenize` convert
text and IDs. `/health`, `/server_info` and `/metrics` expose health, capacity
and cache counters. See [SWE-bench cache replay](docs/benchmarking.md#replay-swe-bench-cache-traffic)
to stress this API with frozen multi-turn requests.

The package layout is documented beside the implementation:

- [Models](src/akas/models/README.md): architecture, checkpoint mapping and composition.
- [Quantization](src/akas/quantization/README.md): format-owned storage, codecs and kernels.
- [Operations](src/akas/ops/README.md): shared TileLang kernels, backend decisions and a beginner authoring guide.
- [Caching](src/akas/cache/README.md): reusable checkpoints, tier placement and layerwise restore.
- [Compilation](src/akas/compilation/README.md): graph composition, optimization, program building and default tuning.
- [Optimization](src/akas/optimization/README.md): autonomous compilation, serving measurement and deployment selection.
- [Benchmarking](src/akas/benchmarking/README.md): measurements, reproducible run history and schedule reuse.
- [Execution](src/akas/execution/README.md): shared request state and phase execution.

[The complete bigram model](examples/models/bigram/) demonstrates the uniform
model declaration and request lifecycle. [The residual graph](examples/graphs/residual/)
demonstrates standalone numerical composition using existing operations. `tests/support` contains synthetic checkpoints and
independent numerical oracles used by core tests.

```sh
uv run --no-sync python -m pytest
uv build
```

Read the [guides](docs/README.md) to extend the engine.
[Benchmark history](benchmarks/README.md) records measurements by source, hardware,
workload and configuration, with qualified schedules available for later searches.
