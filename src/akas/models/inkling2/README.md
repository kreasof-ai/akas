# Inkling 2 Mini

`Inkling2Mini` runs the text decoder from the official mixed NVFP4/MXFP8
checkpoint. The loader validates the original safetensors layouts and keeps
expert banks compressed in memory. The CUDA projections unpack tiles into BF16
operands and accumulate in FP32. The middle layers share weight buffers and
retain independent convolution histories and BF16 key/value caches for each
pass. Local layers keep a circular cache and global layers retain the request's
full context. Vision inputs and the DSpark draft head are outside this text
path. Single-user chat uses the checkpoint template's default thinking effort.

The [benchmark declaration](../../../../benchmarks/models/inkling-2-mini.json)
pins the checkpoint revision. Stage that snapshot at
`build/checkpoints/inkling-2-mini`. Compile the comparison program on an L40S:

```sh
uv run --no-sync akas compile \
  --definition akas.models.inkling2:Inkling2Mini \
  --checkpoint build/checkpoints/inkling-2-mini \
  --out build/inkling-2-mini/program \
  --config '{"geometries":[[1,1],[4,1],[16,1],[64,1],[1,2048],[4,2048]],"max_requests":64,"max_context":2176,"target":"sm_89"}'
```

Use the shared `concurrent-prefill-v1` workload for the L40S comparison. Its
bursts submit 1, 4, 16, 64 or 256 independent requests with 2,048 input tokens
and 128 generated tokens. Concurrent arrivals can exceed the number of
resident slots. For example, 256 resident requests at the end of this workload
would require 57 GiB for BF16 KV payloads alone.

```sh
uv run --no-sync python -m tools.baselines vllm inkling-2-mini \
  --optimized --streaming --workload concurrent-prefill-v1 \
  --seconds 3600 --history build/inkling-2-mini/evidence
uv run --no-sync python -m tools.baselines sglang inkling-2-mini \
  --runtime-source "$inkling_sglang_source" \
  --models "$inkling_sglang_models" \
  --optimized --streaming --workload concurrent-prefill-v1 \
  --seconds 3600 --history build/inkling-2-mini/evidence
uv run --no-sync python -m tools.baselines akas inkling-2-mini \
  --bundle build/inkling-2-mini/program \
  --optimized --streaming --workload concurrent-prefill-v1 \
  --seconds 3600 --history build/inkling-2-mini/evidence
```

The comparison program has 64 resident slots, decode batches of 1, 4, 16 and
64, and whole-prompt prefill for groups of 1 and 4. The runner records each
whole burst with three repetitions after one warmup. The vLLM build needs its
[Ampere and Ada support](https://github.com/vllm-project/vllm/pull/69165).
The stock SGLang build rejects the L40S during NVFP4 expert initialization.
Run `20261127085712918566-705acbf1` contains the Ada-compatible SGLang source in
`dependencies/sglang/source.tar.gz`. Point `inkling_sglang_source` to its
extracted directory and `inkling_sglang_models` to `benchmarks/models` in the
extracted AKAS `source.tar.gz` from the same run. The compatibility run uses
Marlin experts, eager prefill, and CUDA graphs for decode.

For single-request benchmarking, use `geometries` of `[[1,1],[1,2048]]` and
`max_requests` of `1` in the compile configuration. This runs the prompt in one
pass with wider expert tiles. Decode shares each BF16 cache tile across its
query heads.

## Unsloth GGUF text benchmark

The loader also accepts the `Mainline_Support` Inkling 2 Mini GGUF layout.
The benchmark declaration pins Unsloth's UD-Q4_K_M file and its SHA-256.
Stage the file at `build/checkpoints/inkling-2-mini-gguf/q4_k_m.gguf`.
AKAS keeps the GGML projections packed and repacks the NVFP4 experts into
its native layout with their per-expert scales intact.

The optional `expanded_prefill_q8` model setting materializes the attention
query and output Q8_0 coefficients as FP16 for prefill chunks of 512 tokens or
more. Those GEMMs already stage coefficients as FP16, so expansion moves that
conversion to upload. Decode uses the packed projections. This setting adds
648 MiB of resident weights for the pinned UD-Q4_K_M checkpoint.

The optional `q8_weight_layout="planar"` model setting aligns the signed
coefficients of packed Q8_0 projections, including the vocabulary projection.
It preserves the original coefficients and scale bits at the same resident
size. Prefill and decode share the representation for projections that stay
packed.

Use a mainline llama.cpp CUDA build with the Inkling loop scale fix (b12611
or later). Place its checkout and server executable under
`build/baselines/llama.cpp` and `build/baselines/llama.cpp/build-cuda/bin`.
The L4 model declaration uses a 64-token llama.cpp microbatch to fit the
131,072-token context with full GPU offload.

```sh
uv run --no-sync python -m tools.baselines llama inkling-2-mini \
  --format q4_k_m --optimized --streaming --workload single-user-long-context-v1 \
  --seconds 3600 --history build/inkling-2-mini/evidence

uv run --no-sync akas optimize \
  --model build/checkpoints/inkling-2-mini-gguf/q4_k_m.gguf \
  --workload single-user-long-context-v1 --backend cuda --mode ar --budget 40m \
  --out build/inkling-2-mini/optimize --history build/inkling-2-mini/evidence
```

Use the selected program bundle with `tools.baselines akas inkling-2-mini`
and the same format, workload, and repetition count. For both runs,
client token-arrival timing includes submission through the first token
in prefill and uses the remaining 127 tokens for decode. llama.cpp
receives requests over localhost HTTP and AKAS runs its in-process scheduler.
The runner checks all streamed token IDs. A llama.cpp server that suppresses
token ID events while UTF-8 text is incomplete needs a server build that
exposes IDs independently of text. The run retains the server source and
executable checksum.
