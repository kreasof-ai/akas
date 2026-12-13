# Benchmarking

Use the same workload and measurement rules for AKAS and every baseline.
Keep results in [benchmark history](../benchmarks/README.md); use this guide to
run, compare and build on them.

## Choose a workload

[standard-v1](../src/akas/benchmarking/workloads/standard-v1.json) measures ten shapes:

| Active requests | Prompt tokens per request | Total output tokens per request |
| --- | --- | --- |
| 1, 4, 16, 64, 256 | 32 or 2048 | 128 |

For single-user inference, use
[single-user-long-context-v1](../src/akas/benchmarking/workloads/single-user-long-context-v1.json):
B1 with prompts of 32, 512, 2,048, 8,192, 16,384, 32,768, 65,536 and 130,944
tokens, each generating 128 tokens. The largest case fills a 131,072-token total
context window. The [matching campaign](../benchmarks/campaigns/single-user-long-context-v1.json)
selects the pinned LFM2.5-24B-A2B QAD Q4_0 GGUF on CUDA and WebGPU; its external
baseline is llama.cpp on CUDA and Vulkan using identical checkpoint bytes.
Workload IDs and JSON paths are accepted by the optimizer and baseline tools.

[concurrent-prefill-v1](../src/akas/benchmarking/workloads/concurrent-prefill-v1.json)
fixes C1/4/16/64/256, P2048 and 128 total outputs, with 16-bit KV and AR only.
It disables prefix reuse, early EOS, offload and speculative decoding.

[`speech-demo-v1`](../src/akas/benchmarking/workloads/speech-demo-v1.json)
uses two fixed text utterances with one warmup and three PCM16 requests each.
The [speech baseline launcher](../tools/baselines/README.md#speech-synthesis-demo)
records end-to-end latency, audio duration, and real-time factor against the
frozen llama.cpp Vulkan run.

[`asr-demo-v1`](../src/akas/benchmarking/workloads/asr-demo-v1.json) runs
greedy Qwen3 ASR transcription on three fixed WAV clips. The
[transcription baseline launcher](../tools/baselines/README.md#speech-transcription-demo)
retains complete transcripts, per-clip error rates and warm request latency
against the frozen llama.cpp Vulkan run.

A prompt starts with an empty cache. Disable prefix sharing, early EOS and CPU
offload. Use greedy sampling with repetition penalty 1 and presence/frequency
penalties 0; set these explicitly rather than inheriting server defaults.
Give each request a distinct prefix when a runtime
cannot disable reuse. Long-context and ragged-serving workloads should receive
their own versioned definitions rather than changing these shapes.

Synthetic inputs use uniform model-vocabulary IDs with seed
`17 + B × 4099 + prompt_tokens` across native execution, serving and external
baselines. Native rows record the effective seed and SHA-256 fingerprints of
the prompt and cached prefix. Regression comparisons reject different recorded
inputs. Pass an explicit native `seed` to replay a historical measurement.

Use real text when evaluating speculative acceptance. Random IDs can produce
repetitive continuations and misleading draft speedups. The
[text workload tool](../tools/text_workload.py) pins conversation, code, math and
long-document sources and creates separate calibration and held-out prompts:

```sh
python -m tools.text_workload --checkpoint /path/to/lfm2-moe.gguf \
  --cache build/datasets --output build/text-workload.json
```

Pass each manifest's token IDs to `benchmarking.run(..., prompts=[token_ids])`
with a matching `Case`. Use identical IDs and output limits for AR, speculation
and baselines. Retain the manifest as a run artifact, including its source
revisions, example IDs, tokenizer identity and document-cropping recipe. Select
runtime settings on the calibration split before measuring held-out examples.
Report acceptance, emitted tokens per round, complete decode time and output
agreement; acceptance alone does not measure a speedup. Cropped documents and a
fixed 128-token output budget are runtime probes rather than dataset accuracy
scores. Keep the original synthetic workload available for shape comparisons.

`B` means independent active requests. A runtime's token batch budget, prefill
chunk size and HTTP concurrency are different quantities; record them separately.
Provision cache space for prompt + output + speculative guard, rounded to the
backend's block size. Check actual allocations and device binding limits before
attempting a large batch.

For a hybrid model, logical KV bytes are
`2 × attention_layers × B × context × kv_heads × head_dimension × bytes_per_value`.
Count only attention layers; short-convolution layers retain fixed-size recurrent
state. Add that state, packed weights, cache metadata, scratch and backend
allocations separately. Use physical buffer storage width when planning VRAM.
Native FP16 caches occupy two bytes per value on CUDA and WebGPU; the latter
requires `shader-f16` support from the adapter.

## Replay SWE-bench cache traffic

See the [tiered cache showcase](showcase/cache-backend.md) for the 4-, 32- and
128-user results, including the B64 decode program, 16 GiB RAM tier, archived
compile settings and per-turn records.

[`cache-swebench-v1`](../src/akas/benchmarking/workloads/cache-swebench-v1.json)
uses the SWE-bench sessions from the [LMCache Agentic Dataset Collection](https://huggingface.co/buckets/ChavyvAkvar/lmcache-agentic-traces-bucket)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Each user runs
one trajectory, with one request outstanding at a time. Users start together
and advance independently. Concurrency falls as users finish. The scheduler
queues excess requests when the compiled program has fewer physical slots.

| Users | Turns | Prompt tokens | Output tokens |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 608,883 | 4,838 |
| 4 | 137 | 2,991,958 | 26,258 |
| 32 | 928 | 19,114,277 | 176,516 |
| 128 | 4,219 | 92,703,155 | 739,646 |

The manifest fixes the zero-based session indices across concatenated shards.
Each mode takes the first N in that order. The cohort was selected by peak
**prompt** length (15,000–40,000 tokens); allow at least 40,489 tokens including
generation for all modes. The trace provides message text and output lengths,
not original token IDs. Preparation uses the pinned LFM tokenizer and ChatML
role delimiters, appending canonical JSON for any tool fields. It verifies all
five shards, the tokenizer and the prepared JSONL against SHA-256 digests.

```sh
export CKPT=build/checkpoints/lfm2.5-24b-a2b-fp8
export TRACES=build/swebench-traces
curl -fLsS --retry 3 --create-dirs -o "$TRACES/train-0000#1-of-00005.parquet" \
  'https://huggingface.co/buckets/ChavyvAkvar/lmcache-agentic-traces-bucket/resolve/data/train-0000[0-4]-of-00005.parquet'
uv run --with pyarrow==21.0.0 --with tokenizers==0.22.2 akas cache-prepare \
  --directory "$TRACES" --tokenizer "$CKPT/tokenizer.json" \
  --output "$TRACES/swebench-v1.jsonl"

uv run --no-sync akas cache-bench --definition akas.models.lfm2.model:LFM2MoE \
  --checkpoint "$CKPT" --bundle build/lfm25-sealkv-staged \
  --config '{"checkpoint_options":{"tokenizer":false}}' \
  --trace "$TRACES/swebench-v1.jsonl" --users 4 --smoke \
  --ssd-path build/replay-cache --history build/replay-history --tensor-source ../tensor
```

Install the `serving` extra for replay. `--smoke` runs the first four turns
for 1 or 4 users; omit it for complete trajectories. `--trace-gaps` honors
recorded delays instead of immediately submitting the next request. No tools,
repositories or tests from a trace are executed. Each `/generate` call emits
exactly `output_length` tokens with EOS ignored. Prefill supplies the first;
the remaining tokens are real autoregressive decode steps. The next request
uses the next recorded input, including history rewrites. Generated state is
reusable only under its actual committed prefix.

The local server starts cold with a private SSD directory per run. Change
`--ram-bytes`, `--ssd-bytes` and `--cache-options '{"gpu_slots":0}'` to stress
specific tiers. `report.json` retains per-turn input/output hashes and timing,
plus `metadata.summary` for client wall time, queue and admission latency,
TTFT, cache hits, checkpoint bytes, recomputation and evictions. Restored bytes
count logical RAM/SSD checkpoints, not physical PCIe traffic. Model startup
and preparation are outside replay timing. Keep smoke, gaps, cache settings,
program and cohort fixed for repeat runs. These are cache diagnostics, separate
from the empty-cache burst performance tables.

For a shorter diagnostic, replace `--smoke` with `--midpoint-turns 3
--trace-gaps --profile-phases`. Each user starts with the reconstructed
prompt at zero-based turn `len(turns) // 2`, without a preceding gap or
checkpoint. The next two turns preserve the recorded delays and rewrites.
The `cache-swebench-midpoint-v1` protocol keeps the original turn numbers.

In `metadata.summary.phase_profile`, `exclusive_seconds` partitions scheduler
work; `inclusive_seconds` includes nested work such as eviction during capture.
Admission by tier includes lookup and eager restore. Deferred KV transfers
occur during prefill. `scheduler_batches` groups prefill by selected request
count and decode by scheduler capacity. Divide summed tokens by summed
`wall_seconds` for a phase rate including dispatch and readback. On CUDA with
graphs, `graph_seconds` measures only graph launch spans. `cuda_seconds`
also reports layer upload spans and their intersection with graph spans.
Events measure stream intervals, including submission gaps, not individual
kernel busy time or physical disk I/O. HTTP and replay CPU time runs on a
separate thread and can overlap scheduler work. Do not add it or CUDA time
to the scheduler totals.

For a fixed-batch control, use `python -m tools.baselines akas` with the
model ID, `--optimized --streaming --bundle <program> --prefill-chunk 2048
--workload concurrent-decode-length-v1`. This selects B16/B32 at 2,048 and
20,480 prompt tokens. The chunk must be compiled into the program; omitting
the flag selects its largest prefill chunk. This is a separate empty-cache
burst measurement, with 127 decode tokens after the first arrival per row.
`concurrent-decode-wide-v1` adds B64 and B128 with the same prompts and
output lengths. Use a program with 128 slots and at least 20,608 positions
for this workload; a smaller slot pool would measure queued waves.

## Run an AKAS measurement

Compile a model through [the shared compiler](../src/akas/compilation/README.md).
Then select a small shape before expanding to the full workload:

```sh
akas bench --definition akas.models.lfm2.model:LFM2 \
  --checkpoint /path/to/model.gguf --bundles build/bundles \
  --provider cuda --target sm_89 --kv-dtype float16 \
  --batches 1 --prompts 32 --generated 128 --prefill-chunk 32 \
  --graphs --warmup 2 --repeats 5 --out build/report.json \
  --change "Measure the packed projection schedule"
```

Omit `--batches` and `--prompts` to select all ten shapes. Match the compiled
program's request/context capacities, cache precision and geometries. CUDA and
WebGPU use separate target-qualified programs. Unsupported model/backend
combinations must remain visible as unsupported results.

Prefill includes the head and first predicted token. Decode measures the remaining
127 committed tokens. Reports separate input tok/s, decode tok/s, complete-output
tok/s, TTFT and time per subsequent token. Timings synchronize at both boundaries,
include required control uploads, and exclude compile, load, reset and warmup.
The protocol identifier prevents comparison with older reports that counted
additional decode steps after the first output.

For queueing and delivery latency, use
`benchmarking.streaming.engine_burst(engine, prompts, output_tokens)` with an
idle Engine. It runs the actual scheduler and shares the `client-stream-burst-v1`
token-arrival protocol with `tools.baselines --streaming`. TTFT starts at the
common burst arrival; prefill rate is total prompt tokens divided by maximum
TTFT. Decode uses the remaining 127 committed outputs and each request's
first-to-last arrival interval. Retained arrival arrays and chunk sizes expose
buffered deliveries. These rates include scheduling and delivery and have a
different protocol from isolated native phase timings.

`EngineConfig.prefill_token_budget` limits useful prefill tokens per scheduler
turn, in addition to the chunk and request limits. Decode runs before each
bounded prefill turn. `decode_prefill_token_budget` adds a smaller cap while
decodes remain active, allowing larger initial bursts and shorter prefill
interleaves during generation. Compile appropriate smaller prefill chunks:
the executor selects a qualified chunk that fits each submitted sequence.
Static phase geometry may still execute padding; a useful
token budget does not certify packed-token execution or a latency deadline.

`python -m tools.cuda_profile --checkpoint CHECKPOINT --program PROGRAM
--chunk 2048 --out profile.json` attributes a complete phase's dependency chain
with CUDA events. It restores recurrent state outside each sample. Intervals
include uncaptured host submission gaps and diagnose bottlenecks; they do not
replace captured or end-to-end measurements. The existing Vulkan profiler uses
isolated prepared kernels and reports that distinct scope explicitly.

Add `--captured` to attribute the actual CUDA graph using CUPTI kernel
activities. `--cases phases.json` profiles several batch/chunk/position cases
with one loaded model. `--observe operation:argument` retains selected buffer
values from a separate untimed replay, for example routed expert counts.
For Nsight Compute, `--counter-range` marks a warm graph launch for
`ncu --profile-from-start off --graph-profiling graph`; retain the raw profiler
report and verify counter access before making utilization claims.

Compare performance at the same KV-cache precision before attributing a gain to
the compiler. Keep F16 and FP8 results separately labeled. Changing the cache
can change logits, expert routing and greedy output tokens even when both paths
pass their implementation checks.

For a cache-precision comparison, retain identical prompts, checkpoint bytes,
tokenizer and sampling settings. Compare the generated text and token IDs, then
measure logits while supplying the same F16-generated continuation to both
paths. This separates numerical drift from differences that compound after the
first changed token. Record the prompt count, context lengths, generation limit,
EOS behavior and number of shared-history steps. A small numerical probe does
not establish corpus accuracy or task quality.

Paired diagnostic runs use the ordinary checksummed run archive. Campaigns can
attach their candidate run IDs through `precision_comparison_runs`; each candidate
links to its F16 reference through its parent run. The generated overview includes
one fixed comparison table, and portable report data includes both generated
outputs. Report export rejects failed probes, changed artifacts and mismatched
checkpoint or prompt identities.

Campaigns attach real-text runtime probes through `text_workload_runs`. Export
checks each sealed run against its checksummed `benchmark/text-workload.json`
artifact, including the tokenizer identity, assigned split, prompt IDs, complete
output counts and speculative accounting. The generated overview has a fixed
per-example table for each split and confidence threshold, covering AR and draft
prefill/decode, acceptance, tokens per round and output agreement. The portable
report retains both outputs and dataset provenance. These diagnostic rows remain
separate from the synthetic shape matrix.

For a context sweep, pin the dataset revision and concatenation recipe, tokenize
once, and retain the exact prefix token IDs for every runtime. Nested prefixes
from one text stream are one diagnostic example, not independent corpus samples.
Record initialization requests separately from per-shape warmups and measured
repetitions. Single-sample sweeps show coverage and large performance differences;
repeat close comparisons before treating them as a stable ranking.

The campaign specification can select baseline profiles through `baselines`,
listing each runtime, provider, weight format and mode. This supports matched AR
and speculative baselines without implying coverage of unrequested backends.
Omitting the list retains the standard baseline matrix.

Attach upstream speculative runtime checks through `speculative_baseline_runs`.
The generated overview shows accepted/proposed counts and their ratio for every
prompt, alongside the draft precision, confidence threshold, KV precision and
upstream revision. Export checks prompt coverage, checkpoint and workload hashes,
complete outputs, and agreement between per-response and cumulative server
counters. Commands, raw samples and generated text remain in the run archive.
Acceptance percentages exclude the target bonus token; tokens per verification
step may include it. Confidence filtering changes the proposed-token denominator,
so compare percentages only with the filtering settings shown. Keep runtime timing
boundaries explicit and do not infer task accuracy from acceptance or text agreement.

Native reports also retain process peak host RSS, including loading and any
in-process compilation. Packed expert validation decodes small coefficient tiles;
it does not expand the entire model on the CPU. GGUF uploads release mapped
pages after transfer, and WebGPU submits writes in bounded staging batches.

For WebGPU performance, build Tensor with `TENSOR_BUILD_WEBGPU_NATIVE=1`
and enable `--graphs`. CUDA uses captured replay; WebGPU uses prepared command
encoding and submission. The record identifies Python versus native prepared
paths. Keep this execution choice fixed when comparing kernel candidates.

The pinned Tensor dependency supports the optional encoder build below. A C
compiler is required. Force a fresh build so an existing Python-only wheel is
not reused; keep the revision aligned with `uv.lock` when upgrading Tensor.

```sh
TENSOR_BUILD_WEBGPU_NATIVE=1 uv pip install --python .venv/bin/python \
  --reinstall --no-deps --no-cache \
  'tensor-workspace @ git+https://github.com/kreasof-ai/tensor@541d11ac9d93de92915082d09b68d7503f1c9741'
```

Use `--check module:callable` to attach independent model correctness evidence.
Kernel search qualification is recorded separately; a timed model is not
necessarily accuracy-qualified. Run one GPU measurement process at a time.

### A local Vulkan context sweep

`tools.context_sweep` measures the dense LFM2.5-2.6B Q4_0 checkpoint on a hardware
Vulkan adapter, including Windows AMD hosts. AKAS executes WebGPU over Vulkan;
llama.cpp executes its direct Vulkan backend. Install the locked compiler,
WebGPU and serving dependencies and Tensor's native prepared-submission helper.
Keep the checkpoint and the pinned llama.cpp Vulkan executable under `build/`.
The pinned model declaration is `benchmarks/models/lfm2.5-2.6b.json`.

Use one shared `akas.text-workload.v1` manifest containing the exact token IDs
for all eight prefixes. The C4 manifest retained in the reference report can
also be supplied directly; its original tokenizer/checkpoint provenance remains
in the archived input artifact. This reuses a text token stream, not a corpus
accuracy evaluation. Compile and run GPU commands serially:

```sh
python -m tools.context_sweep compile --checkpoint build/checkpoints/lfm2.5-2.6b/q4_0.gguf \
  --program build/vulkan-context/program --chunk 128 --trials 2 --out build/vulkan-context/compile.json
python -m tools.context_sweep akas --checkpoint build/checkpoints/lfm2.5-2.6b/q4_0.gguf \
  --program build/vulkan-context/program --chunk 128 --prompts build/text-workload.json \
  --out build/vulkan-context/akas.json
python -m tools.context_sweep llama --checkpoint build/checkpoints/lfm2.5-2.6b/q4_0.gguf \
  --binary build/baselines/llama-b11856-vulkan/llama-server.exe \
  --prompts build/text-workload.json --out build/vulkan-context/llama.json
python -m tools.context_sweep report --runs AKAS_RUN_ID LLAMA_RUN_ID --out build/vulkan-context/report
```

Defaults are B1, prefixes 32 through 130944, 128 outputs, FP16 KV, one warmup and
three retained repetitions. Use `--prefixes 32 512 2048` for an initial pilot.
Compare prefill chunks through the same qualified program before selecting a
full sweep. The tool requests sufficient buffer space for the packed vocabulary
matrix and bounds an AMD driver limit that otherwise becomes WebGPU's undefined
limit sentinel. It rejects software adapters and changed prompt fingerprints.
Run records retain checkpoint and runtime hashes, operation qualification,
native helper identity, every response and generated IDs. Report generation
checks matched checkpoints, prompts, shapes and cache precision and uses the
standard campaign renderer. Phase rates retain their distinct protocol labels;
they do not establish an end-to-end cross-runtime speedup.

For a focused Vulkan search, `python -m tools.vulkan_profile` attributes a
compiled phase using isolated repeated call groups. Supply `--program`,
`--checkpoint`, `--chunk`, `--position` and `--out`. Those hot-buffer timings
are diagnostics and must not be summed into an inference speedup.

`python -m tools.vulkan_tune --program PROGRAM --chunk 1 --kinds linear ffn
linear_add --trials 32 --out DIRECTORY` independently qualifies candidate
schedules from that program's operation geometry and writes `profile.json` and
the full qualification trace. Attention searches can also select `--splits`
and a representative `--capacity`; shorter-capacity results need qualification
again at the deployed capacity. Pass a selected profile to `context_sweep
compile --schedule-profile PROFILE`, and a JSON operation policy through
`--policy POLICY`. Recompile into a new directory to preserve the incumbent.
The complete program compiler requalifies the selected operations before model
benchmarks. Measure the combined program on the original text manifest before
claiming gains; individually faster kernels can lose when composed.

`context_sweep compile --activation-quantization mixed` explicitly selects
short even/odd F16 FMA chains with F32 totals for paired FFNs and triple-width
input projections, and two signed-Q8 activation components for other Q4_0
prefill projections. Decode remains floating point. This is a different
prefill arithmetic contract. The short-half operation gate includes an
analytic chain-rounding bound and a 0.5% RMS limit; ordinary F32 gates are
unchanged. The Q8 encoder corrects approximate division and explicitly fuses
its residual update to match its independent reference.

`--activation-quantization half` applies the same short-half contract to every
Q4_0 prefill projection. It is an experimental alternative, subject to the
same model regression check. `half_k=16/32/64` changes shared staging depth
while retaining eight-FMA partials; `integer_k=32/64/128` changes two-component
staging depth. Legal tiles must fit the device's shared memory.

`{"linear":{"stage_inputs":true}}` rounds each short-half projection's input
once into temporary F16 storage. Its separate operation checks exact FP16 bits,
including ties and subnormals, and the projection's ABI declares the new input
dtype. Conversion work remains inside prefill timing; decode is unchanged.

`attention.webgpu.packed_decode` packs pairs of native F16 cache values into
shared words, then uses F32 dot products and softmax. The tiled prefill family
exposes the same storage change through `packed_shared=true`. These options
preserve the external F16 KV format. Larger tiles and more physical splits
must be measured on the composed model; an isolated attention win can regress
full decoding. The 64/128-token decoder tiles keep score storage separate from
probability storage so their cross-subgroup reads finish before overwrite.

Before accepting changed arithmetic, `python -m tools.vulkan_quality` can
capture frozen-program logits with retained C4 inputs and replay all reference
tokens through the candidate. It requires identical predicted token IDs,
less than 1% relative logit RMS error and cosine above 0.9999 at sampled steps.
Use `--reference` to supply a previous `.npz` capture. This checks regression
against a qualified program, not corpus accuracy or an independent model oracle.

`context_sweep akas --reuse-prefill-check` captures the small recurrent state
outside both phase timers, then rewinds it for an untimed greedy replay.
Decode only appends KV after the completed prefix, so that prefix can be
retained instead of computing it a second time. The first predicted token is
retained from the timed prefill. Snapshot bytes and verification mode are
recorded; the native phase work and token accounting do not change.

The optional `linear.webgpu.packed:archived-decode` candidate replays the
RX 6700 XT packed F32 schedules retained in Tensor commit `d5ee508`.
`normalization.webgpu.parallel-subgroup` exposes the accompanying parallel RMS
reduction for widths divisible by 256. `linear.webgpu.packed:padded-prefill`
searches an unpadded control, one-word shared padding, and workgroup grid order
while retaining F32 totals. Select these through schedule profiles or targeted
`vulkan_tune --implementation` searches. Historical QAD weights and short-context
host-logit timings do not establish performance on the current standard Q4_0
checkpoint or long-context greedy workload. Requalify and measure the transfer.

`context_sweep compile --dense-weight-layout planar` enables the reversible
Q4 payload/scale permutation for encoded dense WebGPU projections. It uses the
same bytes and FP16 scales, and leaves embedding gathers in their original
layout. Upload and kernel declarations must agree; this option belongs to the
compiled program. It does not quantize activations. FP16 staging retains the
explicit rounding step because Vulkan packed conversions can truncate.
For a matched follow-up report, supply `context_sweep report --reference-run
PREVIOUS_AKAS_RUN` to include the prior native sweep alongside llama.cpp.

The floating attention policy `{"splits":64,"adaptive_splits":true}` assigns
512-token cache blocks across the available parts. Unused parts contribute
zero to the merge, so short contexts avoid loading queries and KV in most
workgroups. The independently checked partial-buffer reference follows that
partitioning. `{"linear":{"split_ffn":true}}` is a separate prefill policy
for comparing two projection calls plus SwiGLU with the fused projection.
Add `"split_ffn_min_rows":128` inside the linear policy to keep small FFNs fused.
Choose both policies through measurements of the composed program.

`{"linear":{"stage_weights":true}}` tests transient F16 weight staging for
packed projections with at least 128 input rows. It decodes original GGML
weights with explicit ties-to-even half rounding, then reuses that scratch
across matrix row tiles. Decode and small prefill chunks retain packed weights.
The temporary buffers participate in the normal workspace lifetime allocator;
model weights and cache precision remain unchanged. Include conversion calls
in all reported prefill timing.

`python -m tools.vulkan_link --prefill PREFILL_PROGRAM --decode DECODE_PROGRAM
--out NEW_PROGRAM` combines independently qualified autoregressive phases. It
requires matching configuration, capacities, upload options and shared
weight/state buffer declarations, preserves immutable generation directories,
and records both producer hashes. It does not retime kernels. Validate the
combined real-text pilot before selecting it for a sweep.

`context_sweep compile --decode-only` produces a smaller screening program for
`python -m tools.vulkan_decode_probe`. That probe assigns logical prefix
positions to synthetic Gaussian KV values and measures decode only. It is not
a text benchmark or a quality evaluation. Confirm its selected schedules with
the full real-text sweep before publishing a performance result.

## Find a previous result

All published performance results use the generated archive described below.
Individual measurements use `akas.benchmark-run.v1` records; campaign reports use
`akas.campaign-report.v1`. Record a focused kernel experiment as an individual run
with its change description and parent run. Use a campaign for workload-wide
tables and baseline comparisons. Do not add dated result pages, handwritten
performance tables or research logs to the authoring guides.

The [campaign report index](../benchmarks/reports/README.md) provides complete
tables for a matrix: all requested configurations and shapes, available baseline
prefill/decode and burst rates, qualification failures, latency, settings and
selected kernel schedules. New local reports live in `benchmarks/reports/`;
published reports are linked by their archive commits. Compiled
programs and temporary build logs remain in `build/`.

The matrix runner generates these reports when an invocation finishes or is
interrupted gracefully. Export an existing campaign with:

```sh
python -m tools.campaign_report --campaign build/standard-campaign/campaign.json
```

Each report keeps its campaign snapshot and portable `report.json`. Its Markdown,
CSV tables and selected schedules can be regenerated after cleaning build files:

```sh
python -m tools.benchmark_archive fetch reports REPORT_ID
python -m tools.campaign_report --render REPORT_DIRECTORY/report.json --out build/report-preview
```

Use the verified `REPORT_DIRECTORY` printed by the fetch command. Preview output
stays separate from the sealed historical bundle.

Baseline selection uses matching full-workload records completed before the
campaign began. Failed profiles retain their measured values and qualification
status. Missing measurements remain empty. Timing protocol labels distinguish
native engine invocations, HTTP bursts and native kernel phases; the tables do
not manufacture speedups across these boundaries.

Every campaign uses `reports/<start-UTC>-<campaign-identity>/` with this same bundle:

| File | Contents |
| --- | --- |
| `README.md` | Date, measured commit/source tree, hardware/software, settings, coverage and outcomes |
| `COMPARISON.md` | Prefill, decode and complete-output tables for every requested shape |
| `AKAS.md`, `BASELINES.md` | Every configuration, phase protocol, latency, qualification and evidence link |
| `CANDIDATES.md` | Every search attempt, its budget, outcome and failure reason |
| `measurements.csv` | All requested AKAS and baseline configuration/shape rows |
| `candidate-measurements.csv`, `candidates.csv` | Measured search candidates and every attempt, including failures |
| `SCHEDULES.json` | Selected implementations, parameters, geometries and qualification evidence |
| `report.json`, `campaign.json` | Portable versioned report data and exact campaign snapshot |

Generate these files with `tools.campaign_report`; edit the underlying records
only through the measurement tools. Keep sealed historical evidence unchanged.
Use the shared renderer for presentation changes and regenerate existing tables.
An incompatible data change requires a new schema version and explicit support
for older reports. New shapes belong in a versioned workload definition, which
the report expands without removing missing or unsupported configurations.

Before publishing, run the same read-only check used by CI:

```sh
python -m tools.campaign_report --check
```

For new local reports, the check rejects unknown schemas, missing configurations or shapes, missing
metrics, added report files, handwritten changes to generated tables and a stale
report index. It regenerates local reports in temporary storage and compares every
file; it does not compile models or run benchmarks. Keep benchmark documentation
under `benchmarks/` limited to its guide entry point, generated indexes and these
report bundles. Sealed files under `runs/` remain measurement evidence.

Published payloads live on separate `codex/artifacts/<YYYY-MM>-<shard>` branches.
The [archive catalog](../benchmarks/archive.json) maps each run/report ID to its
branch, full commit hash, directory and file checksums. Generated indexes link to
those immutable commits. Original historical report pages are retained under each
archived report's `originals/` when links were updated for archive navigation.
Historical snapshots are verified by their checksums; they are not regenerated by
the current renderer. Source snapshots and checksummed run evidence stay unchanged.

```sh
python -m tools.benchmark_archive publish
python -m tools.benchmark_archive check --objects
# Push the archive branches listed in benchmarks/archive.json before publishing the catalog.
python -m tools.benchmark_archive prune
```

Each commit replaces the previous batch; commits hold at most 192 MiB and a branch
holds at most 512 MiB across its history. A new shard has no parent. Payloads are
ignored on main, while definitions, schemas, summaries and the catalog stay tracked.
Do not merge archive branches into main or delete/rewrite referenced archive refs.
See [the archive workflow](../benchmarks/README.md) for clone and retention details.

Fetch one bundle explicitly when its commit is unavailable locally:

```sh
python -m tools.benchmark_archive fetch runs RUN_ID
python -m tools.benchmark_archive fetch reports REPORT_ID
```

The command prints a verified directory under `build/benchmark-archive/`. Supply
that directory when a tool needs an archived file path. `akas history show` and
`seed` resolve locally available commits; `akas history list` uses summaries and
works without downloading archive objects. `python -m tools.benchmark_archive
check` checks catalog structure offline; add `--objects --fetch` to download needed
branches and verify every archived file's bytes.
Automatic incumbent search uses locally available evidence and does not require
archive downloads for a new compilation.

`akas bench` automatically writes a durable run under `benchmarks/runs/` as well as
`--out`. Use `--history /path/to/history` to select another archive or
`--no-history` for disposable local checks. Browse [the generated results
index](../benchmarks/RESULTS.md), or query:

```sh
akas history list --hardware L40S
akas history list --model qwen --runtime akas --status passed --purpose benchmark
akas history index
```

A record contains:

| Field | What it establishes |
| --- | --- |
| UTC start/end, run ID, status | When the measurement ran and whether it completed |
| Git commit, source hashes, source snapshot | The actual measured code, including uncommitted files |
| Runtime/dependency versions and compiler evidence | The installed software and compilation identity |
| Hardware, provider and target | Which device/backend the result applies to |
| Workload definition/hash and exact shapes | Prompt, output, batch, cache depth and raggedness |
| Metadata and program configuration | Checkpoint digest, precision, capacity, chunk size, graphs, policy, seed and timing repetitions |
| Results and correctness evidence | Raw samples, summaries, failures and independent checks |
| Search phase, parameters, selected implementation and schedule | The qualified winning geometry for each operation |
| Change description and parent run | Which kernel, algorithm, schedule or configuration was measured |
| Artifact paths and SHA256 digests | Where retained evidence lives and whether it changed |

The commit alone is insufficient for a dirty checkout. Every run retains a
compressed snapshot and per-file hashes of measurement-relevant source. Source
changes during measurement invalidate the run. A wheel without Git metadata is
identified by its captured package source and dependencies; its commit remains
unknown. Do not invent a revision.

Program evidence includes qualified phase schedules and compressed generated
kernel IR/shader metadata, identifying the compiled kernels that actually ran.
`run.json` is the authoritative record. `index.json` and `RESULTS.md` can be
rebuilt. Large compiler traces, binaries and model files belong in `build/` or
content-addressed external storage. A useful small log or benchmark harness can
be retained beside its run with a checksum. Keep dates and results out of the
authoring guides.

## Improve a previous schedule

Export a qualified phase from a passed run:

```sh
akas history seed RUN_ID --phase decode --batch 64 --chunk 1 \
  --provider cuda --target sm_89 --out build/incumbent.json
```

Pass that profile to `akas bench --compile --schedule-profile build/incumbent.json`
and name the previous record with `--parent-run RUN_ID`. The compiler requalifies
and retimes the incumbent before comparing new candidates. Previous timings are
never evidence that a changed kernel remains correct or fast. Provider, target,
phase and geometry must match; modified evidence or incomplete runs cannot
supply an incumbent.

An exported profile supplies an incumbent. The compiler separately saves partial
beam progress and compiled artifacts under the program directory. Keep that
directory to resume exploration; selected resumed schedules qualify and time
again. Use [the optimization workflow](optimization.md) for isolated workers,
wall-clock deadlines, complete-workload selection and a serving deployment.
A time budget cannot guarantee that a search will beat every alternative.

## Compare runtimes fairly

Pin every runtime and checkpoint revision. Share identical GGUF bytes with
llama.cpp. Record weight, activation, accumulation, KV and recurrent precision
separately: BF16 input files can still execute FP16 arithmetic. Quantized FP8 KV
and integer Q8_0 KV are different experiments.

First run [short baseline probes](../tools/baselines/README.md) for the selected models and generation modes. Verify exact output
counts, finite results, cache behavior and greedy AR/MTP equivalence. Eager-mode
preflight establishes execution, not competitive throughput. Final baselines
need their optimized graph/attention settings, stable warmups and repeated
measurements. Record their tuning effort too.

Use fixed native batches for model/kernel throughput. Use a separate serving
workload for TTFT/TPOT, queueing, latency percentiles and goodput under an arrival
rate or concurrency limit. Count committed speculative tokens, including draft,
verification and repair costs. Never compare proposed-token rates with AR
output-token rates. Record observed acceptance rates and effective GPU batches.

`SpeculativeSession` measures the whole block round through the same coordinator
used by serving, including draft execution, readbacks and cache repair. It clips
the final round to the requested output count. `native_phase_mode` identifies the
measured mode; older records marked `ar-target` retain AR target phase timings
even when their separate serving samples enable speculation. Native speculation
counters belong to native samples and are excluded from serving counters.

Keep comparisons within matching model, shape, precision and protocol. Report
AR-to-AR and MTP-to-MTP, then the best mode each runtime offers. Preserve losing,
OOM, unsupported and interrupted rows alongside wins. Hardware changes require
new measurements; L40S results are not L4 measurements. MFU and roofline analysis
explain bottlenecks; throughput and latency under equal quality constraints are
the performance results.

## Prepare an unattended campaign

Check model-level support before expanding a matrix. An individual codec or
kernel can support a backend while the complete model graph does not.

| Requested AKAS path | Model-level constraint |
| --- | --- |
| LFM2.5 dense text, safetensors or GGUF | CUDA and WebGPU composition; validate each format/cache/shape combination |
| LFM2 MoE text, GGUF | Packed expert execution on CUDA and WebGPU |
| LFM2 MoE text, native block-FP8 safetensors | CUDA import and common execution are implemented; full-checkpoint numerical and serving-performance qualification remain open |
| LFM2.5 with BF16 source weights | Floating matrix execution uses FP16 with FP32 intermediates; this is not a strict BF16 execution baseline |
| Qwen3.5 dense text, safetensors or GGUF | CUDA composition with BF16 KV; WebGPU and FP8 KV require implementation |
| Qwen3.5 dense MTP | Native checkpoint branch exists on CUDA; GGUF MTP is unavailable |

Before a long command, establish usable devices, qualify each requested path,
verify peak VRAM/RSS at the largest requested shape, run all baseline probes, and estimate runtime from a
small representative pilot. Freeze code and workload inputs. Apply explicit
candidate, family and campaign deadlines, preserve qualified incumbents, and
record unfinished work as budget exhaustion. Spend additional tuning time on
measured whole-model bottlenecks rather than allocating an hour to every matrix
cell. Keep the campaign's limits in its configuration and results, not in
another dated planning document.

### Spark X2.6 Q4_K_M context comparison

`python -m tools.spark_benchmark` compiles and measures Spark X2.6 on CUDA against
llama.cpp using only Q4_K_M, FP16 KV, one active request, eight prefixes from 32
through 130944, and 128 total output tokens. Its default protocol uses one warmup
and three retained samples. See the [Spark guide](../src/akas/models/spark/README.md)
for commands and precision limits. BF16 and FP8 safetensors support is checked
separately; those formats are excluded from this full performance matrix.
Generated run and report bundles use the same artifact-branch archival workflow
as other campaigns. Keep their payloads and compiled programs off the source
branch.
