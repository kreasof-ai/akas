# Compilation

`compile.py` turns model graphs into a compiled program. `compile_program()` accepts
phase geometries, request/context bounds and model options. `compile_checkpoint()`
loads weights through the supplied definition; the CLI defaults to this program path.

Graphs are declared with `akas.graph.Graph`: named buffers describe shapes, dtypes
and ownership, and ordered operation calls describe computation. Composition needs
no device or compiler. See the [model guide](../models/README.md) for token models
and the [residual example](../../../examples/graphs/residual/) for a standalone graph:

```python
from akas.compilation.compile import produce
from examples.graphs.residual.config import Config
from examples.graphs.residual.graph import compose

graph = compose(Config(width=256), rows=4)
produce(graph, "build/residual", provider="cuda", target="sm_89")
```

For a model that runs several forwards directly, the declaration supplies
`forward_phases()` with program metadata and `(name, rows, graph)` entries, and
`forward_index` with the index filename and schema. `compile_forwards()` uses the
same `plan()` and `build()` path for each entry and publishes the validated index
last. The `speech` profile is the CLI entry for the
[ZONOS3-Mini forward set](../models/zonos3/README.md).

The compiler selects compatible operation implementations and applies graph
optimizations. Operation registrations and rewrite rules live in each operation's
`definition.py`; discovery lives in `akas.kernels.registry`. See the
[operation guide](../ops/README.md) for authoring and the
[execution guide](../execution/README.md) for running a compiled graph with `Forward`.

Schedule profiles can also select operation policies before lowering. Entries
named `policy.<family>` match `phase`, `rows` and `chunk` through Tensor's existing
parameter selector. Their settings override that family's supplied defaults;
ordinary entries continue to select kernels. Effective overrides are recorded
with each compiled phase, including its derived state-only prefill phase.

For single-device HIP programs, `policy={"dispatch": {"queues": 2}}` enables
dependency scheduling during graph capture. The queue limit is 1–8; 1 keeps
ordered submission. Declared outputs identify writes. Unknown effects and
state or journal arguments fence the schedule. Tensor checks the bound byte
ranges so overlapping views and reused scratch slots stay ordered. Without
graph capture, the original operation order is preserved. Concurrent execution
depends on available hardware resources.

On HIP, `policy={"linear": {"parallel_projections": True}}` enables local
fusion of compatible raw Q4_0 decode projections. Set `projection_prefix_words`
in the same mapping to stage a prefix of each weight during an immediately
preceding RMSNorm. Zero keeps ordinary input loads. These settings can be
combined with `dispatch.queues`. See the [linear contract](../ops/linear/README.md).
HIP tuning records launch dimensions, compiled HSACO resources and the
device occupancy bound when the toolchain and runtime expose them.

| File | Responsibility |
| --- | --- |
| `compile.py` | Coordinate phases, state reset, verification commits and publication |
| `selection.py` | Resolve operation implementations and protected schedule parameters |
| `tuning.py` | Numerically qualify candidates, measure workloads and call Tensor beam search |
| `efficiency.py` | Combine exact compute, logical bandwidth and upstream latency goals |
| `upstream.py` | Calibrate equivalent CUDA operations on the qualified baseline inputs |
| `validate.py` | Check each candidate against every call's storage ABI |
| `liveness.py` | Remove output-only work from intermediate prefill chunks |
| `buffers.py` | Plan scratch reuse from graph lifetimes |
| `state.py` | Lift row-local state addressing into request-slot pools |
| `rewrites.py` | Operation fusion, terminal row pruning, token feedback and deferred state |
| `policy.py` | Apply explicit operation-owned physical pipeline choices before search |
| `quantization.py` | Reuse activation quantization across projections |
| `storage.py` | Fold private output casts into producers with typed output contracts |
| `phases.py` | Describe token phases and proposal-independent speculative controls |
| `emit.py` | Export dependency-tracked sources and invoke Tensor compilation |

### External DP/TP/EP/PP

Parallelism is a compile-time option, not a model-definition responsibility.
Pass a `ParallelSpec` (or a graph callable) to `compile_checkpoint`,
`compile_program`, or `compile_forwards`:

```python
from akas.parallel import Parallelism, ParallelPlan, ParallelSpec

rank = Parallelism(0, 2)
compile_checkpoint(
    Model,
    "/path/to/checkpoint",
    "build/model",
    parallel=ParallelSpec.tp("partial", parallelism=rank, mode="row"),
)
```

`ParallelSpec.dp`, `.tp`, `.ep`, and `.pp` name existing graph buffers and insert
the corresponding `comm.*` calls after the model has composed its ordinary graph.
The model's `compose` function is unchanged. Runtime construction remains
`Model(checkpoint, bundle, device, communicator=comm, parallelism=rank)`.

This is communication composition, not automatic model sharding: TP/EP/PP require
the model graph to expose parallel-ready buffers and shapes. PP's paired movement
is rank-directional, so each rank must compile/load its matching program. DP only
needs the gradient buffer name. A callable can implement a model-specific recipe
when a fixed `ParallelSpec` is not enough:

```python
compile_checkpoint(
    Model,
    "/path/to/checkpoint",
    "build/model",
    parallel=lambda graph: ParallelPlan.tp(
        graph, "partial", parallelism=rank, mode="row"
    ),
)
```

### Automatic TP sharding for short convolution

For canonical channel-parallel short-convolution blocks, the compiler can shard
the graph and weights together:

```python
from akas.compilation.sharding import ShardSpec

compile_checkpoint(
    Model,
    "/path/to/checkpoint",
    "build/model",
    shard=ShardSpec(Parallelism(rank, world_size)),
)
```

The sharding pass splits the input projection's three channel gates, the
depthwise convolution and its state, and the output projection's input columns.
It inserts the all-reduce after the output projection. The manifest records the
resulting per-rank weight slices under `upload_options.weight_shards`; checkpoint
loaders must accept that map (LFM2's floating `ReferenceCheckpoint` does). Packed
GGUF and other unsupported layouts fail explicitly.

This is currently a short-convolution-only slice, not general TP. It requires
unpartitioned floating weights and rejects quantized or split projections rather
than silently producing an incorrect program. Other canonical blocks, including
attention heads and GDN, remain future sharding rules.

Request mapping lifts each declared state allocation into the request-slot pool.
Typed views retain their element type: reading byte-backed FP8 storage through an
FP8 view must decode FP8 values after remapping. Views currently cover the whole
allocation and preserve element width; copy regions must stay within one request.

Beam search is enabled by default. Candidate axes belong to operations; Tensor owns
the search algorithm and backend compilation. A candidate must preserve numerical
results, immutable inputs, state and buffer layouts before its timing can count.
Source import scans reuse unchanged content; edits and newly discovered codec
files still update the dependency closure and generated source identity.
For incremental builds, pass `reuse_from` with earlier program directories.
Tensor can reuse the CUDA lowering and image when different source fingerprints
produce identical frontend and prepared IR under the same compiler, target,
headers, ABI and domain. The new artifact still records its own source hash.
Operation qualification is cached separately, so a binary hit alone never
qualifies a schedule. Keep the compiler cache alongside the search artifacts.
Qualification is scoped to the compiled workload; it does not imply peak performance
at every other shape.
Candidate timing binds arguments once and replays a prepared execution plan,
matching the provider path used by serving. Repeated Python argument binding is
excluded. Mutable inputs and outputs are restored outside each timed invocation;
qualification still checks results and state after repeated replays. Traces label
the execution mode so kernel timings can be interpreted with their protocol.

Search keeps one numerical fixture per operation at a time. Candidates sharing
its storage ABI and declared precision reuse it; switching layouts or precision
defaults releases the preceding fixture and device buffers before constructing
another. Matrix tile changes reuse the same fixture. Longer searches therefore
do not accumulate reference weights or KV buffers for each layout. A supplied
schedule starts exploration from its saved geometry and is qualified again.

Each program build writes separate immutable phase/kernel paths. `program.json` is
validated against the loader contract and published last. A failed rebuild leaves the previously published program usable.
Runtime imports do not require the compiler extra or reference frameworks.

```sh
akas compile --definition akas.models.qwen35.model:Qwen35Dense \
  --checkpoint /path/to/weights --out build/model \
  --config '{"geometries":[[1,1],[1,32]],"max_requests":256,"max_context":4096}'
```

To compile MTP, include `proposal` and `verify` geometries, `round_windows`, and
optionally `deferred`. The checkpoint reader derives its upload branch from declared
weight buffers. Numerical kernels still determine which targets/layouts are supported.

Physical pipeline options belong to operation policies, including split projections,
attention partitions, expert layouts, resident operands and recurrent recomputation.
Kernel beam search qualifies schedules inside the selected pipeline. Requested
geometries can be explicit or generated from a bounded portfolio.

### Dynamic prompt lengths

For the `program` profile, replace `geometries` in `--config` with:

```json
{
  "max_context": 131072,
  "max_requests": 4,
  "dynamic_prefill": {"batches": [1, 4], "max_chunk": 8192},
  "search_settings": {"cover_implementations": true}
}
```

`dynamic_prefill: true` uses one request per launch. It emits decode and
16, 32, 64, 128, 256, 512, 1024, 2048, 4096 and 8192 **query tokens per
request**, stopping at the context or chunk cap. Choose a smaller ladder
cap to bound scratch. Optional `prefill_start: true` adds dense first
chunks for definitions that support this specialization. Every bucket goes
through the same operation-owned fusion policies before schedule selection.
The executor uses the largest bucket by default, with the smallest fitting
tail. Explicit serving budgets still control chunking. Only live rows advance
state. For example, 8,209 tokens use 8,192 and 17 live rows in a 32-row
tail. Attention schedules are qualified per chunk and layout, with live KV
positions controlling causal work. A new prefix length does not invoke a
compiler. Changing the physical KV capacity can require a new program.

Extend `max_chunk` in the same output directory to reuse existing caches.
`reuse_from: ["build/previous"]` also seeds content-addressed kernel and
qualified operation caches in a different output directory. Reuse requires
matching source, ABI and compiler identity; operation timings additionally
require matching qualification context. A distinct model can reuse identical
operations, but changed shapes still need their own specializations.
The `cache_hit` field on the tuning report indicates whole-graph reuse.
On a graph miss, each operation's `cache_hit` distinguishes exact timing
reuse from a freshly qualified schedule hint. With CUDA cache conditioning,
`reuse_from` also seeds the identity-keyed working-set binary, whose
checksum participates in matching timing records.

### Efficiency goals

`search_settings.efficiency` is a list of exact operation targets. Use
`operation`, `parameters` (the full semantic dictionary), `phase`, `contract`,
`provider`, `target` and `device` from the matching qualification. Include
one or more of these groups, in decimal units:

| Inputs | Reported fraction for median time `t` in seconds |
| --- | --- |
| `flops`, `peak_flops`, `min_mfu` | useful FLOP / (dense dtype FLOP/s × t) |
| `logical_bytes`, `peak_bytes`, `min_mbu` | useful bytes / (device bytes/s × t) |
| `reference`, `reference_seconds`, `min_relative` | upstream time / t |

`search_settings.upstream_relative` enables automatic CUDA calibration by
operation. For example, to search only attention and staging while targeting
90% of FlashAttention throughput on the attention part:

```json
{
  "search_settings": {
    "only": ["attention", "sealkv_stage"],
    "cover_implementations": true,
    "cache_working_set_bytes": 134217728,
    "upstream_relative": {"attention": 0.9}
  }
}
```

| Operation | Timed reference and supported contract |
| --- | --- |
| `attention` | PyTorch ATen FlashAttention for dense and staged SealKV prefill, including FP16 operand casts, lower-right causal GQA, layout conversion, FP16 result widened to FP32 and inactive-row masking. Variable KV extents are sliced by slot. Staging is a separate operation. |
| `matmul`, `linear`, `bf16_linear` | `torch.mm(x, w.T)` with matching FP16, BF16 or IEEE FP32 operands and FP32 output. FP32 requires TF32 disabled. Reduced-precision reductions are disabled during half-precision calibration. |
| `projection_partial`, `fp8_linear` | DeepSeek-V3 Triton `fp8_gemm` for unsplit, prequantized E4M3 activations and weights, 128-wide activation groups, 128×128 weight blocks, FP32 activation scales, BF16 weight scales and FP32 output. |
| `rms`, `add_rms` | `torch.rms_norm`, including weight centering, residual addition and both declared output rounding boundaries when applicable. |
| `swiglu` | PyTorch SiLU and multiply on packed or separate operands, with declared rounding. |

Calibration is optional and requires PyTorch (tested with 2.14). For block
FP8, install Triton and supply the [pinned DeepSeek-V3 source](https://github.com/deepseek-ai/DeepSeek-V3/blob/adecc0efbe2fda18945734168fce6e0df0d804c3/inference/kernel.py)
([MIT license](https://github.com/deepseek-ai/DeepSeek-V3/blob/adecc0efbe2fda18945734168fce6e0df0d804c3/LICENSE-CODE)):

```sh
export AKAS_DEEPSEEK_KERNEL="$PWD/build/deepseek_v3_kernel.py"
curl -fsSL --create-dirs -o "$AKAS_DEEPSEEK_KERNEL" \
  https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3/adecc0efbe2fda18945734168fce6e0df0d804c3/inference/kernel.py
```

The loader verifies the pinned SHA-256 before execution. Upstream autotuning
and input upload occur outside CUDA graph replay. The reference reuses the
baseline's validation fixture, Tensor stream, timing settings and cache
conditioning. An output mismatch fails qualification. `upstream_timing`
records the ABI, library, samples and median, or `unsupported` for unmatched
contracts (e.g. compressed cache reads, split reductions or fused activation
quantization). An unsupported operation gets no automatic relative target.
The cache identity includes the applicable target, source and library settings.
`matmul_relative` is shorthand for a single `matmul` entry.

For other operations use a recorded upstream run identifier and measured median for
the same operation (including any fused epilogue), precision, inputs,
cache conditioning and timing scope.
Logical bandwidth is an effective rate, not a DRAM counter. Work counts
must describe the validation case, including live history for attention.
All requested thresholds must hold before ending exploration early, even
after successful transfer. Family coverage and numerical gates still apply.
The selected operation trace reports ratios and `met`; a missed goal leaves
the best correct baseline-preserving result available for diagnosis. An
unmatched operation has no efficiency result.

The CUDA FP8 projection policy accepts `minimum_split_groups` with `partitions`:
the latter becomes a partition ceiling, and underfilled launches select the
smallest legal K divisor that reaches the requested group count, or the largest
legal divisor within that ceiling. Wide launches keep one partition. Without
`minimum_split_groups`, `partitions` retains its fixed-count behavior.
`minimum_rows` controls FP8 pipeline eligibility;
`floating_matmul_minimum_rows` independently controls canonical F32 projections.
For native FP8 experts, `moe.fused_quantize_minimum_rows` keeps output quantization
separate below the selected row count when `fused_swiglu=True`. The paired
`expert_swiglu` operation shares the same grouped GEMM body as the fully fused
path, exposing 32-, 64- and 128-column tiles while the separate quantizer retains
its 128-value groups. The default threshold of one preserves full fusion.
FP8 projection schedules also accept `mma_dtype="float16"` to promote the
stored FP8 values exactly before multiplication when tighter accumulation
accuracy is required. Qualify the selected schedules and the resulting model.
Native FP8 expert schedules expose the same operand-promotion choice without
changing checkpoint storage, activation codes, scales or KV precision.

`SearchSettings.reuse` defaults to true. The `length_class` trace field
describes dependence on the preceding context:

| Class | What transfers across geometries |
| --- | --- |
| `invariant` | Row-local work such as projections, embeddings and routed experts. |
| `stateful` | Fixed-size state such as convolution or recurrence, retaining state-passing flags and separating single-step and chunk execution. |
| `variable_state` | Causal prefill, decode attention and KV staging reuse tile schedules. KV length changes the number of tiles and state traffic. Prefer nearby query and KV geometries; keep decode separate from prefill and preserve heads, mask/window, precision, split count and dense/staged/compressed layout. |
| `dependent` | Unknown or intrinsically length-dependent operations require exact matches. |

The trace records the proposed `schedule_hint` separately from the selected
schedule and destination timings. Only a schedule transfers: each new
geometry checks its own reference and timings. A rejection or regression
restores the full search budget. For
`variable_state` a transferred tile alone never shortens the search: a
configured efficiency target must be met on the destination workload.
`cover_implementations=True` still visits each family.

For example, a causal tile with `Q` active queries after `P` cached tokens
visits `Q*P + Q*(Q+1)/2` useful query-key pairs per head. Decode is `Q=1`.
The tile math stays the same; the traversal and KV traffic grow with `P`.
Split attention therefore classifies the KV-reading partial as `variable_state`
and its fixed-split merge as `invariant`. Split count is part of both signatures.
`SearchSettings.only` restricts search to named operations, retaining the
other declarations and reporting them as excluded from coverage.

`normalization.fused_residual=True` selects batched residual/RMS fusion for CUDA
reference graphs. It reuses the serial reduction tree and stages row values in
registers, retaining the separate calls' residual and normalization results.
The existing default rewrite policy remains available without this option.

`normalization.fused_staging=True` and `convolution.fused_staging=True` fold a
private FP32-to-FP16 staging cast into the producing operation after linear
staging has been introduced. Computation retains its original precision and the
cast remains at the same output boundary. Public buffers, exposed aliases,
in-place updates and outputs with additional consumers retain separate calls.

`moe.intermediate_dtype="bfloat16"` stores private routed contributions in 16 bits
between expert projection and reduction, retaining FP32 accumulation. The policy
updates the producer, consumer and complete alias family together. Contributions
with other users or external request bindings retain their storage. `float16`
and the default `float32` are also available; qualify the resulting rounding
boundary as part of the model's numerical policy.

`moe.packed=True` stages quantized expert inputs once in aligned expert order.
The paired projection can retain that order for its private output; the down
projection writes contributions in logical token/rank order. Counts, routes,
block scales and accumulation remain unchanged. `packed_minimum_rows` limits
eligibility by workload size. Packing requires a complete mapped CUDA expert
chain with private activation storage and one reduction partition; its cost
belongs in the complete chain's measurement.

`SearchSettings(cache_working_set_bytes=...)` conditions each CUDA measurement
with Tensor's independent working set after restoring mutable outputs and before
timing. The default keeps the existing warm measurements. The footprint and
conditioning artifact identity are recorded in search context, so results from
different residency conditions cannot share a qualification cache entry.

`liveness.py` derives state-only prefill from declared writes and dependencies.
It shares already-qualified kernel artifacts with the normal prefill phase.

For automatic program selection and a ready-to-serve result, use
[the optimization workflow](../optimization/README.md).
