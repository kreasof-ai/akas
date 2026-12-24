# AGENTS.md — AKAS

Read this file completely before making changes, running benchmarks, or launching GPU jobs. AKAS is organized with strict structural invariants and forensic benchmark provenance. Most mistakes come from writing redundant scripts or bypassing existing workflows.

---

## 1. Ownership Boundary (`akas` vs `tensor`)

- **`akas` owns:** model declarations (`src/akas/models/`), checkpoint loading/upload (`src/akas/checkpoints/`), quantization formats/codecs (`src/akas/quantization/`), operation families and `@kernel` bodies (`src/akas/ops/`), graph composition/rewrites/policies (`src/akas/compilation/`), autonomous deployment optimization (`src/akas/optimization/`), request state/executor/serving (`src/akas/execution/`, `src/akas/scheduling/`, `src/akas/serving/`), and benchmark history/reporting (`src/akas/benchmarking/`, `benchmarks/`, `tools/`).
- **`tensor` owns:** TileLang/TIRx lowering, CUDA/WebGPU/CPU codegen, `.tbin`/`.tpack` artifact formats, runtime buffer/stream/graph execution, and generic schedule search/timing primitives (`ScheduleSearch`, `ScheduleProfile`, `tune_shapes`, `select_regions`, `cuda_working_set`, `measure_cuda`, `measure_cuda_sequence`).
- **Rule:** If you need a compiler feature (e.g., lowering attributes, buffer views, ABI descriptors), add it as a general compiler feature in `tensor`. Never put model-specific kernels into `tensor`, and never reimplement `tensor`'s compiler or timing primitives inside `akas`.

---

## 2. Do Not Reinvent Existing Workflows

Before writing any script in `tools/` or `build/`, check the existing entry points. **Do not create ad-hoc `tools/<device>_*.py` scripts, parallel `benchmarks/configs/` directories, or custom markdown reports.**

| Task | Existing Canonical Tool / Module | What NOT To Do |
| --- | --- | --- |
| Define workloads | `src/akas/benchmarking/workloads/*.json` (`standard-v1`, `concurrent-prefill-v1`, `single-user-long-context-v1`) | Do not hardcode ad-hoc batch/prefix lists in one-off scripts or mutate versioned workload JSONs. |
| Declare models | `benchmarks/models/<model-id>.json` | Do not add model-name switches to runners or duplicate checkpoint metadata outside `benchmarks/models/`. |
| Run vLLM / SGLang / llama.cpp baselines | `python -m tools.baselines <runtime> <model> [--format ...] [--optimized] [--streaming] [--workload ...]` | Do not write custom baseline wrappers, change baseline flags between AKAS trials, or re-measure baselines on every AKAS tuning run. Measure once, freeze, and lock (`baseline_lock`). |
| Compile & tune a program | `akas compile` / `akas.compilation.compile:compile_checkpoint` (beam search is enabled by default), with `SearchSettings(cover_implementations=True)` for performance work | Do not set `search=False` and write manual sweep scripts that bypass `akas.compilation.tuning` and independent operation validation. A single candidate is not a performance comparison. |
| Seed from prior runs | `akas history seed RUN_ID --phase ... --batch ... --chunk ...` or `akas.optimization.incumbents:seed` | Do not manually copy/paste `.tbin` files across incompatible phases or skip requalification of seeded schedules. |
| Optimize a deployment end-to-end | `akas optimize` / `akas.optimization.supervisor:optimize` | Do not promote isolated kernel winners without running full-model evaluation across all requested shapes (`akas.optimization.evaluation`). |
| Run a campaign matrix | `python -m tools.campaign --spec benchmarks/campaigns/<spec>.json --budget ... --slice ... --out build/<dir>` | Do not write custom campaign loops or bypass campaign state/lock management. |
| Profile kernels & phases | `python -m tools.cuda_profile` (`--captured` for CUPTI graph attribution, `--counter-range` for Nsight Compute, `--observe op:arg` for routing/buffers); `tools.vulkan_profile` / `tools.vulkan_tune` | Do not write ad-hoc Python loop timers that measure host dispatch overhead or hot L2 residency without `cuda_working_set`. |
| Render & validate reports | `python -m tools.campaign_report --campaign ...` and `python -m tools.campaign_report --check` | Never hand-edit generated Markdown/CSV files in `benchmarks/reports/` or write custom `REPORT.md` / `FINAL_REPORT.md` files. |
| Archive runs & reports | `python -m tools.benchmark_archive publish`, `check --objects`, `check --tracked`, `prune`, `fetch` | Never commit payload files under `benchmarks/runs/` or `benchmarks/reports/` directly to `main`. |

---

## 3. Structural & Codebase Invariants (Enforced by Tests & CI)

### A. Uniform Seven-File Operation & Codec Layout (`tests/test_ops_structure.py`)
Every operation family (`src/akas/ops/<family>/`) and every quantization codec (`src/akas/quantization/<scope>/<format>/`) must have **exact** file parity:
```text
__init__.py        package boundary (codecs export only FORMAT)
definition.py     signatures, OutputABI, VALIDATIONS, policies, IMPLEMENTATIONS
kernel.py         shared portable @kernel computations and inline @T.macro helpers
cuda.py           CUDA specializations, shared bindings, and provider IMPLEMENTATIONS
webgpu.py         WebGPU specializations, shared bindings, and provider IMPLEMENTATIONS
hip.py           HIP specializations; shared computations live in kernel.py
validation.py     independent host/reference numerical and state expectations
README.md         concrete backend specialization reasons and supported contracts
```
- No extra `.py` files or subdirectories are allowed inside any operation or codec package.
- Every registered implementation factory must take `(spec, schedule)` (`tests/test_quantization_conventions.py`).
- Operations must never import from `akas.checkpoints`.

### B. Lazy Compiler Imports (`tests/test_quantization_conventions.py`, `tests/test_engine_layout.py`)
- Importing `akas`, `akas.ops.*`, `akas.quantization.*`, `akas.models.*`, or `akas.execution.*` **must succeed without compiler or framework packages installed**.
- **Never** import `tensor.compiler.*`, `akas.compilation.*`, `tilelang`, `tvm`, `tvm_ffi`, `torch`, or `triton` at module top level in runtime, model, operation, or codec files. Import `tilelang.language as T` and `tensor.compiler.*` **inside** the `(spec, schedule)` factory function.

### C. Functional `@kernel` Boundary (`tests/test_functional_kernels.py`)
- Every standalone device kernel in `src/akas/ops/` and `src/akas/quantization/` must use `@kernel` from `akas.kernels.kernel` with typed `Tensor(shape, dtype)` parameters, `output(shape, dtype)` declarations, and a single unconditional `return`.
- Mutated state inputs must appear in the return value.
- Standalone `@T.prim_func` and `primitive(...)` calls in `ops/` and `quantization/` are prohibited and fail `test_functional_kernels.py`.

### D. Forensic Kernel Hash Lock (`tests/test_engine_layout.py`, `tests/fixtures/kernel-computations.json`)
- All launch bodies and arithmetic `@T.macro` helpers in `ops/` and `quantization/` are AST-hashed and locked in `tests/fixtures/kernel-computations.json` (and inline CUDA source constants in `tests/fixtures/kernel-arithmetic.json`).
- **Do not modify existing kernel bodies in place without qualification.**
  - Prefer adding new schedule/policy parameters or a separate factory while keeping the default computation AST unchanged.
  - If an existing computation body is intentionally replaced, it **must** preserve default bitwise behavior, be verified by a sealed qualification run in `benchmarks/runs/<run-id>/` where `report.json` has `all(check["bitwise"] for check in report["metadata"]["checks"])`, and be registered under `qualified_replacements` in `tests/fixtures/kernel-computations.json`.

### E. Architecture (`tests/test_import_architecture.py`)
- **Module cycle.** Keep the import-time module graph acyclic. The runtime graph also includes function-local imports. Imports inside `if TYPE_CHECKING:` and `if typing.TYPE_CHECKING:` bodies are outside the runtime graph.
- **Tangle.** Keep dependencies between functions, classes, and module bindings acyclic across modules. Within one module, a cycle involving more than seven symbols also fails. Methods and fields belong to their class for this check.
- **Field leak.** Keep representation-dependent operations inside the class or its group of mutually dependent symbols. The check flags external writes, indexing, and method calls on fields of classes that work with their own state and keep some of it internal. It follows simple getters and properties that return a stored field.
- **Shallow module.** Keep the externally used interface narrow. A module or package fails when it exposes more than seven functions, exposes at least as many as it hides, and exposes more than seven symbol groups or more than seven functions in one group.
- Keep private modules and symbols within their owning packages. Use an interface exposed by the owner for cross-package dependencies.
- Import symbols from their owning modules. When moving a definition, update its callers and remove unused forwarding imports. Keep explicit exports for package and registration contracts.
- The checks analyze `src/akas` statically. Symbol resolution covers explicit imports and re-exports, annotations, constructor calls, and simple aliases. Dynamic dispatch and reflection are outside its scope.
- `tests/fixtures/import-architecture.json` records existing findings by dependency, field consumer, or exposed function. Fix new violations at the boundary and remove baseline entries as the underlying violations are resolved.

---

## 4. Forensic Benchmarking & Qualification Standards

### A. Provenance & Source Integrity (`akas.benchmarking.history.Recorder`)
- Every measurement, qualification, or diagnostic run is recorded through `Recorder`.
- When co-developing with `../tensor`, pass `dependency_sources={"tensor": Path("../tensor")}` so the exact Tensor working tree is snapshotted and checksummed.
- **Never edit source files in `akas` or `tensor` while a measurement or campaign is running.** `Recorder` and `tools.campaign` hash the source tree at start and completion; mid-run edits mark the run `invalidated`.

### B. Timing Protocol Separation
Never mix timing scopes or compute cross-protocol speedups:
1. **`client-stream-burst-v1`**: Concurrent token-arrival timing (`benchmarking.streaming.engine_burst` for AKAS; `tools.baselines --streaming` for vLLM/SGLang). Prefill rate = total prompt tokens / max TTFT; decode rate = remaining 127 tokens / max decode interval.
2. **`native-token-phase-v1` / `native-token-step-v2`**: Synchronized `Executor` phase timings (`akas bench`), excluding HTTP/scheduler queues.
3. **Isolated Kernel / Sequence Diagnostics**: `tools.cuda_profile` (`measure_cuda_sequence` or `--captured` CUPTI) and `tensor.compiler.tuning.measure_cuda` (with `cuda_working_set` to prevent unrealistic hot-L2 small-batch winners).

**Comparison validity:** A comparison is valid only within the three canonical report tables: **prefill tok/s**, **decode tok/s**, and **complete-burst output tok/s**. Any number outside those three tables is invalid for comparison. Ad-hoc probes, native `Session.decode_steps()` timings, different prompt sets, and other diagnostics must never be substituted for or compared against canonical table entries. Canonical implementations live in `src/akas/benchmarking/streaming.py` (`phase_metrics`, `stream_burst`), `tools/baselines/common.py` (wall-clock burst accounting), and `tools/campaign_report.py` (the three report tables); transport adapters are in `tools/baselines/{akas,vllm,sglang,llama}.py`.

### C. What "Qualified" Means (Removing `†`)
A profile in `benchmarks/reports/` carries `†` (`unqualified`) until all required checks pass on the **exact measured program binary**:
- **Operation Qualification:** Every operation instance in the compiled phases passes its independent `validation.py` reference check.
- **Workload Qualification:** Every requested batch/prefix shape completes all repetitions with exact token counts, deterministic greedy token IDs across repeats, valid slot reuse, and diagnostic logit/hidden error within tolerance.
- **Independent Full-Model Qualification:** Qualify a checkpoint/precision
  path by token-level top-1 agreement, not sequence-exact greedy output.
  Measure agreement on the same real prompts and teacher-forced positions for
  every required reference (vLLM, SGLang, and/or the FP64/precision-matched
  oracle). The tiers are:
  - **Unqualified:** below 90%.
  - **Qualified (minimum):** at least 90%.
  - **Decent:** at least 95%.
  - **Ideal:** at least 99%.
  Retain aggregate and per-dataset matches/tokens. Exact output, common-prefix
  length, and logit RMS remain diagnostics; they are not whole-model gates.
  The 90% floor is a bare minimum, not a performance target.
- **Never** remove `†` by editing report text or weakening tolerances.

### D. Performance Exploration Gate (No Silent Weak Winners)
A claim that a kernel, schedule, or program is faster, best, at peak, or at
prefill/decode parity is invalid unless the following evidence is retained:

1. **Search is enabled.** Use `akas optimize` or `akas compile` with beam search
   enabled. `search=False` is only for exact reproduction or diagnostics; it
   cannot be used as performance evidence or passed to
   `--model-throughput-qualified`.
2. **Every kernel choice is covered.** For every optimized operation, all
   compatible registered implementations must have a measured outcome or an
   explicit incompatibility record. Performance searches use
   `SearchSettings(cover_implementations=True)`; the tuning trace must include
   `eligible_implementations` and `coverage`.
3. **The historical best is a comparator.** Seed from prior qualified schedules
   through `akas.optimization.incumbents.seed`, which selects the fastest
   compatible historical schedule per operation, and compare the composed
   candidate against the best prior run on the same model, hardware, workload,
   and timing protocol. A missing comparator must be recorded as missing; it
   must never be treated as a win.
4. **The whole workload is measured.** Isolated kernel timings are diagnostics.
   Promotion requires the canonical full-model harness on every requested
   shape, with all raw samples retained. Do not drop a slow shape or substitute
   an estimate for a measurement.
5. **The comparison is explicit.** Performance runs record
   `comparator_run_id`, coverage, and per-shape prefill/decode/burst ratios.
   Use `--require-speedup` for a best/peak/parity claim; a slower shape must be
   reported, not silently accepted.

If the budget cannot satisfy this gate, stop and report **incomplete
exploration**. Keep the incumbent unchanged. A candidate is never a winner
merely because it is the only candidate that was measured.

### E. Operation-Level Latency Winners (Cross-Model)

- Operation tuning records the winning latency configuration in
  `akas.optimization.latency.OperationLatencyHistory`, keyed by operation kind,
  semantic parameters, provider, target, and device. Model/checkpoint identity
  is deliberately excluded so another workload or model with the same operation
  signature can reuse the winner.
- `tuning.qualify` records each correctness-qualified winner and seeds later
  searches from exact signature matches. `OperationLatencyHistory.profile()`
  exports matching winners as a Tensor `ScheduleProfile` for explicit reuse.
- Keep this history under `build/operation-latency` by default (or
  `AKAS_OPERATION_LATENCY`); tests use temporary roots. Never substitute these
  operation winners for model-level `incumbents.seed` qualification.

### F. Cloud / Remote GPU Discipline (Modal, etc.)
- Use the local GPU (e.g., L40S) for offline compilation, AST/IR inspection, unit tests, and small numerical checks before allocating paid remote GPUs (e.g., H200).
- Verify checkpoint/volume readiness before launching a GPU container.
- Run one GPU benchmark process at a time with explicit timeouts, reuse compiled/qualified caches across continuations, and ensure remote GPU containers are stopped immediately after the run finishes.

---

## 5. Required Verification Before Completing Work

Run these checks locally before declaring any code or report change complete:

```sh
# 1. Lint and format check
uv run --no-sync ruff check src examples tests tools
uv run --no-sync ruff format --check src/akas/ops src/akas/kernels src/akas/quantization src/akas/models src/akas/compilation

# 2. Structural, convention, and forensic hash-lock tests
uv run --no-sync python -m pytest \
  tests/test_ops_structure.py \
  tests/test_engine_layout.py \
  tests/test_functional_kernels.py \
  tests/test_import_architecture.py \
  tests/test_quantization_conventions.py \
  tests/test_model_conventions.py \
  tests/test_program_contracts.py \
  tests/test_benchmark_history.py \
  tests/test_benchmark_archive.py \
  tests/test_campaign.py \
  tests/test_campaign_report.py \
  tests/test_optimization.py

# 3. Benchmark report and archive integrity checks
uv run --no-sync python -m tools.campaign_report --check
uv run --no-sync python -m tools.benchmark_archive check --tracked
```
