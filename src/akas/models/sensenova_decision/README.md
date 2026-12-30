# SenseNova Decision 4B

`akas.models.sensenova_decision:SenseNovaDecision` reads the pinned BF16
checkpoint declared in `benchmarks/models/sensenova-decision-4b.json`.
Keep the original `native/` tokenizer directory alongside `config.json` and
`model.safetensors`. The separate `sensenova` baseline worker also needs the
published Python runtime from that revision.

This definition supports single-question classification. It reads the final
live token and returns 255 logits in checkpoint answer-code order. Apply
`probabilities(logits, choices)` to the active codes. The caller supplies the
rendered tokens including the final `<|fim_suffix|>` readout. The HTTP adapter
renders each question independently. Bounding boxes, temporal localization
and calibration are unsupported.

## Fresh L40S provider

Start in the repository root on Linux with `uv`, Python 3.12, a CUDA 12.9
compatible NVIDIA driver and an available L40S. Run the first block once
in a clean checkout. The [pinned runtime archive](https://github.com/kreasof-ai/akas/releases/tag/sensenova-l40s-4b31b094)
contains the selected schedules, geometries and compiled `sm_89` binaries
for AKAS `4b31b094`. No compiler, search or NVRTC bootstrap is required.
Finish setup before issuing a short-lived tunnel credential.

```bash
set -euo pipefail
nvidia-smi
uv sync --locked --no-dev --extra vision-serving
mkdir -p build
curl -fLsS https://github.com/kreasof-ai/akas/releases/download/sensenova-l40s-4b31b094/sensenova-l40s-4b31b094.tar.gz -o build/runtime.tar.gz
echo '4380b8633a737bbaaee8de8bef3dfc0cfd9964c08c0c4a147f33e6cac66ca5e1  build/runtime.tar.gz' | sha256sum -c -
tar -xzf build/runtime.tar.gz -C build
ckpt=build/checkpoints/sensenova-decision-4b/bf16
uvx --from huggingface-hub hf download sensenova/SenseNova-Decision-4B \
  --revision e45a98aeb216903eb96e8f0b446b93a2e1d4a454 --local-dir "$ckpt"
(cd "$ckpt" && echo 'b51c62081f01ef4877d39c31ca60aa1b8573e80d4609220255e264263dd42b73  model.safetensors' | sha256sum -c -)
```

<details>
<summary>Optional: rebuild and search from scratch instead of fetching binaries</summary>

Use a separate checkout with the verified checkpoint. This can choose different schedules.

```bash
ckpt=build/checkpoints/sensenova-decision-4b/bf16
uv sync --locked --extra compiler --extra vision-serving
uv run --no-sync python tools/bootstrap_nvrtc.py --out build/nvrtc-12.9
export TENSOR_NVRTC_HOME="$PWD/build/nvrtc-12.9"
uv run --no-sync akas compile --profile vision --definition akas.models.sensenova_decision:SenseNovaDecision \
  --checkpoint "$ckpt" --out build/sense-patches \
  --config '{"provider":"cuda","image_size":1024,"batches":[1,4],"search_settings":{"cover_implementations":true,"reuse":false,"budget":8,"cache_working_set_bytes":134217728}}'
uv run --no-sync python - <<'PY'
from akas.compilation import compile_checkpoint
from akas.models.sensenova_decision import SenseNovaDecision
for name, chunk, vision in [('sense-text-residual', 2048, False), ('sense-shared', 1280, True)]:
    compile_checkpoint(SenseNovaDecision, 'build/checkpoints/sensenova-decision-4b/bf16',
        'build/' + name, geometries=[(1, chunk), (4, chunk)], max_requests=4,
        max_context=chunk, model_options=dict(fp8=True, fused_prefill=True,
            compact_residual=True, multimodal=vision, shared_image=vision),
        search_settings=dict(cover_implementations=True, reuse=False, budget=8,
            cache_working_set_bytes=134217728))
PY
```

</details>

On each boot, run in the foreground from the repository root:

```bash
uv run --no-sync akas serve --host 127.0.0.1 --port 8080 --systemone \
  --factory akas.models.sensenova_decision.interface:service \
  --config '{"checkpoint":"build/checkpoints/sensenova-decision-4b/bf16","bundle":"build/sense-text-residual","vision_bundle":"build/sense-shared","patch_bundle":"build/sense-patches"}'
```

From another terminal check `curl -fsS http://127.0.0.1:8080/health`.
For the optional provider tunnel, obtain the binary and fresh credential
separately. In their private directory outside the checkout, run:

```bash
chmod 700 carsa-inference
chmod 600 carsa-inference.json
./carsa-inference -endpoint http://127.0.0.1:8080/v1/systemone
```

Keep both processes running. This launch uses the stock HTTP server without
the local diagnostic recorder. The provider supports one image per request
and 256 rendered text tokens per question, including instructions and options.

## HTTP decisions

Point `akas serve` at the text and/or vision programs compiled below. The
service also reads the answer codebook from `sensenova_decision/config.json`
in the checkpoint. For CUDA vision serving, install the `vision-serving`
extra and compile the patch conversion once with the `compiler` extra.
Match `image_size` and `batches` to the vision program's prefill geometries.

```sh
akas compile --profile vision --definition akas.models.sensenova_decision:SenseNovaDecision \
  --checkpoint build/checkpoints/sensenova-decision-4b/bf16 --out build/sense-patches \
  --config '{"provider":"cuda","image_size":1024,"batches":[1,4],"search_settings":{"cover_implementations":true,"reuse":false,"budget":8,"cache_working_set_bytes":134217728}}'

akas serve --systemone --factory akas.models.sensenova_decision.interface:service \
  --config '{"checkpoint":"build/checkpoints/sensenova-decision-4b/bf16","bundle":"build/sense-text-residual","vision_bundle":"build/sense-mm-compact","patch_bundle":"build/sense-patches"}'
```

With `patch_bundle`, each 1024×1024 image uploads as 3 MiB of RGB bytes.
CUDA normalizes, rearranges and duplicates the pixels into the existing BF16
input buffer. The service decodes each image on receipt. It uses libspng for
matching 8-bit RGB PNGs and Pillow for other supported inputs. Omitting
`patch_bundle` selects host preprocessing with the `serving` extra. For text
only, omit both `vision_bundle` and `patch_bundle`.

```sh
curl http://127.0.0.1:8103/v1/systemone -H 'Content-Type: application/json' \
  -d '{"state":"Paris is the capital of France.","questions":{"capital":{"type":"choice","instructions":"What is the capital of France?","criteria":{"Rome":"Rome","Paris":"Paris"}},"in_france":{"type":"noul","instructions":"Is Paris in France?"}}}'
```

The response contains `model`, `answers` keyed by question name and `usage`.
`input_tokens` counts each rendered question, including its copy of the state;
`output_tokens` is zero. `choice` takes named options, `noul` returns the
probability of true, and `score` takes an array of up to ten descriptions
ordered from level zero. Probabilities are uncalibrated. Requests can contain
up to 32 questions. The server waits up to 1 ms to fill a partial batch.

For one image, use a leading asset ID, e.g. `"state":"@photo\nInspect this."`
with `"assets":{"@photo":{"format":"png","data_base64":"..."}}`. Supply
raw base64 PNG or JPEG bytes (up to 1568 pixels per side, 8 MiB request
limit). The adapter resizes to the program's square resolution and places
the merged image tokens before the chat prompt. It uses a shorter vision
instruction to fit the 128-token text budget. This differs from the upstream
Predictor's inline image placement. Only inline JSON assets are supported.

SystemOne connectors may instead send `images` as an empty array or a
single JPEG/PNG data URI in an array. Omit `assets` in this mode. Both
`SenseNova-Decision` and `sensenova-decision-4B` are accepted.

## Geometry and compilation

Use one program per image resolution. The image is a square with side divisible
by 32. Its merged token count is `(image_size // 32) ** 2`. Place those image
tokens first, followed by text. Write normalized image patches in Qwen merge
order to `pixels` before prefill. The language attention uses interleaved
temporal, height and width positions for that leading image. Arbitrary media
placement is unsupported.

Each program can contain several batch and prompt sizes. For a single
request use `decision_chunk(executor, len(tokens))` and pass the returned
chunk to `executor.prefill`. Keep the entire prompt in a single forward:
splitting it changes the bidirectional attention context. Compile a matching
row count for each desired batch and chunk.

```python
from akas.compilation import compile_checkpoint
from akas.models.sensenova_decision import SenseNovaDecision

compile_checkpoint(
    SenseNovaDecision,
    "build/checkpoints/sensenova-decision-4b/bf16",
    "build/sense-text-example",
    geometries=[(1, 512), (4, 512), (1, 2048), (4, 2048)],
    max_requests=4,
    max_context=2048,
    model_options={"fp8": True, "fused_prefill": True, "compact_residual": True},
    search_settings={"cover_implementations": True, "reuse": False, "budget": 8},
)
```

For multiple questions on one camera frame, set `shared_image=True` with
`multimodal=True`, `geometries=[(1,1280),(4,1280)]` and `max_context=1280`.
Each batch takes one image and broadcasts its merged features to independent
language rows. The server groups these rows by request and chunk. Five
questions require two vision passes. Use a patch bundle containing batch one.

For 512-pixel images with 128 or 256 text tokens, set `multimodal=True`
and `image_size=512` in `model_options`, and use chunks 384 and 512.
For 1024-pixel images use chunks 1152 and 1280. FP8 applies to the large
language projections using 128×128 weight blocks and group-128 activation
scales. The vision tower and classification weights retain BF16 storage.
`fp8=False` selects the BF16 graph.

The L40S text configuration above uses `fused_prefill` to combine the
four-tap convolution and GDN preparation for chunks divisible by 16. With
128-row alignment it also combines the gate and up projections with SwiGLU.
`compact_residual` stores projection results in BF16 at the rounding point
before residual addition. Both options default to false and require FP8 to
take effect. Unaligned shapes retain separate operations where needed.

For the 1024-pixel L40S measurement use `model_options={"fp8": True,
"fused_prefill": True, "multimodal": True, "image_size": 1024}` with
`geometries=[(1, 1152), (4, 1152)]` and `max_context=1280`. The aligned
vision path uses BF16 normalization outputs, dense attention and fused
projection, bias and residual addition. GELU remains a separate operation.

The decision benchmark times synthetic inputs through the executor. It
excludes host media preparation and upload. The published Predictor baseline
includes request processing. Their throughput ratios do not establish
accuracy or end-to-end application speedup.
