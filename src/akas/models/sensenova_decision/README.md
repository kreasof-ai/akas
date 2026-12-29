# SenseNova Decision 4B

`akas.models.sensenova_decision:SenseNovaDecision` reads the pinned BF16
checkpoint declared in `benchmarks/models/sensenova-decision-4b.json`.
Keep the original `native/` tokenizer directory alongside `config.json` and
`model.safetensors`. The separate `sensenova` baseline worker also needs the
published Python runtime from that revision.

This definition supports single-question classification. It reads the final
live token and returns 255 logits in checkpoint answer-code order. Apply
`probabilities(logits, choices)` to the active codes. The caller supplies the
rendered tokens including the final `<|fim_suffix|>` readout. Bounding boxes,
temporal localization, calibration and the structured request API are outside
this interface.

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
