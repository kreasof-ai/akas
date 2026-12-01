# LoopDVR

The [upstream model](https://github.com/Intellindust-AI-Lab/LoopDVR) has twelve
640×640 image-recognition checkpoints: LoopDet, LoopSeg and LoopPose in S, M, L
and X sizes. The single `LoopDVR` declaration chooses the exact configuration
from the release checkpoint's embedded model ID.

The graph uses native AKAS operations and the shared Forward compiler. The
six ViT block groups and two decoder groups reuse their weights on each
iteration. Per-iteration loop adapters have independent parameters.
Convolution/BatchNorm and VGG-style parallel convolution branches are folded at
weight preparation; 1×1 projections do not materialize an im2col buffer.
The remaining convolution patches feed the shared tiled GEMM. LayerScale and
loop-adapter residual coefficients are fused into one operation. The graph
keeps all learned computations on the device, including the deformable
attention, top-k proposals, distribution refinement and task-specific heads.
Only fixed position tables and inference weights are derived on the host.

## Compile and run

Download the official v1.0 weights using the upstream
[downloader](https://github.com/Intellindust-AI-Lab/LoopDVR/blob/main/tools/download_weights.py)
and place them at the paths declared in `benchmarks/models/loop{det,seg,pose}-*.json`.
The source format is PyTorch PTH (loaded with `weights_only=True`).
PyTorch is needed only for the checkpoint reader, not for graph execution.

```powershell
$env:WGPU_BACKEND_TYPE = 'Vulkan'
uv run --no-sync akas compile --profile vision `
  --definition akas.models.loopdvr:LoopDVR `
  --checkpoint build/checkpoints/loopdvr/loopdet-s.pth `
  --out build/loopdvr/loopdet-s

uv run --no-sync akas predict `
  --factory akas.models.loopdvr.interface:service `
  --checkpoint build/checkpoints/loopdvr/loopdet-s.pth `
  --bundle build/loopdvr/loopdet-s --input example.jpg --out result.npz
```

The vision profile uses the standard Forward compilation, reference
qualification and beam search, not the token-request optimizer. A bundle
has one batch-1 predict graph; it is bound to the exact source checkpoint
SHA-256. The FP32 WebGPU path is the initial precision contract.
CUDA dense projections and full-attention routing, FP16 qualification, and
batch sizes above one are not implemented.

For checkpoint-backed optimization, put the upstream Python source tree at
`build/loopdvr-reference` and run the declared twelve-model campaign:

```powershell
uv run --no-sync python -m tools.campaign --spec benchmarks/campaigns/loopdvr-vision-v1.json --budget 3h --slice 15m --out build/loopdvr-campaign
```

The shared optimizer freezes the upstream reference output and checkpoint
checksums, tunes operation geometries, and publishes a vision bundle only after
the entire declared image workload passes full-model parity and deterministic
repeat checks. The report uses the image-forward timing protocol, not token
throughput. The v1.0 LoopPose-M checkpoint has 512 decoder FFN channels;
the released YAML's 1024-channel setting does not match its tensor inventory.
Box deformable attention consumes the checkpoint's stored `num_points_scale`
values rather than reconstructing nominal reciprocals of the point counts.
For the follow-up campaign after the initial pilot, use
`benchmarks/campaigns/loopdvr-vision-v2.json` with a new output directory; it
seeds the prior content-addressed caches and frozen reference outputs.

The speed candidates are declared independently of the original FP32 graph.
`attention_algorithm="matrix"` uses batched tiled score/value products and
parallel row softmax; `"flash"` retains split softmax statistics instead of the
full score matrices. `projection_mode="f32-fused"` fuses ReLU/SiLU output
writes and joint QKV split/rotation; `"w16a16"` tests half operands and FP32
accumulation for large static projections. The latter is a mixed-precision candidate, not a
full FP16 graph. All use the same frozen upstream FP32 qualification gate.

For a speed-oriented compile, pass the graph options through the existing
`--config` argument:

```powershell
uv run --no-sync akas compile --profile vision `
  --definition akas.models.loopdvr:LoopDVR `
  --checkpoint build/checkpoints/loopdvr/loopdet-s.pth `
  --config '{"attention_algorithm":"matrix","projection_mode":"f32-fused"}' `
  --out build/loopdvr/loopdet-s-fast
```

The checkpoint-backed optimizer accepts these options via `--forward-options`.
Use a qualified deployment from the fast campaign rather than assuming that a
compiled candidate passes the full-model gate. The follow-up matrix is declared
in `benchmarks/campaigns/loopdvr-vision-fast-v1.json` and reuses the retained
operation and reference evidence from the earlier campaign directories.

```python
from PIL import Image
from akas.models.loopdvr.interface import service, prepare, postprocess

with service(
    "build/checkpoints/loopdvr/loopseg-s.pth", "build/loopdvr/loopseg-s"
) as model:
    image = Image.open("example.jpg")
    raw = model.predict(prepare(image, model.config))
    result = postprocess(raw, image.size, model.config.task)
```

Raw outputs follow upstream's logits/boxes/masks/keypoints contract. Host
postprocessing uses original image dimensions and chooses the top query-class
pairs. The compiled graph outputs logits, not thresholded or rendered images.

The twelve architecture graphs can be composed without a GPU. Successful
composition alone is not checkpoint-backed numerical qualification or a
measured latency improvement.

