"""Single-pass classification over a Qwen3.5-4B decision backbone."""

from akas.models.definition import Definition
from akas.graph import Graph
from akas.models.elephant1.model import compose as compose_decision
from akas.models.sensenova_decision.weights import SenseNovaCheckpoint


def compose(checkpoint, *, rows, chunk, max_requests, max_context, **options):
    if not isinstance(checkpoint, SenseNovaCheckpoint) or chunk < 2:
        raise ValueError(
            "SenseNova needs a full decision prompt and its own checkpoint"
        )
    return compose_decision(
        checkpoint,
        rows=rows,
        chunk=chunk,
        max_requests=max_requests,
        max_context=max_context,
        **options,
    )


class SenseNovaDecision(Definition):
    checkpoint_type = SenseNovaCheckpoint
    checkpoint_architectures = ("SenseNovaDecisionModel", "sensenova_decision")
    optimization_space = ()
    forward_index = ("vision.json", "akas.sensenova-patches.v1")

    @classmethod
    def forward_phases(cls, checkpoint, *, provider, image_size=1024, batches=(1, 4)):
        """Compile image preparation separately for existing decision programs."""
        if (
            provider != "cuda"
            or type(image_size) is not int
            or image_size < 32
            or image_size % 32
        ):
            raise ValueError("expected CUDA and an image size divisible by 32")
        if not batches or any(type(n) is not int or n < 1 for n in batches):
            raise ValueError("expected positive image batch sizes")
        tower = checkpoint.config.vision
        phases = []
        for rows in sorted(set(batches)):
            graph = Graph(contract="bf16")
            rgb = graph.buffer(
                "rgb", (rows, image_size, image_size, 3), "uint8", role="input"
            )
            pixels = graph.buffer(
                "pixels",
                (rows * (image_size // tower.patch) ** 2, tower.patch_dim),
                "bfloat16",
                role="output",
            )
            graph("vision_rgb_patches", dict(rows=rows, side=image_size), rgb, pixels)
            phases.append(("patches", rows, graph))
        return dict(image_size=image_size), phases

    model_defaults = dict(
        multimodal=False,
        image_size=1024,
        kv_dtype="bfloat16",
        fp8=False,
        fused_prefill=False,
        compact_residual=False,
        shared_image=False,
    )
