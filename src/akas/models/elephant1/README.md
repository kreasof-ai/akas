# Elephant-1

`from akas.models.elephant1 import Elephant1` declares Base Labs'
`baselabs/elephant-1` decision model separately from the Qwen3.5 family. The
reader validates the untied language head, the 32-layer dense hybrid decoder and
the 27-block vision tower. Full-attention layers use Elephant-1's
block-bidirectional mask; linear-attention layers stay causal. The model has no
MTP head.

Compile a program with enough chunk capacity for the state prefix and question
suffix (2048 tokens is the standard benchmark geometry). The compiled graph
emits 256 answer-slot logits, not a next-token distribution.

```python
from akas.models.elephant1 import Elephant1
from akas.compilation import compile_checkpoint

compile_checkpoint(
    Elephant1,
    "build/checkpoints/elephant-1/bf16",
    "build/elephant-1/decision-b1",
    geometries=[(1, 2048)],
    max_requests=1,
    max_context=2048,
    search=True,
)
```

Use `Elephant1Decision` for the checkpoint's actual decision interface. It
renders the state/question suffix, runs a block-bidirectional prefix followed
by a block-bidirectional suffix, and reads the `slot_lm` answer-slot rows. No
token is sampled.

```python
from akas.models.elephant1 import Elephant1

state = "I was charged twice this month, please refund one of them."
with Elephant1.decisions(
    "build/checkpoints/elephant-1/bf16",
    "build/elephant-1/decision-b1",
) as decision:
    p_yes = decision.noul(state, "Is the customer asking for a refund?")
    team = decision.choice(
        state,
        {
            "billing": "Charges, refunds, invoices",
            "technical": "App or site faults",
            "fraud": "Suspected unauthorised use",
        },
        "Which team should handle this?",
    )
    urgency = decision.score(
        state,
        ["Can wait", "Today", "Blocking the customer now"],
        "How urgent is this?",
    )
    answers = decision.decide(
        state,
        {
            "refund": {
                "type": "noul",
                "instructions": "Is the customer asking for a refund?",
            },
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {
                    "billing": "Charges, refunds, invoices",
                    "technical": "App or site faults",
                    "fraud": "Suspected unauthorised use",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["Can wait", "Today", "Blocking the customer now"],
            },
        },
    )
```

`noul` returns P(yes). `choice` returns the selected name, all option
probabilities and confidence. `score` returns the probability-weighted level,
legend, probabilities and confidence. `decide` accepts a mapping of question
IDs and returns all three answer types together.

The decision benchmark remains one forward pass per request, not
autoregressive decoding. The benchmark declaration is
`benchmarks/models/elephant-1.json` and the workloads are
`decision-forward-v1` (2048 text tokens) and `decision-vision-v1` (1024 merged
image tokens plus 128 text tokens).

`Elephant1Decision` currently serves text-only compiled programs. Multimodal
programs use the same 256-way slot readout, but image preprocessing and media
state are supplied by the multimodal engine path rather than this text helper.

```sh
python -m tools.baselines onejev elephant-1 --decision --optimized
python -m tools.baselines akas elephant-1 --decision --optimized \
  --bundle build/elephant-1/text-b4-final --workload decision-forward-v1
python -m tools.campaign_report \
  --runs AKAS_RUN_1 AKAS_RUN_4 AKAS_RUN_16 AKAS_RUN_64 \
  --model elephant-1 --workload decision-forward-v1
```

For multimodal use, compile with `model_options={"multimodal": True,
"image_size": 1024}` and a 1152-token geometry. The vision tower keeps its
patch order in the same spatial-merge layout as the checkpoint, applies the
learned position interpolation and axial rotary frequencies, then merges 2x2
patches before the language model. The benchmark driver writes normalized image
patches to the compiled `pixels` input. The `hidden` feature is the final
language-model norm output; `slot_logits` is the 256-way decision readout.

## Optional block-FP8 projections

Set `model_options={"fp8": True}` to quantize the language projection weights
on first use and execute FP8 matrix products with dynamic group-128 activation
quantization. The projection selection follows Qwen3.5-27B-FP8: full-attention
Q/K/V/O, linear-attention QKV/Z/O, and MLP gate/up/down are FP8; embeddings,
norms, the untied head, Q/K norms, A/B gate coefficients, convolutions and the
vision tower stay BF16. Weights use E4M3 with BF16-rounded 128x128 scales.
Activation scales are computed per token and 128 channels.

The first FP8 upload builds a reusable cache in
`build/checkpoints/elephant-1/fp8-block-v1`; subsequent loads read it. The
cache is derived from the same pinned BF16 checkpoint, so `--format fp8` does
not require a second model download.

```python
compile_checkpoint(
    Elephant1,
    "build/checkpoints/elephant-1/bf16",
    "build/elephant-1/fp8-b1-final",
    geometries=[(1, 2048)],
    max_requests=1,
    max_context=2048,
    search=True,
    model_options={"fp8": True},
)
```

For multimodal FP8, add `"multimodal": True, "image_size": 1024` and use a
1152-token geometry. Benchmark it with the same decision workload:

```sh
python -m tools.baselines akas elephant-1 --format fp8 --decision --optimized \
  --bundle build/elephant-1/fp8-b4-final --workload decision-forward-v1
python -m tools.baselines akas elephant-1 --format fp8 --decision --multimodal \
  --optimized --bundle build/elephant-1/fp8-mm-b4-final \
  --workload decision-vision-v1
```

FP8 is an optional speed/accuracy trade-off, not a bitwise replacement for the
BF16 decision path. Compare decisions and hidden features against the BF16
bundle on the same prompts before selecting it for a deployment.
