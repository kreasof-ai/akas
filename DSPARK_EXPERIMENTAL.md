<!-- DSPARK-EXPERIMENTAL: this branch is intentionally unqualified. -->

# DSpark experimental branch

This branch preserves the speculative-decoding, sampled-acceptance, and Q4×Q8
WebGPU work that is **not** ready for upstream promotion. The production
candidate is the separate `readback-batching` branch.

## Marker convention

Every changed Python file starts with `DSPARK-EXPERIMENTAL`, and changed
functions/classes carry a `DSPARK-EXPERIMENTAL` comment. The Q4_0/QAD model
configuration and relevant Markdown files carry equivalent markers. These
marks are intentional: they identify code that must be reviewed as an
unqualified experiment rather than silently promoted.

## Status

- Q4_0/Q4_K × Q8 activation projection support is experimental.
- Sampled speculative decoding at T=1 is not qualified by token equality.
- Distribution overlap, acceptance survival, emitted-token variance,
  long-context robustness, and full-model throughput qualification remain
  incomplete.
- Current Q4×Q8 results are a performance regression and must not be promoted.
- Tensor dependency: `kreasof-ai/tensor` branch `dspark-experimental` (see
  `pyproject.toml` and `uv.lock`).

## Branch base

Based on `readback-batching` (`c4668b91`), which contains only the windowed
readback regression test and documentation. This branch adds no claim of
qualification or performance improvement.