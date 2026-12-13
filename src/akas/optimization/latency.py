"""Cross-model operation latency winners, independent of model history."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

SCHEMA = "akas.operation-latency.v1"

# Opt in by operation, never by a parameter name alone. An unknown op may
# address the entire prefix, even when its only explicit size is `r`.
_INVARIANT = frozenset(
    """
    add add_rms rms embedding linear matmul fp8_linear split_linear
    projection_partial swiglu quantize rht biased_router quantized_routes
    expert_tile_map expert_pack expert_partial expert_swiglu fp8_expert_swiglu
    routed_combine ffn mlp moe argmax masked_copy next_tokens
    bf16_linear linear_add linear_bias_activation linear_half_input linear_w16a16
    projection_merge q4_q8_ffn q4_q8_linear quantized_linear split_merge
    embedding_f32 embedding_offset block_scaled_experts fp8_experts
    expert_merge expert_pair_partial expert_routes expert_tiles moe_combine
    moe_groups quantized_experts swiglu_experts routed_expert_sum router
    biased_softmax_router capped_expert_activation capped_expert_activation_f32
    capped_expert_activation_split gdn_prepare gdn_norm qwen4_gdn_norm
    silu gelu geglu geglu_linear sigmoid gelu_bias gelu_tanh post_add_rms
    gemv head_linear linear_q16 linear_q8 ffn_q16 quantized_embedding
    dspark_block_embedding timestep_embedding majorana_decode_experts
    attention_q attention_merge attention_merge_fp8 attention_chunk_merge
    attention_chunk_active attention_cache_extent window_merge qsa_merge
    chunk_controls chunk_last
""".split()
)
_STATEFUL = frozenset(
    """
    conv conv_commit gdn_conv gdn_conv_tiled gdn_scan gdn_recurrent
    gdn_chunk_factors gdn_chunk_recurrent gdn_chunk_recurrent_int8
    gdn_mapped_recurrent gdn_mapped_recurrent_int8 chunk_gdn gdn ssm rnn
    cache_write seal selective_scan qwen4_gdn_scan qwen4_gdn_scan_int8
    residual_short_conv residual_short_conv_commit residual_short_conv_verify
    dynamic_residual_short_conv dynamic_residual_short_conv_verify
    causal_depthwise_state causal_depthwise_sequences conv_verify conv_commit_prefix
    gdn_deferred gdn_materialize
    attention_kv attention_cache_pad window_cache window_cache_tail
""".split()
)

# The same query/key tile computation traverses a variable amount of KV
# state. Split counts, windows, masks, layouts and precision remain semantic.
_VARIABLE_STATE = frozenset(
    """
    attention attention_partial attention_adaptive_partial attention_grouped
    attention_scores attention_fp8 attention_partial_fp8 causal_grouped
    attention_chunk_partial attention_chunk_hopper attention_decode_workspace
    window_grouped window_attention window_attention_current kv_stage sealkv_stage
    relative_prefill_attention relative_attention_webgpu
    cooperative_scores cooperative_values qsa_attention qsa_partial
    """.split()
)
_KV_LENGTHS = (
    "capacity",
    "max_context",
    "kv_length",
    "prefix_length",
    "history_length",
)


def length_class(operation):
    """Dependence on prior context, not on the number of rows in a launch."""
    if operation in _INVARIANT:
        return "invariant"
    if operation in _STATEFUL:
        return "stateful"
    if operation in _VARIABLE_STATE:
        return "variable_state"
    return "dependent"


def _family(operation, parameters):
    category = length_class(operation)
    if category == "dependent":
        return None
    # State passing, filter length, checkpoint mode, tile size, dtype, etc.
    # remain semantic. Never transfer between token and chunk recurrence.
    axes = {"r", "rows", "slots", "pool", "chunk", "capacity", "max_context"}
    if category == "variable_state":
        axes.update(_KV_LENGTHS)
        # Distinguish flat query rows from explicit request slots. Omitted
        # chunk denotes one query per slot (decode), not a short prefill.
        layout = sorted((axes - {"chunk"}).intersection(parameters))
        return (
            parameters.get("chunk", 1) > 1,
            layout,
            {k: v for k, v in parameters.items() if k not in axes},
        )
    if operation == "selective_scan":
        axes.update(("sequences", "frames"))
    signature = {k: v for k, v in parameters.items() if k not in axes}
    if category == "stateful":
        steps = parameters.get(
            "frames"
            if operation == "selective_scan" and "frames" in parameters
            else "chunk",
            1,
        )
        return (steps > 1, signature)
    return signature


def _distance(source, target, *, variable_state=False):
    # Compare geometry, not raw latencies from different amounts of work.
    axes = ("r", "rows", "slots", "pool", "chunk", "sequences", "frames")
    distance = sum(
        abs(math.log2(max(1, source.get(k, 1)) / max(1, target.get(k, 1))))
        for k in axes
        if isinstance(source.get(k, 1), int) and isinstance(target.get(k, 1), int)
    )
    if variable_state:
        # A zero-token history is meaningful, unlike a zero-size launch.
        distance += sum(
            abs(math.log2((1 + max(0, source[k])) / (1 + max(0, target[k]))))
            for k in _KV_LENGTHS
            if isinstance(source.get(k), int) and isinstance(target.get(k), int)
        )
    return distance


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _device_name(device):
    if device is None:
        return ""
    if isinstance(device, str):
        return device
    return str(device.get("name") or device.get("arch") or "")


class OperationLatencyHistory:
    """Persistent best schedule per operation signature and hardware target.

    Entries are keyed by operation kind, semantic parameters, provider, target
    and device.  Model identity is deliberately absent: a later workload or
    model with the same operation signature can reuse the measured winner.
    """

    def __init__(self, root=None, *, device=None):
        if root is None:
            root = os.environ.get("AKAS_OPERATION_LATENCY", "build/operation-latency")
        self.root = Path(root)
        self.path = self.root / "winners.json"
        self.device = _device_name(device)
        self._entries = self._load()

    def _load(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        if data.get("schema") != SCHEMA:
            return {}
        return {
            entry["key"]: entry
            for entry in data.get("entries", ())
            if isinstance(entry, dict) and "key" in entry
        }

    @staticmethod
    def _key(operation, parameters, provider, target, device):
        payload = dict(
            operation=str(operation),
            parameters=_canonical(parameters),
            provider=str(provider),
            target=str(target),
            device=_device_name(device),
        )
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def record(
        self,
        operation,
        parameters,
        schedule,
        seconds,
        *,
        provider,
        target,
        device=None,
        metadata=None,
    ):
        """Retain ``schedule`` when it is the fastest valid observation."""
        if not isinstance(schedule, dict) or not schedule:
            raise ValueError("operation latency schedule must be a mapping")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("operation latency must be positive and finite")
        device = self.device if device is None else _device_name(device)
        key = self._key(operation, parameters, provider, target, device)
        previous = self._entries.get(key)
        if previous is not None and previous["latency_seconds"] <= seconds:
            return False
        entry = dict(
            key=key,
            operation=str(operation),
            parameters=_canonical(parameters),
            provider=str(provider),
            target=str(target),
            device=device,
            schedule=_canonical(schedule),
            latency_seconds=float(seconds),
            metadata=_canonical(metadata or {}),
            updated_at=time.time(),
        )
        self._entries[key] = entry
        self._write()
        return True

    def best(self, operation, parameters, *, provider, target, device=None):
        """Return the winning observation for an exact operation signature."""
        device = self.device if device is None else _device_name(device)
        key = self._key(operation, parameters, provider, target, device)
        entry = self._entries.get(key)
        return None if entry is None else json.loads(json.dumps(entry))

    def seed(self, operation, parameters, *, provider, target, device=None):
        """Return a schedule hint; timing and compiled ABI never transfer."""
        device = self.device if device is None else _device_name(device)
        exact = self.best(
            operation, parameters, provider=provider, target=target, device=device
        )
        if exact is not None:
            return exact["schedule"]
        family = _family(operation, _canonical(parameters))
        if family is None:
            return None
        matches = (
            e
            for e in self._entries.values()
            if e["operation"] == operation
            and e["provider"] == provider
            and e["target"] == target
            and e["device"] == device
            and _family(operation, e["parameters"]) == family
        )
        variable = length_class(operation) == "variable_state"
        closest = min(
            matches,
            key=lambda e: (
                _distance(e["parameters"], parameters, variable_state=variable),
                e["key"],
            ),
            default=None,
        )
        return None if closest is None else _canonical(closest["schedule"])

    def profile(self, requirements, *, provider, target, device=None):
        """Export matching winners as a Tensor schedule profile."""
        from tensor.compiler.search import ScheduleProfile

        device = self.device if device is None else _device_name(device)
        if hasattr(requirements, "items"):
            items = []
            for key, value in requirements.items():
                # Accept Graph.requirements() (key -> (kind, parameters)) as
                # well as an explicit iterable/mapping of operation pairs.
                if (
                    isinstance(value, tuple)
                    and len(value) == 2
                    and isinstance(value[0], str)
                    and isinstance(value[1], dict)
                ):
                    items.append(value)
                else:
                    items.append((key, value))
        else:
            items = requirements
        entries = []
        for operation, parameters in items:
            best = self.best(
                operation,
                parameters,
                provider=provider,
                target=target,
                device=device,
            )
            if best is None:
                continue
            entries.append(
                dict(
                    operation=operation,
                    parameters=best["parameters"],
                    schedule=best["schedule"],
                )
            )
        return ScheduleProfile(
            dict(
                schema="tensor.schedule-profile.v1",
                provider=provider,
                target=target,
                entries=entries,
            )
        )

    def _write(self):
        self.root.mkdir(parents=True, exist_ok=True)
        payload = dict(
            schema=SCHEMA,
            entries=[self._entries[key] for key in sorted(self._entries)],
        )
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(temporary, self.path)
