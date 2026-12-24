"""Validated DFlash2 draft weights with borrowed target embeddings/head."""

from math import prod

from akas.checkpoints.gguf import GGUF, GGUFError
from akas.checkpoints.upload import upload_packed
from akas.models.dflash2.config import DFlash2Config
from akas.quantization.weights.ggml.definition import weight_storage


def logical_shape(shape):
    shape = tuple(shape)
    while len(shape) > 1 and shape[0] == 1:
        shape = shape[1:]
    return shape


def tensor_shapes(config):
    c, f, d = config.width, config.ff, config.head_dim
    kv = config.kv_heads * d
    groups = c // config.conv_group
    result = {
        "fc.weight": (c, config.feature_width),
        "enc.output_norm.weight": (c,),
        "output_norm.weight": (c,),
        "selector_hidden.weight": (config.selector_rank, c),
        "selector_predecessor.weight": (config.vocab, config.selector_rank),
        "selector_successor.weight": (config.vocab, config.selector_rank),
    }
    for layer in range(config.depth):
        prefix = f"blk.{layer}."
        result.update(
            {
                prefix + name: shape
                for name, shape in {
                    "attn_norm.weight": (c,),
                    "attn_q.weight": (c, c),
                    "attn_k.weight": (kv, c),
                    "attn_v.weight": (kv, c),
                    "attn_q_norm.weight": (d,),
                    "attn_k_norm.weight": (d,),
                    "attn_output.weight": (c, c),
                    "ffn_norm.weight": (c,),
                    "ffn_gate.weight": (f, c),
                    "ffn_up.weight": (f, c),
                    "ffn_down.weight": (c, f),
                    "attn_conv_proj.weight": (2 * config.conv_kernel * groups, c),
                    "attn_conv_base": (2, config.conv_kernel, c),
                    "ffn_conv_proj.weight": (2 * config.conv_kernel * groups, c),
                    "ffn_conv_base": (2, config.conv_kernel, c),
                }.items()
            }
        )
    return result


class DFlash2DraftCheckpoint:
    def __init__(self, path, *, target):
        self.target = target
        self.target_checkpoint = getattr(target, "checkpoint", target)
        if not hasattr(self.target_checkpoint, "gguf"):
            raise ValueError("DFlash2 currently pairs with an original GGUF target")
        self.gguf = GGUF(path)
        self.config = DFlash2Config.from_gguf(self.gguf, self.target_checkpoint.config)
        expected = tensor_shapes(self.config)
        if expected.keys() != self.gguf.tensors.keys():
            raise GGUFError("DFlash2 sidecar has missing or unsupported tensors")
        for name, shape in expected.items():
            info = self.gguf.tensors[name]
            if logical_shape(info.shape) != shape:
                raise GGUFError(f"{name}: DFlash2 tensor dimensions differ")
            if (len(shape) == 1 or name.endswith("_base")) and info.type != 0:
                raise GGUFError(
                    f"{name}: DFlash2 requires native floating norm and conv bases"
                )
            if len(shape) > 1 and not name.endswith("_base"):
                try:
                    weight_storage(info.type, shape[-1])
                except ValueError as error:
                    raise GGUFError(
                        f"{name}: invalid draft weight row encoding"
                    ) from error
        names = self.target_checkpoint.gguf.tensors
        head = "output.weight" if "output.weight" in names else "token_embd.weight"
        self.shared = {"embedding": "token_embd.weight", "head": head}
        for name in set(self.shared.values()):
            if logical_shape(names[name].shape) != (
                self.config.vocab,
                self.config.width,
            ):
                raise GGUFError("DFlash2 target embedding/head dimensions differ")
        self.tokenizer = getattr(self.target_checkpoint, "tokenizer", None)

    def graph_weights(self, graph, *, provider):
        return DraftWeights(graph, self, provider=provider)

    def program_upload_options(self, weights, *, model_options):
        ids = tuple(int(i) for i in (model_options.get("draft_vocab_ids") or ()))
        vocab = int(model_options.get("draft_vocab", 0) or 0)
        if vocab:
            if vocab % 32 or len(ids) != vocab:
                raise ValueError("draft vocabulary requires 32-row groups and ids")
            if any(not 0 <= token < self.config.vocab for token in ids):
                raise ValueError("draft vocabulary id is outside the target vocabulary")
        return {"draft_vocab": vocab, "draft_vocab_ids": list(ids)}

    def upload(self, device, draft_vocab=0, draft_vocab_ids=()):
        shared = getattr(self.target, "weights", None)
        if shared is None:
            raise ValueError("DFlash2 execution requires its loaded target executor")
        for name in set(self.shared.values()):
            if name not in shared or shared[name].device is not device:
                raise ValueError(
                    "DFlash2 and target weights require the same device session"
                )
        layouts = {}
        if device.info["provider"] == "hip":
            layouts = {
                name: "planar16"
                for name, info in self.gguf.tensors.items()
                if info.type == 2
                and len(logical_shape(info.shape)) == 2
                and logical_shape(info.shape)[-1] % 256 == 0
                and logical_shape(info.shape)[0] % 16 == 0
            }
        weights = {"draft." + n: b for n, b in upload_packed(device, self.gguf).items()}
        if layouts:
            planar = upload_packed(device, self.gguf, layouts=layouts)
            for name, buffer in planar.items():
                if name in layouts:
                    weights["draft." + name + ".planar16"] = buffer
                else:
                    buffer.release()
        try:
            for name in sorted(set(self.shared.values())):
                source = shared[name]
                # Releasing this descriptor never frees the target allocation.
                weights["target." + name] = source.view(source.shape)
            head = self.shared["head"]
            padded_head = head + ".q6k32"
            if padded_head in shared:
                source = shared[padded_head]
                weights["target." + padded_head] = source.view(source.shape)
            else:
                import numpy as np
                from akas.quantization.host import pack_words

                raw = self.target_checkpoint.gguf.packed(head).reshape(
                    self.config.vocab, self.config.width // 256, 210
                )
                padded = np.zeros(raw.shape[:-1] + (212,), dtype=np.uint8)
                padded[..., :210] = raw
                weights["target." + padded_head] = device.from_numpy(
                    pack_words(
                        padded.reshape(
                            self.config.vocab // 32,
                            32,
                            self.config.width // 256,
                            212,
                        )
                        .transpose(0, 2, 1, 3)
                        .copy()
                    )
                )
            if draft_vocab:
                import numpy as np
                from akas.quantization.host import pack_words

                ids = np.asarray(draft_vocab_ids, dtype=np.int64)
                if ids.shape != (draft_vocab,) or draft_vocab % 32:
                    raise ValueError("invalid compact draft vocabulary")
                raw = self.target_checkpoint.gguf.packed(head).reshape(
                    self.config.vocab, self.config.width // 256, 210
                )[ids]
                padded = np.zeros(raw.shape[:-1] + (212,), dtype=np.uint8)
                padded[..., :210] = raw
                weights["target.draft_head.q6k32"] = device.from_numpy(
                    pack_words(
                        padded.reshape(
                            draft_vocab // 32,
                            32,
                            self.config.width // 256,
                            212,
                        )
                        .transpose(0, 2, 1, 3)
                        .copy()
                    )
                )
                weights["draft_vocab_ids"] = device.from_numpy(ids.astype(np.int32))
            return weights
        except BaseException:
            for buffer in reversed(tuple(weights.values())):
                buffer.release()
            raise


class DraftWeights:
    def __init__(self, graph, checkpoint, *, provider):
        self.checkpoint = checkpoint
        self.provider = provider
        self.head_q6k32 = None
        self.draft_head_key = None
        self.draft_vocab = int(getattr(checkpoint, "draft_vocab", 0) or 0)
        self.infos = {
            **{"draft." + n: info for n, info in checkpoint.gguf.tensors.items()},
            **{
                "target." + n: checkpoint.target_checkpoint.gguf.tensors[n]
                for n in set(checkpoint.shared.values())
            },
        }
        if provider == "hip":
            head = checkpoint.shared["head"]
            key = "target." + head + ".q6k32"
            self.head_q6k32 = key
            self.infos[key] = checkpoint.target_checkpoint.gguf.tensors[head]
            if self.draft_vocab:
                self.draft_head_key = "target.draft_head.q6k32"
                self.infos[self.draft_head_key] = (
                    checkpoint.target_checkpoint.gguf.tensors[head]
                )
            for name, info in tuple(self.infos.items()):
                if (
                    name.startswith("draft.")
                    and info.type == 2
                    and len(logical_shape(info.shape)) == 2
                    and logical_shape(info.shape)[-1] % 256 == 0
                    and logical_shape(info.shape)[0] % 16 == 0
                ):
                    self.infos[name + ".planar16"] = info
        self.buffers = {}
        for name, info in self.infos.items():
            if name == self.head_q6k32:
                count = prod(info.shape) // 256 * 212 // 4
                dtype = "uint32"
            elif name == self.draft_head_key:
                count = self.draft_vocab * (checkpoint.config.width // 256) * 212 // 4
                dtype = "uint32"
            else:
                count, dtype = weight_storage(
                    info.type,
                    prod(info.shape),
                    packed_words=provider in ("webgpu", "hip"),
                )
            self.buffers[name] = graph.buffer(name, (count,), dtype, role="weight")
        if self.draft_vocab:
            self.buffers["draft_vocab_ids"] = graph.buffer(
                "draft_vocab_ids", (self.draft_vocab,), "int32", role="weight"
            )

    def name(self, name):
        if name == "draft_vocab_ids":
            return name
        if name == "head" and self.draft_head_key is not None:
            return self.draft_head_key
        if name == "head" and self.head_q6k32 is not None:
            return self.head_q6k32
        return (
            "target." + self.checkpoint.shared[name]
            if name in self.checkpoint.shared
            else "draft." + name
        )

    def __getitem__(self, name):
        return self.buffers[self.name(name)]

    def parameters(self, name):
        result = dict(ggml=True, type=self.infos[self.name(name)].type)
        if name == "head" and self.head_q6k32 is not None:
            result["q6_interleave"] = 32
        return result

    def matrix(self, name):
        key = self.name(name)
        return [(self.buffers[key], 0, self.infos[key].shape[0])]
