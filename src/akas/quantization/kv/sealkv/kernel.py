"""SealKV K4V4 device codec: RHT, INT4 block means, CPTC-4 trellis coding.

The storage contract lives in ``definition.py``.  This module owns the device
implementations: a randomized Hadamard rotation, a 16-token block sealer with
a two-pass circular Viterbi encoder, and scalar cache reads that reconstruct
values in registers. Dense sink/window values are BF16. Large mixed prefill
can share a layer-local decoded workspace across query tiles.
"""

from akas.kernels.kernel import Tensor, kernel, output
from akas.quantization.kv.sealkv.definition import (
    BLOCK,
    DEPTH,
    MEAN_RECORD,
    SINK,
    WINDOW,
    geometry,
)

# Upstream SealKV L=10 BF16 codebook (SHA-256 508e632a...c341d), kept as bytes
# so the codec is self-contained and compiler-free to import.
CODEBOOK_BF16 = bytes.fromhex(
    "d8c008c0a03e3040183fc8bf603fa4bf903f88bf50c048bfd83f984028c060be1440803d04c0c03ee4bf283f4c407cc09cbf903f7c4050c028bfd83fc0be004080bd14c0203e2840e03ed8bf383f504074c09cbfa43f70bfc83f28bf30c0c0be084080bd10c0603e2c40003fd0bf483facbf803f88bfa43f48bfc83f984030c060be0840000008c0a03eecbf183fc8bf603facbf903f704050c048bfd83f00bf28c060be1040803d2040c03ee4bf283f4c4084c09cbf903f70bfb43f28bfd83fc0be004020be14c0203e28409cc0d8bf383f4c40803f9cbfa43f70bfc83f28bf30c0c0be044080bd10c0603e2c40003fd0bf383facbf803f70405cc048bfc83f00bf30c0a0be0840000008c0a03eecbf183f404084c0acbf903f704050c048bfd83f00bff43f60be18c0803d2040a4c0e4bf183f4c40603f9cbf903f70bfb43f28bf38c0e0be0040c04014c0203e2840e03ee4bf383fbcbf803f9cbf5cc070bfc83f904034c0c0be044080bd10c0603ef4bfe03e4040383facbf803f70405cc048bfc83f18bfec3fa0be1cc000001c40a03ef4bf183f404084c0acbf903f88bfb43f48bfd03f00bff43f60be18c0803d2040a03ee4bf183fbcbf603f9cbf903f70bfb43f8c4038c0e0be004020be14c0203e2040e03ee4bf383fbcbf803f60405cc070bfbc3f28bf34c0c0be044080bd1840203ef4bfe03e40408cc0acbf803f88bfa43f60bfc83f18bfec3fa0be1cc000001840acc0f4bf183f4040603facbf903f88bfac3f48bf40c000bff43f60be18c000002040a03ee4bf183fbcbf603f604068c080bfb43f8c4038c0e0be004020be1040203e04c0e03e34408cc0bcbf803f604060c070bfbc3f28bfe43fc0be20c020be1840203ef4bfe03e4040383facbf803f90bfa43f60bf44c018bfec3fac4020c000001840a03ef4bf183fd0bf603facbf883f88bfac3f884040c000bff43fa0be18c0000004c0a03e3440183fbcbf603f5c4068c080bfb43f38bfd83fe0bef43f20be1040203e04c0e03e34408cc0bcbf703f9cbf9c3f70bfbc3f28bfe43fe0be20c020be1840203ef4bfe03ed0bf383fb4bf803f90bfa43f844044c018bfe43fa0be20c000001840a03ef4bf183fd0bf483f544070c088bfac3f48bf40c018bff43fa0be1040000004c0a03e344094c0c8bf603f5c40903f80bfb43f38bfd03fe0be2cc020be1040c0c004c0e03e3440283fbcbf703f9cbf9c3f70bf4cc038bfe43f9c4020c020be1840203ef4bfe03ed8bf383f504074c090bfa43f84404cc018bfe43fa0be0440000010c0a03e2c40003fd0bf483f544070c088bfac3f60bfd03f18bf2cc0a0be1040000004c0a03e3040183fc8bf603fa4bf903f80bfac3f38bfd03f9c402cc020be1040203e04c0c03ee4bf283fbcbf703f9cbf9c3f74404cc038bfe43fe0be20c020be10c0203e2840e03ed8bf383f504074c090bf9c3f60bfbc3f18bfe43fa0be0440000010c0603e2c4098c0d0bf483facbf883f90bfac3f60bfd03f18bf2cc0a0be1040000008c0a03e3040183fc8bf603fa4bf883f744054c038bfd03fe0be2cc020be1040803d04c0c03ee4bf283f4c407cc0a4bf9c3f74404cc038bfe43fe0be044020be14c0203e28409cc0d8bf383f5040703f90bf9c3f60bfbc3f18bf34c0a0be0440d84010c0603e2c40003fd0bf483fb4bf883f90bf54c060bfd03f94402cc0a0be0840000008c0a03eecbf183f4440483fa4bf883f744054c038bfd03fe0bef43f60be18c0803d2040c03ee4bf283f44407cc0a4bf9c3f80bfbc3f38bf34c0e0be004020be14c0203e2840e03ed8bf283fb4bf703f90bf9c3f60bfbc3f944034c0c0be044080bd10c0603ef4bf003fd8bf483fb4bf883f684054c060bfd03f18bf30c0a0be084000001c40a03eecbf003f444088c0a4bf883f80bfac3f38bfd03f00bff43f60be18c0803d2040a4c0ecbf283f4440703fa4bf9c3f80bfbc3f38bf38c0e0be004020be14c0203e2840c03ed8bf283fb4bf703f684060c060bfbc3f904034c0c0be044080bd10c0603e00c0003f384088c0b4bf883f684054c060bfc83f18bfec3fa0be1cc000001c40603eecbf003f4440483fa4bf883f80bfac3f48bf40c000bff43fb44018c0803d1c40c03eecbf283fc8bf703fa4bf60c080bfb43f8c4038c0e0be004020be14c0803d00c0c03e3840283fb4bf703f684060c070bfbc3f28bfe43fc0be20c080bd1440603e00c0003f384088c0b4bf883f90bfa43f60bfc83f18bfec3fa0be1cc080bd1c40603eecbf003fc8bf483fa4bf883f88bfac3f884040c000bff43f60be1cc0803d1c40c03eecbf283fc8bf703f5c4068c080bfb43f38bf38c0e0be004060be1440803d00c0c03e384090c0b4bf703f60409c3f70bfbc3f28bfe43fc0be28c080bd1440b4c000c0003f3840483fb4bf803f90bfa43f60bf44c018bfec3fa4401cc080bd1c40603eecbf003fc8bf483f544070c088bfac3f884040c000bfec3f60be0840803d08c0c03e304090c0c8bf603f5c4068c080bfb43f38bfd83f00bf28c060be1440803d00c0c03e3840283fbcbf703f9cbf9c3f70bf4cc028bfd83fa44028c080bd1440603e00c0003fd8bf383fb4bf803f90bfa43f844044c028bfec3fc0be1cc080bd08c0603e3040003fd0bf483f544070c088bfac3f48bfc83f00bfec3f60be0840803d08c0c03e304094c0c8bf603fa4bf903f80bfb43f48bfd83f00bf28c060be1440803d00c0c03e3440283fbcbf703f9cbf9c3f7c4050c028bfd83fc0be28c080bd1440603e00c0e03ed8bf383f504074c090bfa43f7c4044c028bfec3fc0be084080bd08c0603e2c4098c0d0bf483f5440883f88bfa43f48bfc83f00bf30c060be0840"
)  # Balanced RHT signs for head dimension 64, seed 0 (SealKV's construction).
SIGNS_LO = 0x37A14553
SIGNS_HI = 0xC935F40F


def _codebook_words():
    import struct

    return struct.unpack("<1024H", CODEBOOK_BF16)


def _cuda_source_base():
    words = ",".join(f"0x{word:04x}" for word in _codebook_words())
    return (
        "#include <cuda_bf16.h>\n"
        "__device__ unsigned short sealkv_codebook[1024] = {" + words + "};\n"
        "__device__ __forceinline__ float sealkv_cb_value(unsigned int state) {\n"
        "  return __uint_as_float(((unsigned int)sealkv_codebook[state & 1023]) << 16);\n"
        "}\n"
        "__device__ __forceinline__ unsigned int sealkv_bf16_bits(float value) {\n"
        "  __nv_bfloat16 v = __float2bfloat16_rn(value);\n"
        "  return (unsigned int)(*reinterpret_cast<unsigned short*>(&v));\n"
        "}\n"
        ""
    )


def _viterbi_source():
    return (
        "__device__ __shared__ float sealkv_cost_buffers[16][2][64];\n"
        "__device__ __forceinline__ float sealkv_viterbi_warp(\n"
        "    const float* __restrict__ scratch, unsigned char* __restrict__ back,\n"
        "    unsigned char* __restrict__ symbols, const float* __restrict__ codebook,\n"
        "    int lane) {\n"
        "  float* costs = &sealkv_cost_buffers[threadIdx.x >> 5][0][0];\n"
        "  float* alt = &sealkv_cost_buffers[threadIdx.x >> 5][1][0];\n"
        "  const unsigned mask = 0xffffffffu;\n"
        "  const int high = lane >> 3;\n"
        "  float cost0, cost1;\n"
        "  int middle = 0;\n"
        "  _Pragma(" + '"' + "unroll 1" + '"' + ")\n"
        "  for (int pass = 0; pass < 2; ++pass) {\n"
        "    costs[lane * 2] = pass == 0 ? 0.0f : (lane * 2 == middle ? 0.0f : 3.4e38f);\n"
        "    costs[lane * 2 + 1] = pass == 0 ? 0.0f : (lane * 2 + 1 == middle ? 0.0f : 3.4e38f);\n"
        "    __syncwarp();\n"
        "    _Pragma(" + '"' + "unroll 1" + '"' + ")\n"
        "    for (int step = 0; step < 64; ++step) {\n"
        "      const float* current = (step & 1) ? alt : costs;\n"
        "      float* following = (step & 1) ? costs : alt;\n"
        "      int column = pass == 0 ? (step < 32 ? 31 - step : 95 - step) : 63 - step;\n"
        "      float value = scratch[column];\n"
        "      float group_best0[4], group_best1[4];\n"
        "      int group_k0[4], group_k1[4];\n"
        "      _Pragma(" + '"' + "unroll" + '"' + ")\n"
        "      for (int group = 0; group < 4; ++group) {\n"
        "        float c0[4], c1[4];\n"
        "        _Pragma(" + '"' + "unroll" + '"' + ")\n"
        "        for (int j = 0; j < 4; ++j) {\n"
        "          int k = group * 4 + j;\n"
        "          int context = (k << 2) | high;\n"
        "          float base = current[context];\n"
        "          float d0 = value - codebook[((lane * 2) & 15) | (context << 4)];\n"
        "          float d1 = value - codebook[((lane * 2 + 1) & 15) | (context << 4)];\n"
        "          c0[j] = base + d0 * d0;\n"
        "          c1[j] = base + d1 * d1;\n"
        "        }\n"
        "        float m01, m23; int i01, i23;\n"
        "        if (c0[1] < c0[0]) { m01 = c0[1]; i01 = 1; } else { m01 = c0[0]; i01 = 0; }\n"
        "        if (c0[3] < c0[2]) { m23 = c0[3]; i23 = 3; } else { m23 = c0[2]; i23 = 2; }\n"
        "        if (m23 < m01) { group_best0[group] = m23; group_k0[group] = group * 4 + i23; }\n"
        "        else { group_best0[group] = m01; group_k0[group] = group * 4 + i01; }\n"
        "        if (c1[1] < c1[0]) { m01 = c1[1]; i01 = 1; } else { m01 = c1[0]; i01 = 0; }\n"
        "        if (c1[3] < c1[2]) { m23 = c1[3]; i23 = 3; } else { m23 = c1[2]; i23 = 2; }\n"
        "        if (m23 < m01) { group_best1[group] = m23; group_k1[group] = group * 4 + i23; }\n"
        "        else { group_best1[group] = m01; group_k1[group] = group * 4 + i01; }\n"
        "      }\n"
        "      float best0, best1; int best_k0, best_k1;\n"
        "      float m01, m23; int i01, i23;\n"
        "      if (group_best0[1] < group_best0[0]) { m01 = group_best0[1]; i01 = group_k0[1]; } else { m01 = group_best0[0]; i01 = group_k0[0]; }\n"
        "      if (group_best0[3] < group_best0[2]) { m23 = group_best0[3]; i23 = group_k0[3]; } else { m23 = group_best0[2]; i23 = group_k0[2]; }\n"
        "      if (m23 < m01) { best0 = m23; best_k0 = i23; } else { best0 = m01; best_k0 = i01; }\n"
        "      if (group_best1[1] < group_best1[0]) { m01 = group_best1[1]; i01 = group_k1[1]; } else { m01 = group_best1[0]; i01 = group_k1[0]; }\n"
        "      if (group_best1[3] < group_best1[2]) { m23 = group_best1[3]; i23 = group_k1[3]; } else { m23 = group_best1[2]; i23 = group_k1[2]; }\n"
        "      if (m23 < m01) { best1 = m23; best_k1 = i23; } else { best1 = m01; best_k1 = i01; }\n"
        "      following[lane * 2] = best0; following[lane * 2 + 1] = best1;\n"
        "      back[step * 32 + lane] = (unsigned char)(best_k0 | (best_k1 << 4));\n"
        "      __syncwarp();\n"
        "    }\n"
        "    cost0 = costs[lane * 2]; cost1 = costs[lane * 2 + 1];\n"
        "    int state;\n"
        "    if (pass == 0) {\n"
        "      float best = cost0;\n"
        "      int terminal = lane * 2;\n"
        "      if (cost1 < best) { best = cost1; terminal = lane * 2 + 1; }\n"
        "      _Pragma(" + '"' + "unroll" + '"' + ")\n"
        "      for (int offset = 16; offset > 0; offset >>= 1) {\n"
        "        float other_best = __shfl_xor_sync(mask, best, offset);\n"
        "        int other_terminal = __shfl_xor_sync(mask, terminal, offset);\n"
        "        if (other_best < best || (other_best == best && other_terminal < terminal)) {\n"
        "          best = other_best; terminal = other_terminal;\n"
        "        }\n"
        "      }\n"
        "      state = terminal;\n"
        "      _Pragma(" + '"' + "unroll 1" + '"' + ")\n"
        "      for (int step = 0; step < 32; ++step) {\n"
        "        int index = 63 - step;\n"
        "        unsigned packed = back[index * 32 + (state >> 1)];\n"
        "        int k = (state & 1) ? (packed >> 4) : (packed & 15);\n"
        "        state = (state >> 4) | (k << 2);\n"
        "      }\n"
        "      middle = state;\n"
        "      __syncwarp();\n"
        "    } else {\n"
        "      state = middle;\n"
        "      _Pragma(" + '"' + "unroll 1" + '"' + ")\n"
        "      for (int step = 0; step < 64; ++step) {\n"
        "        int index = 63 - step;\n"
        "        if (lane == 0) symbols[index] = (unsigned char)(state & 15);\n"
        "        unsigned packed = back[index * 32 + (state >> 1)];\n"
        "        int k = (state & 1) ? (packed >> 4) : (packed & 15);\n"
        "        state = (state >> 4) | (k << 2);\n"
        "      }\n"
        "      __syncwarp();\n"
        "    }\n"
        "  }\n"
        "  return 0.0f;\n"
        "}\n"
    )


def _cuda_source(seal_encoder=False):
    source = _cuda_source_base()
    if seal_encoder:
        source += _viterbi_source()
    return source


def _sign(tx):
    import tilelang.language as T

    lo = (T.uint32(SIGNS_LO) >> T.cast(T.min(tx, 31), "uint32")) & T.uint32(1)
    hi = (T.uint32(SIGNS_HI) >> T.cast(T.max(tx - 32, 0), "uint32")) & T.uint32(1)
    return T.cast(1 - 2 * T.cast(T.if_then_else(tx < 32, lo, hi), "int32"), "float32")


def _bf16_at(buffer, slot, head, offset):
    import tilelang.language as T

    lo = T.cast(buffer[slot, head, offset], "uint32")
    hi = T.cast(buffer[slot, head, offset + 1], "uint32")
    return T.reinterpret("float32", (lo | (hi << 8)) << 16)


def _read_macro(capacity, depth, shared=False):
    import tilelang.language as T

    fields = geometry(capacity, depth)
    sealed = fields["sealed"]
    last_row = max(0, sealed - 1)
    last_block = max(0, sealed // BLOCK - 1)

    @T.macro
    def read(values, metadata, slot, head, position, channel, codebook):
        sink_position = T.min(T.max(position, 0), SINK - 1)
        sink_offset = fields["sink"] + (sink_position * depth + channel) * 2
        sink_value = _bf16_at(metadata, slot, head, sink_offset)

        ring = T.max(position - SINK, 0) % WINDOW
        window_offset = fields["window"] + (ring * depth + channel) * 2
        window_value = _bf16_at(metadata, slot, head, window_offset)

        row = T.min(T.max(position - SINK, 0), last_row)
        block = T.min(row // BLOCK, last_block)
        byte = T.cast(values[slot, head, row, channel // 2], "uint32")
        first = (byte >> T.cast((channel & 1) * 4, "uint32")) & T.uint32(15)
        next_channel = (channel + 1) % depth
        next_byte = T.cast(values[slot, head, row, next_channel // 2], "uint32")
        second = (next_byte >> T.cast((next_channel & 1) * 4, "uint32")) & T.uint32(15)
        third_channel = (channel + 2) % depth
        third_byte = T.cast(values[slot, head, row, third_channel // 2], "uint32")
        third = (third_byte >> T.cast((third_channel & 1) * 4, "uint32")) & T.uint32(15)
        state = first | (second << 4) | ((third & T.uint32(3)) << 8)
        scale = _bf16_at(metadata, slot, head, fields["scales"] + row * 2)
        mean_offset = fields["means"] + block * MEAN_RECORD
        mean_byte = T.cast(metadata[slot, head, mean_offset + channel // 2], "uint32")
        mean_code = (mean_byte >> T.cast((channel & 1) * 4, "uint32")) & T.uint32(15)
        mean_scale = _bf16_at(metadata, slot, head, mean_offset + 64)
        mean = mean_scale * (T.cast(mean_code, "float32") - 8.0)
        if shared:
            sealed_value = codebook[state] * scale + mean
        else:
            sealed_value = (
                T.call_extern("float32", "sealkv_cb_value", state) * scale + mean
            )
        sealed_flag = T.cast(metadata[slot, head, fields["flags"] + block], "int32")
        is_sealed = (position >= SINK) & (position < SINK + sealed) & (sealed_flag != 0)
        return T.if_then_else(
            position < SINK,
            sink_value,
            T.if_then_else(is_sealed, sealed_value, window_value),
        )

    return read


def _seal_metadata_writer(fields):
    import tilelang.language as T

    @T.macro
    def store(
        metadata,
        slot,
        head,
        mean_base,
        block_index,
        lane,
        code0,
        code1,
        mean_bits,
        scale_bits,
        row,
        last,
        end,
        token,
    ):
        if lane == 0:
            metadata[slot, head, fields["scales"] + row * 2] = T.cast(
                scale_bits & 255, "uint8"
            )
            metadata[slot, head, fields["scales"] + row * 2 + 1] = T.cast(
                (scale_bits >> 8) & 255, "uint8"
            )
        if token == 0:
            metadata[slot, head, mean_base + lane] = T.cast(
                code0 | (code1 << 4), "uint8"
            )
            if lane == 0:
                metadata[slot, head, mean_base + 64] = T.cast(mean_bits & 255, "uint8")
                metadata[slot, head, mean_base + 65] = T.cast(
                    (mean_bits >> 8) & 255, "uint8"
                )
                for pad in T.serial(6):
                    metadata[slot, head, mean_base + 66 + pad] = 0
                metadata[slot, head, fields["flags"] + block_index] = 1
                if last:
                    metadata[slot, head, 0] = T.cast(end & 255, "uint8")
                    metadata[slot, head, 1] = T.cast((end >> 8) & 255, "uint8")
                    metadata[slot, head, 2] = T.cast((end >> 16) & 255, "uint8")
                    metadata[slot, head, 3] = T.cast((end >> 24) & 255, "uint8")

    return store


def _read_pair_macro(capacity, depth):
    """Decode two adjacent channels from one packed payload byte pair."""
    import tilelang.language as T

    fields = geometry(capacity, depth)
    sealed = fields["sealed"]
    last_row = max(0, sealed - 1)
    last_block = max(0, sealed // BLOCK - 1)

    @T.macro
    def read_pair(
        values,
        metadata,
        slot,
        head,
        position,
        pair,
        scale,
        mean_scale,
        flag,
        _codebook,
    ):
        row = T.min(T.max(position - SINK, 0), last_row)
        block = T.min(row // BLOCK, last_block)
        next_pair = (pair + 1) % 32
        byte = T.cast(values[slot, head, row, pair], "uint32")
        following = T.cast(values[slot, head, row, next_pair], "uint32")
        even_state = (
            (byte & T.uint32(15))
            | ((byte >> 4) << 4)
            | ((following & T.uint32(3)) << 8)
        )
        odd_state = (
            ((byte >> 4) & T.uint32(15))
            | ((following & T.uint32(15)) << 4)
            | (((following >> 4) & T.uint32(3)) << 8)
        )
        mean_offset = fields["means"] + block * MEAN_RECORD
        mean_byte = T.cast(metadata[slot, head, mean_offset + pair], "uint32")
        is_sealed = (position >= SINK) & (position < SINK + sealed) & (flag != 0)
        sink_position = T.min(T.max(position, 0), SINK - 1)
        sink_even = _bf16_at(
            metadata,
            slot,
            head,
            fields["sink"] + (sink_position * depth + pair * 2) * 2,
        )
        sink_odd = _bf16_at(
            metadata,
            slot,
            head,
            fields["sink"] + (sink_position * depth + pair * 2 + 1) * 2,
        )
        ring = T.max(position - SINK, 0) % WINDOW
        window_even = _bf16_at(
            metadata,
            slot,
            head,
            fields["window"] + (ring * depth + pair * 2) * 2,
        )
        window_odd = _bf16_at(
            metadata,
            slot,
            head,
            fields["window"] + (ring * depth + pair * 2 + 1) * 2,
        )
        even = T.call_extern("float32", "sealkv_cb_value", even_state) * scale + (
            mean_scale * (T.cast(mean_byte & T.uint32(15), "float32") - 8.0)
        )
        odd = T.call_extern("float32", "sealkv_cb_value", odd_state) * scale + (
            mean_scale * (T.cast((mean_byte >> 4) & T.uint32(15), "float32") - 8.0)
        )
        even = T.if_then_else(
            position < SINK,
            sink_even,
            T.if_then_else(is_sealed, even, window_even),
        )
        odd = T.if_then_else(
            position < SINK,
            sink_odd,
            T.if_then_else(is_sealed, odd, window_odd),
        )
        return even, odd

    return read_pair


def _sealed_pair_macro(capacity, depth, dtype="float32"):
    """Decode two channels for a token known to be in the sealed region."""
    import tilelang.language as T

    fields = geometry(capacity, depth)
    last_row = max(0, fields["sealed"] - 1)
    last_block = max(0, fields["sealed"] // BLOCK - 1)

    @T.macro
    def read_sealed(
        values,
        metadata,
        slot,
        head,
        position,
        pair,
        scale,
        mean_scale,
        codebook,
        tile_row,
    ):
        row = T.min(T.max(position - SINK, 0), last_row)
        block = T.min(row // BLOCK, last_block)
        next_pair = (pair + 1) % 32
        byte = T.cast(values[tile_row, pair], "uint32")
        following = T.cast(values[tile_row, next_pair], "uint32")
        even_state = (
            (byte & T.uint32(15))
            | ((byte >> 4) << 4)
            | ((following & T.uint32(3)) << 8)
        )
        odd_state = (
            ((byte >> 4) & T.uint32(15))
            | ((following & T.uint32(15)) << 4)
            | (((following >> 4) & T.uint32(3)) << 8)
        )
        mean_offset = fields["means"] + block * MEAN_RECORD
        mean_byte = T.cast(metadata[slot, head, mean_offset + pair], "uint32")
        even = T.cast(codebook[even_state], dtype) * T.cast(scale, dtype) + (
            T.cast(mean_scale, dtype)
            * (T.cast(mean_byte & T.uint32(15), dtype) - T.cast(8.0, dtype))
        )
        odd = T.cast(codebook[odd_state], dtype) * T.cast(scale, dtype) + (
            T.cast(mean_scale, dtype)
            * (T.cast((mean_byte >> 4) & T.uint32(15), dtype) - T.cast(8.0, dtype))
        )
        return even, odd

    return read_sealed


def _viterbi_encoder():
    import tilelang.language as T

    @T.macro
    def encode(scratch, costs, alt, back, symbols, token, codebook):
        """Two-pass circular Viterbi with all 64 lanes cooperating per token.

        Lane ``tx`` computes trellis states ``2*tx`` and ``2*tx+1`` and packs
        their predecessor nibbles into one history byte, avoiding cross-lane
        read/modify/write races.
        """
        tx = T.get_thread_binding()
        if tx < 64:
            costs[token, tx] = 0.0
        T.sync_threads()
        for step in T.serial(64):
            column = T.if_then_else(step < 32, 31 - step, 95 - step)
            if tx < 32:
                even_k = T.alloc_var("int32")
                odd_k = T.alloc_var("int32")
                even_k = 0
                odd_k = 0
                for half in T.serial(2):
                    new_state = tx * 2 + half
                    symbol = new_state & 15
                    high = new_state >> 4
                    best = T.alloc_var("float32")
                    best_k = T.alloc_var("int32")
                    best = T.float32(3.4e38)
                    best_k = 0
                    for k in T.serial(16):
                        context = (k << 2) | high
                        state = symbol | (context << 4)
                        difference = scratch[token, column] - codebook[state]
                        candidate = costs[token, context] + difference * difference
                        if candidate < best:
                            best = candidate
                            best_k = k
                    alt[token, new_state] = best
                    if half == 0:
                        even_k = best_k
                    else:
                        odd_k = best_k
                back[token, step, tx] = T.cast(even_k | (odd_k << 4), "uint8")
            T.sync_threads()
            if tx < 64:
                costs[token, tx] = alt[token, tx]
            T.sync_threads()
        terminal = T.alloc_var("int32")
        best = T.alloc_var("float32")
        terminal = 0
        best = costs[token, 0]
        for state in T.serial(64):
            if costs[token, state] < best:
                best = costs[token, state]
                terminal = state
        state = T.alloc_var("int32")
        state = terminal
        for step in T.serial(32):
            index = 63 - step
            packed = back[token, index, state // 2]
            k = T.if_then_else(state % 2 == 0, packed & 15, (packed >> 4) & 15)
            state = (state >> 4) | (k << 2)
        middle = T.alloc_var("int32")
        middle = state
        if tx < 64:
            costs[token, tx] = T.if_then_else(tx == middle, 0.0, T.float32(3.4e38))
        T.sync_threads()
        for step in T.serial(64):
            column = 63 - step
            if tx < 32:
                even_k = T.alloc_var("int32")
                odd_k = T.alloc_var("int32")
                even_k = 0
                odd_k = 0
                for half in T.serial(2):
                    new_state = tx * 2 + half
                    symbol = new_state & 15
                    high = new_state >> 4
                    best = T.alloc_var("float32")
                    best_k = T.alloc_var("int32")
                    best = T.float32(3.4e38)
                    best_k = 0
                    for k in T.serial(16):
                        context = (k << 2) | high
                        state = symbol | (context << 4)
                        difference = scratch[token, column] - codebook[state]
                        candidate = costs[token, context] + difference * difference
                        if candidate < best:
                            best = candidate
                            best_k = k
                    alt[token, new_state] = best
                    if half == 0:
                        even_k = best_k
                    else:
                        odd_k = best_k
                back[token, step, tx] = T.cast(even_k | (odd_k << 4), "uint8")
            T.sync_threads()
            if tx < 64:
                costs[token, tx] = alt[token, tx]
            T.sync_threads()
        state = middle
        for step in T.serial(64):
            index = 63 - step
            if tx == 0:
                symbols[token, index] = T.cast(state & 15, "uint8")
            packed = back[token, index, state // 2]
            k = T.if_then_else(state % 2 == 0, packed & 15, (packed >> 4) & 15)
            state = (state >> 4) | (k << 2)
        T.sync_threads()

    return encode


def _viterbi_encoder_warp(unroll=1, half_unroll=1, preload=False, cuda=False):
    """Warp-local two-pass circular Viterbi for one 64-value row."""
    import tilelang.language as T

    @T.macro
    def encode(scratch, costs, alt, back, symbols, codebook, warp):
        lane = T.get_thread_binding() % 32
        cb = T.alloc_local((2, 16), "float32")
        ck = T.alloc_local((16,), "float32")
        if preload:
            for half in T.serial(2) if half_unroll == 1 else T.unroll(half_unroll):
                new_state = lane * 2 + half
                symbol = new_state & 15
                high = new_state >> 4
                for k in T.serial(16) if unroll == 1 else T.unroll(unroll):
                    cb[half, k] = codebook[symbol | (((k << 2) | high) << 4)]
        costs[warp, lane * 2] = 0.0
        costs[warp, lane * 2 + 1] = 0.0
        T.sync_warp()
        for step in T.serial(64):
            column = T.if_then_else(step < 32, 31 - step, 95 - step)
            even_k = T.alloc_var("int32")
            odd_k = T.alloc_var("int32")
            even_k = 0
            odd_k = 0
            value = scratch[warp, column]
            if preload:
                for k in T.serial(16) if unroll == 1 else T.unroll(unroll):
                    ck[k] = costs[warp, (k << 2) | (lane // 8)]
            for half in T.serial(2) if half_unroll == 1 else T.unroll(half_unroll):
                new_state = lane * 2 + half
                symbol = new_state & 15
                high = new_state >> 4
                best = T.alloc_var("float32")
                best_k = T.alloc_var("int32")
                best = T.float32(3.4e38)
                best_k = 0
                for k in T.unroll(16):
                    context = (k << 2) | high
                    state = symbol | (context << 4)
                    if preload:
                        difference = value - cb[half, k]
                        candidate = ck[k] + difference * difference
                    else:
                        difference = value - codebook[state]
                        candidate = costs[warp, context] + difference * difference
                    if candidate < best:
                        best = candidate
                        best_k = k
                alt[warp, new_state] = best
                if half == 0:
                    even_k = best_k
                else:
                    odd_k = best_k
            back[warp, step, lane] = T.cast(even_k | (odd_k << 4), "uint8")
            T.sync_warp()
            costs[warp, lane * 2] = alt[warp, lane * 2]
            costs[warp, lane * 2 + 1] = alt[warp, lane * 2 + 1]
            T.sync_warp()
        terminal = T.alloc_var("int32")
        best = T.alloc_var("float32")
        terminal = 0
        best = costs[warp, 0]
        for state in T.serial(64):
            if costs[warp, state] < best:
                best = costs[warp, state]
                terminal = state
        state = T.alloc_var("int32")
        state = terminal
        for step in T.serial(32):
            index = 63 - step
            packed = back[warp, index, state // 2]
            k = T.if_then_else(state % 2 == 0, packed & 15, (packed >> 4) & 15)
            state = (state >> 4) | (k << 2)
        middle = T.alloc_var("int32")
        middle = state
        costs[warp, lane * 2] = T.if_then_else(
            lane * 2 == middle, 0.0, T.float32(3.4e38)
        )
        costs[warp, lane * 2 + 1] = T.if_then_else(
            lane * 2 + 1 == middle, 0.0, T.float32(3.4e38)
        )
        T.sync_warp()
        for step in T.serial(64):
            column = 63 - step
            even_k = T.alloc_var("int32")
            odd_k = T.alloc_var("int32")
            even_k = 0
            odd_k = 0
            value = scratch[warp, column]
            if preload:
                for k in T.unroll(16):
                    ck[k] = costs[warp, (k << 2) | (lane // 8)]
            for half in T.unroll(2):
                new_state = lane * 2 + half
                symbol = new_state & 15
                high = new_state >> 4
                best = T.alloc_var("float32")
                best_k = T.alloc_var("int32")
                best = T.float32(3.4e38)
                best_k = 0
                for k in T.unroll(16):
                    context = (k << 2) | high
                    state = symbol | (context << 4)
                    if preload:
                        difference = value - cb[half, k]
                        candidate = ck[k] + difference * difference
                    else:
                        difference = value - codebook[state]
                        candidate = costs[warp, context] + difference * difference
                    if candidate < best:
                        best = candidate
                        best_k = k
                alt[warp, new_state] = best
                if half == 0:
                    even_k = best_k
                else:
                    odd_k = best_k
            back[warp, step, lane] = T.cast(even_k | (odd_k << 4), "uint8")
            T.sync_warp()
            costs[warp, lane * 2] = alt[warp, lane * 2]
            costs[warp, lane * 2 + 1] = alt[warp, lane * 2 + 1]
            T.sync_warp()
        state = middle
        for step in T.serial(64):
            index = 63 - step
            if lane == 0:
                symbols[warp, index] = T.cast(state & 15, "uint8")
            packed = back[warp, index, state // 2]
            k = T.if_then_else(state % 2 == 0, packed & 15, (packed >> 4) & 15)
            state = (state >> 4) | (k << 2)
        T.sync_warp()

    @T.macro
    def encode_cuda(scratch, costs, alt, back, symbols, codebook, warp):
        lane = T.get_thread_binding() % 32
        ignored = T.alloc_var("float32")
        ignored = T.call_extern(
            "float32",
            "sealkv_viterbi_warp",
            T.address_of(scratch[warp, 0]),
            T.address_of(back[warp, 0, 0]),
            T.address_of(symbols[warp, 0]),
            T.address_of(codebook[0]),
            lane,
        )

    return encode_cuda if cuda else encode


def _seal_writer(fields):
    import tilelang.language as T

    @T.macro
    def store(
        target,
        scales,
        slot,
        head,
        tx,
        start,
        end,
        block_index,
        mean_base,
        mean_bits,
        scale_bits,
        symbols,
        scratch,
        header,
    ):
        if tx < BLOCK:
            row_index = start - SINK + tx
            bits = scale_bits[tx]
            scales[slot, head, fields["scales"] + row_index * 2] = T.cast(
                bits & 255, "uint8"
            )
            scales[slot, head, fields["scales"] + row_index * 2 + 1] = T.cast(
                (bits >> 8) & 255, "uint8"
            )
            for byte in T.serial(32):
                low = symbols[tx, byte * 2]
                high = symbols[tx, byte * 2 + 1]
                target[slot, head, row_index, byte] = low | (high << 4)
        T.sync_threads()
        if tx == 0:
            for channel in T.serial(64):
                if channel % 2 == 0:
                    scales[slot, head, mean_base + channel // 2] = scratch[channel] | (
                        scratch[channel + 1] << 4
                    )
            scales[slot, head, mean_base + 64] = T.cast(mean_bits & 255, "uint8")
            scales[slot, head, mean_base + 65] = T.cast((mean_bits >> 8) & 255, "uint8")
            for pad in T.serial(6):
                scales[slot, head, mean_base + 66 + pad] = 0
            if header:
                scales[slot, head, 0] = T.cast(end & 255, "uint8")
                scales[slot, head, 1] = T.cast((end >> 8) & 255, "uint8")
                scales[slot, head, 2] = T.cast((end >> 16) & 255, "uint8")
                scales[slot, head, 3] = T.cast((end >> 24) & 255, "uint8")
            scales[slot, head, fields["flags"] + block_index] = 1

    return store


def _cache_write_dense(spec, schedule):
    """Parallel prefill sink/ring writer; whole-chunk sealing is a separate pass."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    chunk = p.get("chunk", 1)
    prerotated = p.get("prerotated", False)
    slots = p.get("slots", p["r"] // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    rows = slots * chunk
    fields = geometry(capacity, depth)
    from akas.quantization.kv.sealkv.definition import FORMAT

    storage = FORMAT.storage((slots, heads, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers

    @kernel
    def compute(
        keys: Tensor((rows, heads * depth), "float32"),
        values: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> tuple[
        Tensor(payload.shape, payload.dtype),
        Tensor(payload.shape, payload.dtype),
        Tensor(metadata.shape, metadata.dtype),
        Tensor(metadata.shape, metadata.dtype),
    ]:
        with T.Kernel(rows * heads, threads=64) as flat:
            row = flat // heads
            head = flat % heads
            slot = row // chunk
            tx = T.get_thread_binding()
            T.import_source(_cuda_source())
            work = T.alloc_shared((64,), "float32")
            if flat == 0:
                # Keep state outputs live without mutating them.  Runtime-bounded
                # indices avoid the mapping-scaled constant-offset pattern that
                # TileLang's storage rewriter mistakes for a wide vector.
                if enabled[0] == -1:
                    work[0] = (
                        T.cast(
                            kc[
                                0,
                                0,
                                0,
                                T.min(T.max(positions[0], 0), 31),
                            ],
                            "float32",
                        )
                        + T.cast(
                            vc[
                                0,
                                0,
                                0,
                                T.min(T.max(positions[0], 0), 31),
                            ],
                            "float32",
                        )
                        + T.cast(
                            ks[
                                0,
                                0,
                                T.min(
                                    T.max(positions[0], 0),
                                    fields["stride"] - 1,
                                ),
                            ],
                            "float32",
                        )
                        + T.cast(
                            vs[
                                0,
                                0,
                                T.min(
                                    T.max(positions[0], 0),
                                    fields["stride"] - 1,
                                ),
                            ],
                            "float32",
                        )
                    )
            position = positions[row]
            if enabled[row] != 0:
                for role in T.serial(2):
                    if role == 0:
                        work[tx] = keys[row, head * depth + tx]
                    else:
                        work[tx] = values[row, head * depth + tx]
                    T.sync_threads()
                    if not prerotated:
                        for stage in range(6):
                            length = 1 << stage
                            mine = work[tx]
                            other = work[tx ^ length]
                            T.sync_threads()
                            if (tx & length) == 0:
                                work[tx] = mine + other
                            else:
                                work[tx] = other - mine
                            T.sync_threads()
                        work[tx] = work[tx] * T.float32(0.125) * _sign(tx)
                        T.sync_threads()
                    if position < SINK:
                        sink_offset = fields["sink"] + (position * depth + tx) * 2
                        sink_bits = T.call_extern(
                            "uint32", "sealkv_bf16_bits", work[tx]
                        )
                        if role == 0:
                            ks[slot, head, sink_offset] = T.cast(
                                sink_bits & 255, "uint8"
                            )
                            ks[slot, head, sink_offset + 1] = T.cast(
                                (sink_bits >> 8) & 255, "uint8"
                            )
                        else:
                            vs[slot, head, sink_offset] = T.cast(
                                sink_bits & 255, "uint8"
                            )
                            vs[slot, head, sink_offset + 1] = T.cast(
                                (sink_bits >> 8) & 255, "uint8"
                            )
                    else:
                        item = row % chunk
                        ring = (position - SINK) % WINDOW
                        ring_offset = fields["window"] + (ring * depth + tx) * 2
                        ring_bits = T.call_extern(
                            "uint32", "sealkv_bf16_bits", work[tx]
                        )
                        ring_low = T.cast(ring_bits & 255, "uint8")
                        ring_high = T.cast((ring_bits >> 8) & 255, "uint8")
                        if (item + WINDOW >= chunk) | (
                            enabled[T.min(row + WINDOW, rows - 1)] == 0
                        ):
                            if role == 0:
                                ks[slot, head, ring_offset] = ring_low
                                ks[slot, head, ring_offset + 1] = ring_high
                            else:
                                vs[slot, head, ring_offset] = ring_low
                                vs[slot, head, ring_offset + 1] = ring_high
                    T.sync_threads()
        return kc, vc, ks, vs

    return compute


def cache_write(spec, schedule):
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    chunk = p.get("chunk", 1)
    if chunk > WINDOW:
        return _cache_write_dense(spec, schedule)
    slots = p.get("slots", p["r"] // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    rows = slots * chunk
    fields = geometry(capacity, depth)
    sealed = fields["sealed"]
    from akas.quantization.kv.sealkv.definition import FORMAT

    storage = FORMAT.storage((slots, heads, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    encode = _viterbi_encoder()
    store = _seal_writer(fields)

    @kernel
    def compute(
        keys: Tensor((rows, heads * depth), "float32"),
        values: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> tuple[
        Tensor(payload.shape, payload.dtype),
        Tensor(payload.shape, payload.dtype),
        Tensor(metadata.shape, metadata.dtype),
        Tensor(metadata.shape, metadata.dtype),
    ]:
        with T.Kernel(slots * heads, threads=64) as flat:
            slot = flat // heads
            head = flat % heads
            tx = T.get_thread_binding()
            T.import_source(_cuda_source())
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.unroll(16):
                codebook[tx * 16 + i] = T.call_extern(
                    "float32", "sealkv_cb_value", tx * 16 + i
                )
            T.sync_threads()
            work = T.alloc_shared((64,), "float32")
            scratch = T.alloc_shared((64,), "float32")
            # Decode sealing is a separate kernel; keep the payload outputs in
            # the ABI even though this path only writes them through the ring.
            if enabled[0] == -1:
                # Keep the outputs live without mutating state or reading a
                # mapping-scaled constant offset.  A runtime-bounded index has
                # unit modular coefficient, so TileLang cannot mistake it for
                # a wide vector access.
                work[0] = T.cast(
                    kc[0, 0, 0, T.min(T.max(positions[0], 0), 31)], "float32"
                ) + T.cast(vc[0, 0, 0, T.min(T.max(positions[0], 0), 31)], "float32")
            block = T.alloc_shared((BLOCK, 64), "float32")
            mean = T.alloc_shared((64,), "float32")
            residual = T.alloc_shared((BLOCK, 64), "float32")
            costs = T.alloc_shared((BLOCK, 64), "float32")
            back = T.alloc_shared((BLOCK, 64, 32), "uint8")
            symbols = T.alloc_shared((BLOCK, 64), "uint8")
            scale_bits = T.alloc_shared((BLOCK,), "uint32")
            mean_codes = T.alloc_shared((64,), "uint8")
            peak = T.alloc_shared((1,), "float32")
            first = positions[slot * chunk]
            if first == 0:
                # A short prefill chunk does not select the seal kernel.  Clear
                # stale flags from the previous slot owner before attention
                # reads the sink/ring state written below.
                total = max(1, sealed // BLOCK)
                for step in T.serial((total + 63) // 64):
                    block_index = tx + step * 64
                    if block_index < total:
                        ks[slot, head, fields["flags"] + block_index] = 0
                        vs[slot, head, fields["flags"] + block_index] = 0
                if tx == 0:
                    for byte in T.serial(4):
                        ks[slot, head, byte] = 0
                        vs[slot, head, byte] = 0
            for item in T.serial(chunk):
                row = slot * chunk + item
                position = positions[row]
                if enabled[row] != 0:
                    # Prefill seals blocks fully inside the chunk in the parallel
                    # seal kernel.  This path owns blocks crossing the chunk start.
                    if (
                        chunk > 1
                        and position >= SINK + WINDOW
                        and position % BLOCK == 0
                    ):
                        end = position - (WINDOW - BLOCK)
                        if end >= SINK + BLOCK and end <= SINK + sealed:
                            start = end - BLOCK
                            crossing = start < first
                            if crossing:
                                block_index = (start - SINK) // BLOCK
                                mean_base = fields["means"] + block_index * MEAN_RECORD
                                for role in T.serial(2):
                                    for token in T.serial(BLOCK):
                                        ring = (start + token - SINK) % WINDOW
                                        for channel in T.serial(64):
                                            if tx == channel:
                                                offset = (
                                                    fields["window"]
                                                    + (ring * depth + channel) * 2
                                                )
                                                if role == 0:
                                                    block[token, channel] = _bf16_at(
                                                        ks, slot, head, offset
                                                    )
                                                else:
                                                    block[token, channel] = _bf16_at(
                                                        vs, slot, head, offset
                                                    )
                                    T.sync_threads()
                                    for channel in T.serial(64):
                                        if tx == channel:
                                            total = T.alloc_var("float32")
                                            total = 0.0
                                            for token in T.serial(BLOCK):
                                                total += block[token, channel]
                                            mean[channel] = total * T.float32(
                                                1.0 / BLOCK
                                            )
                                    T.sync_threads()
                                    if tx == 0:
                                        peak[0] = 0.0
                                        for channel in T.serial(64):
                                            peak[0] = T.max(
                                                peak[0], T.abs(mean[channel])
                                            )
                                    T.sync_threads()
                                    if tx == 0:
                                        peak[0] = peak[0] / T.float32(7.0)
                                    T.sync_threads()
                                    mean_bits = T.call_extern(
                                        "uint32", "sealkv_bf16_bits", peak[0]
                                    )
                                    mean_scale = T.reinterpret(
                                        "float32", mean_bits << 16
                                    )
                                    for channel in T.serial(64):
                                        if tx == channel:
                                            code = T.alloc_var("int32")
                                            if mean_scale == 0:
                                                code = 8
                                            else:
                                                code = (
                                                    T.cast(
                                                        T.round(
                                                            mean[channel] / mean_scale
                                                        ),
                                                        "int32",
                                                    )
                                                    + 8
                                                )
                                            code = T.max(0, T.min(15, code))
                                            mean[channel] = mean_scale * T.cast(
                                                code - 8, "float32"
                                            )
                                            mean_codes[channel] = T.cast(code, "uint8")
                                    T.sync_threads()
                                    for token in T.serial(BLOCK):
                                        if tx == token:
                                            total = T.alloc_var("float32")
                                            total = 0.0
                                            for channel in T.serial(64):
                                                value = (
                                                    block[token, channel]
                                                    - mean[channel]
                                                )
                                                residual[token, channel] = value
                                                total += value * value
                                            std = T.max(
                                                T.sqrt(total * T.float32(1.0 / 64.0)),
                                                T.float32(1e-12),
                                            )
                                            scale = std * T.float32(0.5)
                                            scale_bits[token] = T.call_extern(
                                                "uint32", "sealkv_bf16_bits", scale
                                            )
                                            for channel in T.serial(64):
                                                residual[token, channel] = residual[
                                                    token, channel
                                                ] * (T.float32(2.0) / std)
                                    T.sync_threads()
                                    for token in T.serial(BLOCK):
                                        encode(
                                            residual,
                                            costs,
                                            block,
                                            back,
                                            symbols,
                                            token,
                                            codebook,
                                        )
                                    T.sync_threads()
                                    if role == 0:
                                        store(
                                            kc,
                                            ks,
                                            slot,
                                            head,
                                            tx,
                                            start,
                                            end,
                                            block_index,
                                            mean_base,
                                            mean_bits,
                                            scale_bits,
                                            symbols,
                                            mean_codes,
                                            True,
                                        )
                                    else:
                                        store(
                                            vc,
                                            vs,
                                            slot,
                                            head,
                                            tx,
                                            start,
                                            end,
                                            block_index,
                                            mean_base,
                                            mean_bits,
                                            scale_bits,
                                            symbols,
                                            mean_codes,
                                            True,
                                        )
                                T.sync_threads()
                    # Rotate K and V into the dense sink/ring regions.
                    for role in T.serial(2):
                        for channel in T.serial(64):
                            if tx == channel:
                                if role == 0:
                                    work[channel] = keys[row, head * depth + channel]
                                else:
                                    work[channel] = values[row, head * depth + channel]
                        T.sync_threads()
                        for stage in range(6):
                            length = 1 << stage
                            mine = work[tx]
                            other = work[tx ^ length]
                            T.sync_threads()
                            if (tx & length) == 0:
                                work[tx] = mine + other
                            else:
                                work[tx] = other - mine
                            T.sync_threads()
                        work[tx] = work[tx] * T.float32(0.125) * _sign(tx)
                        T.sync_threads()
                        for channel in T.serial(64):
                            if tx == channel:
                                value = work[channel]
                                ring = (position - SINK) % WINDOW
                                offset = T.if_then_else(
                                    position < SINK,
                                    fields["sink"] + (position * depth + channel) * 2,
                                    fields["window"] + (ring * depth + channel) * 2,
                                )
                                bits = T.call_extern(
                                    "uint32", "sealkv_bf16_bits", value
                                )
                                if role == 0:
                                    ks[slot, head, offset] = T.cast(bits & 255, "uint8")
                                    ks[slot, head, offset + 1] = T.cast(
                                        (bits >> 8) & 255, "uint8"
                                    )
                                else:
                                    vs[slot, head, offset] = T.cast(bits & 255, "uint8")
                                    vs[slot, head, offset + 1] = T.cast(
                                        (bits >> 8) & 255, "uint8"
                                    )
                        T.sync_threads()
        return kc, vc, ks, vs

    return compute


def seal(spec, schedule):
    """Warp-parallel whole-chunk sealer for prefill blocks."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    chunk = p.get("chunk", 1)
    prerotated = p.get("prerotated", False)
    slots = p.get("slots", p["r"] // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    rows = slots * chunk
    triggers = max(1, (chunk + BLOCK - 1) // BLOCK)
    warps = p.get("seal_warps", 4)
    if warps not in (4, 8, 16) or 32 % warps:
        raise ValueError("seal warp groups must divide 32 token/role lanes")
    blocks_per_trigger = 32 // warps
    fields = geometry(capacity, depth)
    sealed = fields["sealed"]
    from akas.quantization.kv.sealkv.definition import FORMAT

    storage = FORMAT.storage((slots, heads, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    encode = _viterbi_encoder_warp(
        p.get("seal_k_unroll", 1),
        p.get("seal_half_unroll", 1),
        p.get("seal_preload", False),
        p.get("seal_cuda", True),
    )
    write_metadata = _seal_metadata_writer(fields)

    @kernel
    def compute(
        keys: Tensor((rows, heads * depth), "float32"),
        values: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> tuple[
        Tensor(payload.shape, payload.dtype),
        Tensor(payload.shape, payload.dtype),
        Tensor(metadata.shape, metadata.dtype),
        Tensor(metadata.shape, metadata.dtype),
    ]:
        with T.Kernel(
            slots * heads * triggers * blocks_per_trigger, threads=warps * 32
        ) as flat:
            T.annotate_min_blocks_per_sm(p.get("seal_min_blocks", 1))
            slot = flat // (heads * triggers * blocks_per_trigger)
            head = (flat // (triggers * blocks_per_trigger)) % heads
            block_in = flat % (triggers * blocks_per_trigger)
            tx = T.get_thread_binding()
            warp = tx // 32
            lane = tx % 32
            row_in_group = block_in * warps + warp
            trigger = row_in_group // 32
            token = (row_in_group // 2) % BLOCK
            role = row_in_group % 2
            channel0 = lane * 2
            channel1 = channel0 + 1
            T.import_source(_cuda_source(seal_encoder=True))
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.Parallel(1024):
                codebook[i] = T.call_extern("float32", "sealkv_cb_value", i)
            scratch = T.alloc_shared((warps, 64), "float32")
            costs = T.alloc_shared((warps, 64), "float32")
            alt = T.alloc_shared((warps, 64), "float32")
            back = T.alloc_shared((warps, 64, 32), "uint8")
            symbols = T.alloc_shared((warps, 64), "uint8")
            T.sync_threads()
            # Keep the dense inputs in the ABI for decode-only sealing, where
            # the crossing branch makes their ordinary use unreachable.
            if enabled[0] == -1:
                scratch[0, 0] = keys[0, 0] + values[0, 0]
            first = positions[slot * chunk]
            # SealKV metadata is cleared by the executor's ordered per-slot
            # reset before prefill.  Clearing flags/header here would race
            # other blocks writing the same metadata in this kernel.
            first_trigger = first + (BLOCK - first % BLOCK) % BLOCK
            position = first_trigger + trigger * BLOCK
            item = position - first
            if (
                item < chunk
                and position >= SINK + WINDOW
                and position % BLOCK == 0
                and enabled[slot * chunk + item] != 0
            ):
                end = position - (WINDOW - BLOCK)
                if end >= SINK + BLOCK and end <= SINK + sealed:
                    start = end - BLOCK
                    crossing = start < first
                    inside = start >= first and start + BLOCK <= first + chunk
                    if crossing or inside:
                        block_index = (start - SINK) // BLOCK
                        mean_base = fields["means"] + block_index * MEAN_RECORD
                        last = position + BLOCK >= first + chunk
                        mean0 = T.alloc_var("float32")
                        mean1 = T.alloc_var("float32")
                        my0 = T.alloc_var("float32")
                        my1 = T.alloc_var("float32")
                        mean0 = 0.0
                        mean1 = 0.0
                        my0 = 0.0
                        my1 = 0.0
                        for index in T.serial(BLOCK):
                            a0 = T.alloc_var("float32")
                            a1 = T.alloc_var("float32")
                            if crossing and start + index < first:
                                ring = (start + index - SINK) % WINDOW
                                offset0 = (
                                    fields["window"] + (ring * depth + channel0) * 2
                                )
                                offset1 = (
                                    fields["window"] + (ring * depth + channel1) * 2
                                )
                                if role == 0:
                                    a0 = _bf16_at(ks, slot, head, offset0)
                                    a1 = _bf16_at(ks, slot, head, offset1)
                                else:
                                    a0 = _bf16_at(vs, slot, head, offset0)
                                    a1 = _bf16_at(vs, slot, head, offset1)
                            else:
                                row = slot * chunk + start - first + index
                                if role == 0:
                                    a0 = keys[row, head * depth + channel0]
                                    a1 = keys[row, head * depth + channel1]
                                else:
                                    a0 = values[row, head * depth + channel0]
                                    a1 = values[row, head * depth + channel1]
                                if not prerotated:
                                    for stage in range(6):
                                        length = 1 << stage
                                        if length == 1:
                                            a0, a1 = a0 + a1, a0 - a1
                                        else:
                                            other0 = T.shfl_xor(a0, length // 2)
                                            other1 = T.shfl_xor(a1, length // 2)
                                            if (channel0 & length) == 0:
                                                a0, a1 = a0 + other0, a1 + other1
                                            else:
                                                a0, a1 = other0 - a0, other1 - a1
                                    a0 = a0 * T.float32(0.125) * _sign(channel0)
                                    a1 = a1 * T.float32(0.125) * _sign(channel1)
                                # Seal the same BF16 values that the dense ring
                                # stores, so a block is identical whether it is
                                # encoded inside a chunk or from a crossing ring.
                                a0 = T.reinterpret(
                                    "float32",
                                    T.call_extern("uint32", "sealkv_bf16_bits", a0)
                                    << 16,
                                )
                                a1 = T.reinterpret(
                                    "float32",
                                    T.call_extern("uint32", "sealkv_bf16_bits", a1)
                                    << 16,
                                )
                            mean0 += a0
                            mean1 += a1
                            if index == token:
                                my0 = a0
                                my1 = a1
                        mean0 = mean0 * T.float32(1.0 / BLOCK)
                        mean1 = mean1 * T.float32(1.0 / BLOCK)
                        peak = T.max(T.abs(mean0), T.abs(mean1))
                        peak = T.max(peak, T.shfl_xor(peak, 16))
                        peak = T.max(peak, T.shfl_xor(peak, 8))
                        peak = T.max(peak, T.shfl_xor(peak, 4))
                        peak = T.max(peak, T.shfl_xor(peak, 2))
                        peak = T.max(peak, T.shfl_xor(peak, 1))
                        mean_bits = T.call_extern(
                            "uint32", "sealkv_bf16_bits", peak / T.float32(7.0)
                        )
                        mean_scale = T.reinterpret("float32", mean_bits << 16)
                        code0 = T.alloc_var("int32")
                        code1 = T.alloc_var("int32")
                        code0 = 8
                        code1 = 8
                        if mean_scale != 0:
                            code0 = T.cast(T.round(mean0 / mean_scale), "int32") + 8
                            code1 = T.cast(T.round(mean1 / mean_scale), "int32") + 8
                        code0 = T.max(0, T.min(15, code0))
                        code1 = T.max(0, T.min(15, code1))
                        residual0 = my0 - mean_scale * T.cast(code0 - 8, "float32")
                        residual1 = my1 - mean_scale * T.cast(code1 - 8, "float32")
                        total = residual0 * residual0 + residual1 * residual1
                        total += T.shfl_xor(total, 16)
                        total += T.shfl_xor(total, 8)
                        total += T.shfl_xor(total, 4)
                        total += T.shfl_xor(total, 2)
                        total += T.shfl_xor(total, 1)
                        std = T.max(
                            T.sqrt(total * T.float32(1.0 / 64.0)),
                            T.float32(1e-12),
                        )
                        scale_bits = T.call_extern(
                            "uint32", "sealkv_bf16_bits", std * T.float32(0.5)
                        )
                        scratch[warp, channel0] = residual0 * (T.float32(2.0) / std)
                        scratch[warp, channel1] = residual1 * (T.float32(2.0) / std)
                        T.sync_warp()
                        encode(
                            scratch,
                            costs,
                            alt,
                            back,
                            symbols,
                            codebook,
                            warp,
                        )
                        row = start - SINK + token
                        if role == 0:
                            kc[slot, head, row, lane] = symbols[warp, channel0] | (
                                symbols[warp, channel1] << 4
                            )
                        else:
                            vc[slot, head, row, lane] = symbols[warp, channel0] | (
                                symbols[warp, channel1] << 4
                            )
                        if role == 0:
                            write_metadata(
                                ks,
                                slot,
                                head,
                                mean_base,
                                block_index,
                                lane,
                                code0,
                                code1,
                                mean_bits,
                                scale_bits,
                                row,
                                last,
                                end,
                                token,
                            )
                        else:
                            write_metadata(
                                vs,
                                slot,
                                head,
                                mean_base,
                                block_index,
                                lane,
                                code0,
                                code1,
                                mean_bits,
                                scale_bits,
                                row,
                                last,
                                end,
                                token,
                            )
        return kc, vc, ks, vs

    return compute


def _prefill_tile_loader(capacity, depth, bk):
    """Stage dense/sealed cache tiles for tensor-core prefill attention."""
    import tilelang.language as T

    fields = geometry(capacity, depth)
    read_pair = _read_pair_macro(capacity, depth)
    read_sealed = _sealed_pair_macro(capacity, depth)

    @T.macro
    def load_sink(metadata, slot, head, start, length, key):
        for row, channel in T.Parallel(bk, depth):
            position = start + row
            if position < length:
                key[row, channel] = _bf16_at(
                    metadata,
                    slot,
                    head,
                    fields["sink"] + (position * depth + channel) * 2,
                )
            else:
                key[row, channel] = 0
        T.sync_threads()

    @T.macro
    def load_window(metadata, slot, head, start, length, key):
        for row, channel in T.Parallel(bk, depth):
            position = start + row
            if position < length:
                ring = (position - SINK) % WINDOW
                key[row, channel] = _bf16_at(
                    metadata,
                    slot,
                    head,
                    fields["window"] + (ring * depth + channel) * 2,
                )
            else:
                key[row, channel] = 0
        T.sync_threads()

    @T.macro
    def preload(metadata, slot, head, start, scale, mean_scale, flag):
        for row in T.Parallel(bk):
            position = start + row
            sealed_row = T.min(T.max(position - SINK, 0), fields["sealed"] - 1)
            block = T.min(sealed_row // BLOCK, T.max(0, fields["sealed"] // BLOCK - 1))
            scale[row] = _bf16_at(
                metadata, slot, head, fields["scales"] + sealed_row * 2
            )
            mean_scale[row] = _bf16_at(
                metadata,
                slot,
                head,
                fields["means"] + block * MEAN_RECORD + 64,
            )
            flag[row] = metadata[slot, head, fields["flags"] + block]
        T.sync_threads()

    @T.macro
    def load_mixed(
        values, metadata, slot, head, start, length, key, scale, mean_scale, flag
    ):
        preload(metadata, slot, head, start, scale, mean_scale, flag)
        for row, pair in T.Parallel(bk, 32):
            position = start + row
            even, odd = read_pair(
                values,
                metadata,
                slot,
                head,
                position,
                pair,
                scale[row],
                mean_scale[row],
                flag[row],
                0,
            )
            key[row, pair * 2] = T.if_then_else(position < length, even, 0)
            key[row, pair * 2 + 1] = T.if_then_else(position < length, odd, 0)
        T.sync_threads()

    @T.macro
    def load_sealed(
        values,
        metadata,
        slot,
        head,
        start,
        length,
        key,
        scale,
        mean_scale,
        flag,
        payload_tile,
        codebook,
    ):
        preload(metadata, slot, head, start, scale, mean_scale, flag)
        if flag[0] == 0:
            for row, pair in T.Parallel(bk, 32):
                position = start + row
                if position < length:
                    ring = (position - SINK) % WINDOW
                    key[row, pair * 2] = _bf16_at(
                        metadata,
                        slot,
                        head,
                        fields["window"] + (ring * depth + pair * 2) * 2,
                    )
                    key[row, pair * 2 + 1] = _bf16_at(
                        metadata,
                        slot,
                        head,
                        fields["window"] + (ring * depth + pair * 2 + 1) * 2,
                    )
                else:
                    key[row, pair * 2] = 0
                    key[row, pair * 2 + 1] = 0
        else:
            T.copy(values[slot, head, start - SINK, 0], payload_tile)
            T.sync_threads()
            if flag[bk - 1] != 0:
                for row, pair in T.Parallel(bk, 32):
                    position = start + row
                    if position < length:
                        even, odd = read_sealed(
                            payload_tile,
                            metadata,
                            slot,
                            head,
                            position,
                            pair,
                            scale[row],
                            mean_scale[row],
                            codebook,
                            row,
                        )
                        key[row, pair * 2] = even
                        key[row, pair * 2 + 1] = odd
                    else:
                        key[row, pair * 2] = 0
                        key[row, pair * 2 + 1] = 0
            else:
                for row, pair in T.Parallel(bk, 32):
                    position = start + row
                    if position < length:
                        if flag[row] != 0:
                            even, odd = read_sealed(
                                payload_tile,
                                metadata,
                                slot,
                                head,
                                position,
                                pair,
                                scale[row],
                                mean_scale[row],
                                codebook,
                                row,
                            )
                            key[row, pair * 2] = even
                            key[row, pair * 2 + 1] = odd
                        else:
                            ring = (position - SINK) % WINDOW
                            key[row, pair * 2] = _bf16_at(
                                metadata,
                                slot,
                                head,
                                fields["window"] + (ring * depth + pair * 2) * 2,
                            )
                            key[row, pair * 2 + 1] = _bf16_at(
                                metadata,
                                slot,
                                head,
                                fields["window"] + (ring * depth + pair * 2 + 1) * 2,
                            )
                    else:
                        key[row, pair * 2] = 0
                        key[row, pair * 2 + 1] = 0
        T.sync_threads()

    @T.macro
    def load(
        values,
        metadata,
        slot,
        head,
        start,
        length,
        key,
        scale,
        mean_scale,
        flag,
        payload_tile,
        codebook,
    ):
        if start + bk <= SINK:
            load_sink(metadata, slot, head, start, length, key)
        else:
            if start >= SINK + fields["sealed"]:
                load_window(metadata, slot, head, start, length, key)
            else:
                if start >= SINK and start + bk <= SINK + fields["sealed"]:
                    load_sealed(
                        values,
                        metadata,
                        slot,
                        head,
                        start,
                        length,
                        key,
                        scale,
                        mean_scale,
                        flag,
                        payload_tile,
                        codebook,
                    )
                else:
                    load_mixed(
                        values,
                        metadata,
                        slot,
                        head,
                        start,
                        length,
                        key,
                        scale,
                        mean_scale,
                        flag,
                    )

    return load


def attention(spec, schedule):
    """Grouped-query tensor-core prefill over the SealKV cache."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    slots = rows // chunk
    group = heads // kh
    qt = p.get("query_rows", 16)
    qm = qt * group
    bk = p.get("key_rows", 64)
    threads = p.get("threads", 128)
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported SealKV grouped prefill geometry")
    storage = __import__(
        "akas.quantization.kv.sealkv.definition", fromlist=["FORMAT"]
    ).FORMAT.storage((slots, kh, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    load_tile = _prefill_tile_loader(capacity, depth, bk)

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * depth, "float32"):
        out = output(rows * heads * depth, "float32", position=5)
        with T.Kernel(T.ceildiv(chunk, qt), kh, slots, threads=threads) as (
            qblock,
            kv_head,
            slot,
        ):
            T.import_source(_cuda_source())
            query = T.alloc_shared((qm, depth), "float16")
            key = T.alloc_shared((bk, depth), "float16")
            value = T.alloc_shared((bk, depth), "float16")
            prob = T.alloc_shared((qm, bk), "float16")
            scores = T.alloc_fragment((qm, bk), "float32")
            result = T.alloc_fragment((qm, depth), "float32")
            maximum = T.alloc_fragment((qm,), "float32")
            previous = T.alloc_fragment((qm,), "float32")
            factor = T.alloc_fragment((qm,), "float32")
            normalizer = T.alloc_fragment((qm,), "float32")
            total = T.alloc_fragment((qm,), "float32")
            scale = T.alloc_shared((bk,), "float32")
            mean_scale = T.alloc_shared((bk,), "float32")
            flag = T.alloc_shared((bk,), "int32")
            payload_tile = T.alloc_shared((bk, depth // 2), "uint8")
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.Parallel(1024):
                codebook[i] = T.call_extern("float32", "sealkv_cb_value", i)
            T.sync_threads()
            for i, j in T.Parallel(qm, depth):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            limits = T.alloc_fragment((qm,), "int32")
            live = T.alloc_fragment((1,), "int32")
            for i in T.Parallel(qm):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits, live, dim=0)
            tile_count = T.ceildiv(live[0], bk)
            for tile in T.serial(tile_count):
                start = tile * bk
                load_tile(
                    kc,
                    ks,
                    slot,
                    kv_head,
                    start,
                    live[0],
                    key,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                load_tile(
                    vc,
                    vs,
                    slot,
                    kv_head,
                    start,
                    live[0],
                    value,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(qm, bk):
                    token = qblock * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[i] = T.exp(previous[i] - maximum[i])
                for i, j in T.Parallel(qm, bk):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(qm):
                    normalizer[i] = normalizer[i] * factor[i] + total[i]
                for i, j in T.Parallel(qm, depth):
                    result[i, j] *= factor[i]
                T.copy(scores, prob)
                T.gemm(prob, value, result)
            for i, j in T.Parallel(qm, depth):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[i, j] / normalizer[i], 0
                        )
                    )
        return out

    return compute


def attention_dense(spec, schedule):
    """Grouped-query tensor-core prefill over dense K/V matrices."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth = p["r"], p["h"], p["kh"], p["d"]
    chunk = p.get("chunk", 1)
    slots = rows // chunk
    group = heads // kh
    qt = p.get("query_rows", 16)
    qm = qt * group
    bk = p.get("key_rows", 64)
    threads = p.get("threads", 128)
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported dense grouped prefill geometry")

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        keys: Tensor((rows, kh * depth), "float32"),
        values: Tensor((rows, kh * depth), "float32"),
        unused0: Tensor((rows,), "int32"),
        unused1: Tensor((rows,), "int32"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * depth, "float32"):
        out = output(rows * heads * depth, "float32", position=5)
        with T.Kernel(T.ceildiv(chunk, qt), kh, slots, threads=threads) as (
            qblock,
            kv_head,
            slot,
        ):
            if enabled[0] == -1:
                out[0] = T.cast(unused0[0] + unused1[0], "float32")
            query = T.alloc_shared((qm, depth), "float16")
            key = T.alloc_shared((bk, depth), "float16")
            value = T.alloc_shared((bk, depth), "float16")
            prob = T.alloc_shared((qm, bk), "float16")
            scores = T.alloc_fragment((qm, bk), "float32")
            result = T.alloc_fragment((qm, depth), "float32")
            maximum = T.alloc_fragment((qm,), "float32")
            previous = T.alloc_fragment((qm,), "float32")
            factor = T.alloc_fragment((qm,), "float32")
            normalizer = T.alloc_fragment((qm,), "float32")
            total = T.alloc_fragment((qm,), "float32")
            limits = T.alloc_fragment((qm,), "int32")
            live = T.alloc_fragment((1,), "int32")
            for i, j in T.Parallel(qm, depth):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.sync_threads()
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            for i in T.Parallel(qm):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits, live, dim=0)
            tile_count = T.ceildiv(live[0], bk)
            for tile in T.serial(tile_count):
                start = tile * bk
                for i, j in T.Parallel(bk, depth):
                    token = start + i
                    row = slot * chunk + T.min(token, chunk - 1)
                    valid = token < live[0]
                    key[i, j] = T.if_then_else(valid, keys[row, kv_head * depth + j], 0)
                    value[i, j] = T.if_then_else(
                        valid, values[row, kv_head * depth + j], 0
                    )
                T.sync_threads()
                T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(qm, bk):
                    token = qblock * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[i] = T.exp(previous[i] - maximum[i])
                for i, j in T.Parallel(qm, bk):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(qm):
                    normalizer[i] = normalizer[i] * factor[i] + total[i]
                for i, j in T.Parallel(qm, depth):
                    result[i, j] *= factor[i]
                T.copy(scores, prob)
                T.gemm(prob, value, result)
            for i, j in T.Parallel(qm, depth):
                token = qblock * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[i, j] / normalizer[i], 0
                        )
                    )
        return out

    return compute


def attention_blocked(spec, schedule):
    """Prefill two query blocks per KV tile to halve cache dequantization."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    slots = rows // chunk
    group = heads // kh
    qt = p.get("query_rows", 16)
    qm = qt * group
    bk = p.get("key_rows", 64)
    threads = p.get("threads", 128)
    blocks = 2
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported SealKV grouped prefill geometry")
    storage = __import__(
        "akas.quantization.kv.sealkv.definition", fromlist=["FORMAT"]
    ).FORMAT.storage((slots, kh, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    load_tile = _prefill_tile_loader(capacity, depth, bk)

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * depth, "float32"):
        out = output(rows * heads * depth, "float32", position=5)
        with T.Kernel(
            T.ceildiv(T.ceildiv(chunk, qt), blocks), kh, slots, threads=threads
        ) as (qgroup, kv_head, slot):
            T.import_source(_cuda_source())
            query = [
                T.alloc_shared((qm, depth), "float16"),
                T.alloc_shared((qm, depth), "float16"),
            ]
            key = T.alloc_shared((bk, depth), "float16")
            value = T.alloc_shared((bk, depth), "float16")
            prob = [
                T.alloc_shared((qm, bk), "float16"),
                T.alloc_shared((qm, bk), "float16"),
            ]
            scores = [
                T.alloc_fragment((qm, bk), "float32"),
                T.alloc_fragment((qm, bk), "float32"),
            ]
            result = [
                T.alloc_fragment((qm, depth), "float32"),
                T.alloc_fragment((qm, depth), "float32"),
            ]
            maximum = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            previous = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            factor = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            normalizer = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            total = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            limits = [
                T.alloc_fragment((qm,), "int32"),
                T.alloc_fragment((qm,), "int32"),
            ]
            live = [
                T.alloc_fragment((1,), "int32"),
                T.alloc_fragment((1,), "int32"),
            ]
            scale = T.alloc_shared((bk,), "float32")
            mean_scale = T.alloc_shared((bk,), "float32")
            flag = T.alloc_shared((bk,), "int32")
            payload_tile = T.alloc_shared((bk, depth // 2), "uint8")
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.Parallel(1024):
                codebook[i] = T.call_extern("float32", "sealkv_cb_value", i)
            T.sync_threads()

            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[0][i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.clear(result[0])
            T.clear(normalizer[0])
            T.fill(maximum[0], -T.infinity("float32"))
            for i in T.Parallel(qm):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[0][i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits[0], live[0], dim=0)
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[1][i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.clear(result[1])
            T.clear(normalizer[1])
            T.fill(maximum[1], -T.infinity("float32"))
            for i in T.Parallel(qm):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[1][i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits[1], live[1], dim=0)
            tile_count = T.ceildiv(T.max(live[0][0], live[1][0]), bk)
            for tile in T.serial(tile_count):
                start = tile * bk
                load_tile(
                    kc,
                    ks,
                    slot,
                    kv_head,
                    start,
                    T.max(live[0][0], live[1][0]),
                    key,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                load_tile(
                    vc,
                    vs,
                    slot,
                    kv_head,
                    start,
                    T.max(live[0][0], live[1][0]),
                    value,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                T.gemm(query[0], key, scores[0], transpose_B=True, clear_accum=True)
                T.copy(maximum[0], previous[0])
                for i, j in T.Parallel(qm, bk):
                    token = (qgroup * blocks + 0) * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[0][i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[0][i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores[0], maximum[0], dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[0][i] = T.exp(previous[0][i] - maximum[0][i])
                for i, j in T.Parallel(qm, bk):
                    scores[0][i, j] = T.exp(scores[0][i, j] - maximum[0][i])
                T.reduce_sum(scores[0], total[0], dim=1)
                for i in T.Parallel(qm):
                    normalizer[0][i] = normalizer[0][i] * factor[0][i] + total[0][i]
                for i, j in T.Parallel(qm, depth):
                    result[0][i, j] *= factor[0][i]
                T.copy(scores[0], prob[0])
                T.gemm(prob[0], value, result[0])
                T.gemm(query[1], key, scores[1], transpose_B=True, clear_accum=True)
                T.copy(maximum[1], previous[1])
                for i, j in T.Parallel(qm, bk):
                    token = (qgroup * blocks + 1) * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[1][i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[1][i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores[1], maximum[1], dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[1][i] = T.exp(previous[1][i] - maximum[1][i])
                for i, j in T.Parallel(qm, bk):
                    scores[1][i, j] = T.exp(scores[1][i, j] - maximum[1][i])
                T.reduce_sum(scores[1], total[1], dim=1)
                for i in T.Parallel(qm):
                    normalizer[1][i] = normalizer[1][i] * factor[1][i] + total[1][i]
                for i, j in T.Parallel(qm, depth):
                    result[1][i, j] *= factor[1][i]
                T.copy(scores[1], prob[1])
                T.gemm(prob[1], value, result[1])
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[0][i, j] / normalizer[0][i], 0
                        )
                    )
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[1][i, j] / normalizer[1][i], 0
                        )
                    )
        return out

    return compute


def stage(spec, schedule):
    """Decode each historical row once, appending rotated dense current rows."""
    import tilelang.language as T
    from akas.quantization.kv.sealkv.definition import FORMAT

    p = {**spec.parameters, **schedule}
    r, chunk, kh, cap, d = (p[n] for n in ("r", "chunk", "kh", "capacity", "d"))
    slots = r // chunk
    shape = (slots, kh, cap, d)
    payload, metadata = FORMAT.storage(shape, provider="cuda").buffers
    tile = p.get("stage_rows", 32)
    if cap % 512 or tile not in (16, 32, 64):
        raise ValueError("mixed staging requires aligned capacity and whole blocks")
    read = _read_macro(cap, d, shared=True)

    @kernel
    def compute(
        dense: Tensor((r, kh * d), "float32"),
        cache: Tensor(payload.shape, payload.dtype),
        scales: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(shape, "float16"):
        out = output(shape, "float16")
        with T.Kernel(cap // tile, kh, slots, threads=128) as (bx, head, slot):
            T.import_source(_cuda_source())
            start = positions[slot * chunk]
            table = T.alloc_shared((1024,), "float32")
            if bx * tile < start:
                for i in T.Parallel(1024):
                    table[i] = T.call_extern("float32", "sealkv_cb_value", i)
            T.sync_threads()
            # Clear the last partial tile too: masked zero probabilities must
            # never multiply a stale NaN. Later tiles are never consumed.
            if bx * tile < T.ceildiv(start + chunk, 512) * 512:
                tx = T.get_thread_binding()
                for step in T.serial(tile * d // 128):
                    pos = bx * tile + step * (128 // d) + tx // d
                    j = tx % d
                    if pos < start:
                        out[slot, head, pos, j] = read(
                            cache, scales, slot, head, pos, j, table
                        )
                    else:
                        row = slot * chunk + T.min(pos - start, chunk - 1)
                        out[slot, head, pos, j] = T.if_then_else(
                            pos < start + chunk and enabled[row] != 0,
                            dense[row, head * d + j],
                            0,
                        )
        return out

    return compute


def attention_staged(spec, schedule):
    """Causal online softmax over contiguous half tiles in the rotated basis."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, chunk, h, kh, cap, d = (p[n] for n in ("r", "chunk", "h", "kh", "capacity", "d"))
    slots = r // chunk
    shape = (slots, kh, cap, d)
    bq, bk = p.get("query_rows", 128), p.get("key_rows", 64)
    stages = p.get("stages", 2)
    if d != 64 or h % kh or bq not in (64, 128) or bk not in (64, 128) or cap % bk:
        raise ValueError("unsupported staged attention geometry")
    policy = T.GemmWarpPolicy.FullRow
    scale = d ** (-0.5) * 1.4426950408889634

    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        keys: Tensor(shape, "float16"),
        values: Tensor(shape, "float16"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32")
        with T.Kernel(T.ceildiv(chunk, bq), h, slots, threads=128) as (bx, head, slot):
            query = T.alloc_shared((bq, d), "float16")
            key = T.alloc_shared((bk, d), "float16")
            value = T.alloc_shared((bk, d), "float16")
            scores = T.alloc_fragment((bq, bk), "float32")
            prob = T.alloc_fragment((bq, bk), "float16")
            result = T.alloc_fragment((bq, d), "float32")
            maximum = T.alloc_fragment((bq,), "float32")
            previous = T.alloc_fragment((bq,), "float32")
            factor = T.alloc_fragment((bq,), "float32")
            normalizer = T.alloc_fragment((bq,), "float32")
            total = T.alloc_fragment((bq,), "float32")
            limits = T.alloc_fragment((bq,), "int32")
            live = T.alloc_fragment((1,), "int32")
            for i, j in T.Parallel(bq, d):
                row = slot * chunk + T.min(bx * bq + i, chunk - 1)
                query[i, j] = q[row, head * d + j]
            for i in T.Parallel(bq):
                row = slot * chunk + T.min(bx * bq + i, chunk - 1)
                limits[i] = T.if_then_else(enabled[row] != 0, positions[row] + 1, 0)
            T.reduce_max(limits, live, dim=0)
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            for block in T.serial(T.ceildiv(live[0], 4 * bk)):
                for local in T.Pipelined(4, num_stages=stages):
                    tile = block * 4 + local
                    T.copy(keys[slot, head // (h // kh), tile * bk, 0], key)
                    T.copy(values[slot, head // (h // kh), tile * bk, 0], value)
                    T.gemm(
                        query,
                        key,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=policy,
                    )
                    if (tile + 1) * bk > positions[slot * chunk] + bx * bq + 1:
                        for i, j in T.Parallel(bq, bk):
                            row = slot * chunk + T.min(bx * bq + i, chunk - 1)
                            scores[i, j] = T.if_then_else(
                                tile * bk + j <= positions[row],
                                scores[i, j],
                                -T.infinity("float32"),
                            )
                    T.copy(maximum, previous)
                    T.reduce_max(scores, maximum, dim=1, clear=False)
                    for i in T.Parallel(bq):
                        factor[i] = T.exp2((previous[i] - maximum[i]) * scale)
                    for i, j in T.Parallel(bq, bk):
                        scores[i, j] = T.exp2(scores[i, j] * scale - maximum[i] * scale)
                    T.reduce_sum(scores, total, dim=1)
                    for i in T.Parallel(bq):
                        normalizer[i] = normalizer[i] * factor[i] + total[i]
                    for i, j in T.Parallel(bq, d):
                        result[i, j] *= factor[i]
                    T.copy(scores, prob)
                    T.gemm(prob, value, result, policy=policy)
            for i, j in T.Parallel(bq, d):
                row = slot * chunk + bx * bq + i
                if bx * bq + i < chunk:
                    out[(row * h + head) * d + j] = T.if_then_else(
                        enabled[row] != 0, result[i, j] / normalizer[i], 0
                    )
        return out

    return compute


def attention_mixed(spec, schedule):
    """Prefill with a compressed prefix and the current chunk's dense K/V."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    slots = rows // chunk
    group = heads // kh
    qt = p.get("query_rows", 16)
    qm = qt * group
    bk = p.get("key_rows", 64)
    threads = p.get("threads", 128)
    blocks = p.get("blocks", 2)
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported SealKV grouped prefill geometry")
    storage = __import__(
        "akas.quantization.kv.sealkv.definition", fromlist=["FORMAT"]
    ).FORMAT.storage((slots, kh, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    load_tile = _prefill_tile_loader(capacity, depth, bk)

    @T.macro
    def load_mixed(
        values,
        metadata,
        dense,
        slot,
        head,
        start,
        length,
        chunk_start,
        key,
        scale,
        mean_scale,
        flag,
        payload_tile,
        codebook,
    ):
        if start < chunk_start:
            load_tile(
                values,
                metadata,
                slot,
                head,
                start,
                T.min(length, chunk_start),
                key,
                scale,
                mean_scale,
                flag,
                payload_tile,
                codebook,
            )
        for row, pair in T.Parallel(bk, 32):
            position = start + row
            if position >= chunk_start and position < length:
                source = slot * chunk + position - chunk_start
                key[row, pair * 2] = dense[source, head * depth + pair * 2]
                key[row, pair * 2 + 1] = dense[source, head * depth + pair * 2 + 1]
            if position >= length:
                key[row, pair * 2] = 0
                key[row, pair * 2 + 1] = 0
        T.sync_threads()

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        keys: Tensor((rows, kh * depth), "float32"),
        values: Tensor((rows, kh * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * depth, "float32"):
        out = output(rows * heads * depth, "float32", position=7)
        with T.Kernel(
            T.ceildiv(T.ceildiv(chunk, qt), blocks), kh, slots, threads=threads
        ) as (qgroup, kv_head, slot):
            T.import_source(_cuda_source())
            chunk_start = positions[slot * chunk]
            query = [
                T.alloc_shared((qm, depth), "float16"),
                T.alloc_shared((qm, depth), "float16"),
            ]
            key = T.alloc_shared((bk, depth), "float16")
            value = T.alloc_shared((bk, depth), "float16")
            prob = [
                T.alloc_shared((qm, bk), "float16"),
                T.alloc_shared((qm, bk), "float16"),
            ]
            scores = [
                T.alloc_fragment((qm, bk), "float32"),
                T.alloc_fragment((qm, bk), "float32"),
            ]
            result = [
                T.alloc_fragment((qm, depth), "float32"),
                T.alloc_fragment((qm, depth), "float32"),
            ]
            maximum = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            previous = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            factor = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            normalizer = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            total = [
                T.alloc_fragment((qm,), "float32"),
                T.alloc_fragment((qm,), "float32"),
            ]
            limits = [
                T.alloc_fragment((qm,), "int32"),
                T.alloc_fragment((qm,), "int32"),
            ]
            live = [
                T.alloc_fragment((1,), "int32"),
                T.alloc_fragment((1,), "int32"),
            ]
            scale = T.alloc_shared((bk,), "float32")
            mean_scale = T.alloc_shared((bk,), "float32")
            flag = T.alloc_shared((bk,), "int32")
            payload_tile = T.alloc_shared((bk, depth // 2), "uint8")
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.Parallel(1024):
                codebook[i] = T.call_extern("float32", "sealkv_cb_value", i)
            T.sync_threads()

            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[0][i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.clear(result[0])
            T.clear(normalizer[0])
            T.fill(maximum[0], -T.infinity("float32"))
            for i in T.Parallel(qm):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[0][i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits[0], live[0], dim=0)
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                query[1][i, j] = T.if_then_else(
                    token < chunk,
                    q[row, (kv_head * group + i % group) * depth + j],
                    0,
                )
            T.clear(result[1])
            T.clear(normalizer[1])
            T.fill(maximum[1], -T.infinity("float32"))
            for i in T.Parallel(qm):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                limits[1][i] = T.if_then_else(
                    token < chunk and enabled[row] != 0, positions[row] + 1, 0
                )
            T.reduce_max(limits[1], live[1], dim=0)
            tile_count = T.ceildiv(T.max(live[0][0], live[1][0]), bk)
            for tile in T.serial(tile_count):
                start = tile * bk
                load_mixed(
                    kc,
                    ks,
                    keys,
                    slot,
                    kv_head,
                    start,
                    T.max(live[0][0], live[1][0]),
                    chunk_start,
                    key,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                load_mixed(
                    vc,
                    vs,
                    values,
                    slot,
                    kv_head,
                    start,
                    T.max(live[0][0], live[1][0]),
                    chunk_start,
                    value,
                    scale,
                    mean_scale,
                    flag,
                    payload_tile,
                    codebook,
                )
                T.gemm(query[0], key, scores[0], transpose_B=True, clear_accum=True)
                T.copy(maximum[0], previous[0])
                for i, j in T.Parallel(qm, bk):
                    token = (qgroup * blocks + 0) * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[0][i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[0][i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores[0], maximum[0], dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[0][i] = T.exp(previous[0][i] - maximum[0][i])
                for i, j in T.Parallel(qm, bk):
                    scores[0][i, j] = T.exp(scores[0][i, j] - maximum[0][i])
                T.reduce_sum(scores[0], total[0], dim=1)
                for i in T.Parallel(qm):
                    normalizer[0][i] = normalizer[0][i] * factor[0][i] + total[0][i]
                for i, j in T.Parallel(qm, depth):
                    result[0][i, j] *= factor[0][i]
                T.copy(scores[0], prob[0])
                T.gemm(prob[0], value, result[0])
                T.gemm(query[1], key, scores[1], transpose_B=True, clear_accum=True)
                T.copy(maximum[1], previous[1])
                for i, j in T.Parallel(qm, bk):
                    token = (qgroup * blocks + 1) * qt + i // group
                    row = slot * chunk + T.min(token, chunk - 1)
                    scores[1][i, j] = T.if_then_else(
                        token < chunk and start + j <= positions[row],
                        scores[1][i, j] * depth ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores[1], maximum[1], dim=1, clear=False)
                for i in T.Parallel(qm):
                    factor[1][i] = T.exp(previous[1][i] - maximum[1][i])
                for i, j in T.Parallel(qm, bk):
                    scores[1][i, j] = T.exp(scores[1][i, j] - maximum[1][i])
                T.reduce_sum(scores[1], total[1], dim=1)
                for i in T.Parallel(qm):
                    normalizer[1][i] = normalizer[1][i] * factor[1][i] + total[1][i]
                for i, j in T.Parallel(qm, depth):
                    result[1][i, j] *= factor[1][i]
                T.copy(scores[1], prob[1])
                T.gemm(prob[1], value, result[1])
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 0) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[0][i, j] / normalizer[0][i], 0
                        )
                    )
            for i, j in T.Parallel(qm, depth):
                token = (qgroup * blocks + 1) * qt + i // group
                row = slot * chunk + T.min(token, chunk - 1)
                if token < chunk:
                    out[(row * heads + kv_head * group + i % group) * depth + j] = (
                        T.if_then_else(
                            enabled[row] != 0, result[1][i, j] / normalizer[1][i], 0
                        )
                    )
        return out

    return compute


def attention_partial(spec, schedule):
    """Grouped split decode attention over the SealKV cache."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    group = heads // kh
    splits = p.get("splits", 16)
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported SealKV grouped decode geometry")
    storage = __import__(
        "akas.quantization.kv.sealkv.definition", fromlist=["FORMAT"]
    ).FORMAT.storage((rows, kh, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    fields = geometry(capacity, depth)
    read = _read_macro(capacity, depth, shared=False)
    read_pair = _read_pair_macro(capacity, depth)

    @T.macro
    def exchange(value, offset):
        return T.shfl_xor(value, offset)

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * splits * 66, "float32"):
        out = output(rows * heads * splits * 66, "float32", position=5)
        with T.Kernel(kh, rows, splits, threads=group * 32) as (kv_head, slot, split):
            tx = T.get_thread_binding()
            T.import_source(_cuda_source())
            head, lane = tx // 32, tx % 32
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, capacity), 0
            )
            span = T.truncdiv(length + splits - 1, splits)
            begin, end = split * span, T.min((split + 1) * span, length)
            queries = T.alloc_shared((group, depth), "float32")
            keys = T.alloc_shared((depth, 33), "float32")
            values = T.alloc_shared((32, depth), "float32")
            probabilities = T.alloc_shared((group, 32), "float32")
            k_scale = T.alloc_shared((32,), "float32")
            v_scale = T.alloc_shared((32,), "float32")
            k_mean_scale = T.alloc_shared((32,), "float32")
            v_mean_scale = T.alloc_shared((32,), "float32")
            k_flag = T.alloc_shared((32,), "int32")
            v_flag = T.alloc_shared((32,), "int32")
            maximum = T.alloc_var("float32")
            normalizer = T.alloc_var("float32")
            acc0 = T.alloc_var("float32")
            acc1 = T.alloc_var("float32")
            maximum, normalizer, acc0, acc1 = -T.infinity("float32"), 0, 0, 0
            queries[head, lane] = q[slot, (kv_head * group + head) * depth + lane]
            queries[head, lane + 32] = q[
                slot, (kv_head * group + head) * depth + lane + 32
            ]
            T.sync_threads()
            for tile in T.serial(T.truncdiv(T.max(end - begin, 0) + 31, 32)):
                base = begin + tile * 32
                for key in T.Parallel(32):
                    row = T.min(
                        T.max(base + key - SINK, 0),
                        T.max(0, fields["sealed"] - 1),
                    )
                    block = T.min(row // BLOCK, T.max(0, fields["sealed"] // BLOCK - 1))
                    k_scale[key] = _bf16_at(
                        ks, slot, kv_head, fields["scales"] + row * 2
                    )
                    v_scale[key] = _bf16_at(
                        vs, slot, kv_head, fields["scales"] + row * 2
                    )
                    k_mean_scale[key] = _bf16_at(
                        ks,
                        slot,
                        kv_head,
                        fields["means"] + block * MEAN_RECORD + 64,
                    )
                    v_mean_scale[key] = _bf16_at(
                        vs,
                        slot,
                        kv_head,
                        fields["means"] + block * MEAN_RECORD + 64,
                    )
                    k_flag[key] = ks[slot, kv_head, fields["flags"] + block]
                    v_flag[key] = vs[slot, kv_head, fields["flags"] + block]
                T.sync_threads()
                for key, pair in T.Parallel(32, 32):
                    key_even, key_odd = read_pair(
                        kc,
                        ks,
                        slot,
                        kv_head,
                        base + key,
                        pair,
                        k_scale[key],
                        k_mean_scale[key],
                        k_flag[key],
                        0,
                    )
                    value_even, value_odd = read_pair(
                        vc,
                        vs,
                        slot,
                        kv_head,
                        base + key,
                        pair,
                        v_scale[key],
                        v_mean_scale[key],
                        v_flag[key],
                        0,
                    )
                    keys[pair * 2, key] = T.if_then_else(base + key < end, key_even, 0)
                    keys[pair * 2 + 1, key] = T.if_then_else(
                        base + key < end, key_odd, 0
                    )
                    values[key, pair * 2] = T.if_then_else(
                        base + key < end, value_even, 0
                    )
                    values[key, pair * 2 + 1] = T.if_then_else(
                        base + key < end, value_odd, 0
                    )
                T.sync_threads()
                score = T.alloc_var("float32")
                score = 0
                for channel in T.serial(depth // 4):
                    for j in T.unroll(4):
                        score += queries[head, channel * 4 + j] * T.cast(
                            keys[channel * 4 + j, lane], "float32"
                        )
                score = T.if_then_else(
                    base + lane < end, score * 0.125, -T.infinity("float32")
                )
                peak = T.alloc_var("float32")
                peak = score
                for step in T.unroll(5):
                    peak = T.max(peak, exchange(peak, 16 >> step))
                next_max = T.max(maximum, peak)
                correction = T.exp(maximum - next_max)
                probability = T.if_then_else(
                    base + lane < end, T.exp(score - next_max), 0
                )
                norm = T.alloc_var("float32")
                norm = probability
                for step in T.unroll(5):
                    norm += exchange(norm, 16 >> step)
                normalizer = normalizer * correction + norm
                maximum = next_max
                probabilities[head, lane] = probability
                acc0, acc1 = acc0 * correction, acc1 * correction
                T.sync_threads()
                for key in T.serial(32):
                    acc0 += probabilities[head, key] * T.cast(
                        values[key, lane], "float32"
                    )
                    acc1 += probabilities[head, key] * T.cast(
                        values[key, lane + 32], "float32"
                    )
                T.sync_threads()
            offset = ((slot * heads + kv_head * group + head) * splits + split) * 66
            out[offset + lane] = acc0
            out[offset + lane + 32] = acc1
            if lane == 0:
                out[offset + 64] = maximum
                out[offset + 65] = normalizer
        return out

    return compute.with_attr("tirx.noalias", True)


def attention_mma(spec, schedule):
    """Tensor-core grouped split decode over the compressed SealKV cache."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    group = heads // kh
    splits = p.get("splits", 16)
    bk = p.get("key_rows", 128 if rows >= 256 else 64)
    if depth != 64 or heads % kh or group not in (1, 2, 4, 8, 16):
        raise ValueError("unsupported SealKV grouped decode geometry")
    if bk not in (64, 128):
        raise ValueError("unsupported SealKV decode key tile")
    storage = __import__(
        "akas.quantization.kv.sealkv.definition", fromlist=["FORMAT"]
    ).FORMAT.storage((rows, kh, capacity, depth), provider="cuda")
    payload, metadata = storage.buffers
    fields = geometry(capacity, depth)
    read_pair = _read_pair_macro(capacity, depth)
    qm = 16

    read_sealed = _sealed_pair_macro(capacity, depth)

    @T.macro
    def load_sink_tile(metadata, slot, head, start, length, key):
        for row, channel in T.Parallel(bk, depth):
            position = start + row
            if position < length:
                key[row, channel] = _bf16_at(
                    metadata,
                    slot,
                    head,
                    fields["sink"] + (position * depth + channel) * 2,
                )
            else:
                key[row, channel] = 0
        T.sync_threads()

    @T.macro
    def load_window_tile(metadata, slot, head, start, length, key):
        for row, channel in T.Parallel(bk, depth):
            position = start + row
            if position < length:
                ring = (position - SINK) % WINDOW
                key[row, channel] = _bf16_at(
                    metadata,
                    slot,
                    head,
                    fields["window"] + (ring * depth + channel) * 2,
                )
            else:
                key[row, channel] = 0
        T.sync_threads()

    @T.macro
    def load_sealed_tile(
        values,
        metadata,
        slot,
        head,
        start,
        length,
        key,
        scale,
        mean_scale,
        flag,
        payload_tile,
        codebook,
    ):
        for row in T.Parallel(bk):
            position = start + row
            sealed_row = T.min(T.max(position - SINK, 0), fields["sealed"] - 1)
            block = T.min(sealed_row // BLOCK, T.max(0, fields["sealed"] // BLOCK - 1))
            scale[row] = _bf16_at(
                metadata, slot, head, fields["scales"] + sealed_row * 2
            )
            mean_scale[row] = _bf16_at(
                metadata,
                slot,
                head,
                fields["means"] + block * MEAN_RECORD + 64,
            )
            flag[row] = metadata[slot, head, fields["flags"] + block]
        T.sync_threads()
        if flag[0] == 0:
            # Sealed flags form a prefix. A clear first row means this whole
            # tile is in the dense ring, so avoid touching the payload.
            for row, pair in T.Parallel(bk, 32):
                position = start + row
                if position < length:
                    ring = (position - SINK) % WINDOW
                    key[row, pair * 2] = _bf16_at(
                        metadata,
                        slot,
                        head,
                        fields["window"] + (ring * depth + pair * 2) * 2,
                    )
                    key[row, pair * 2 + 1] = _bf16_at(
                        metadata,
                        slot,
                        head,
                        fields["window"] + (ring * depth + pair * 2 + 1) * 2,
                    )
                else:
                    key[row, pair * 2] = 0
                    key[row, pair * 2 + 1] = 0
        else:
            T.copy(values[slot, head, start - SINK, 0], payload_tile)
            T.sync_threads()
            if flag[bk - 1] != 0:
                # The common case: a full tile inside the sealed prefix.
                for row, pair in T.Parallel(bk, 32):
                    position = start + row
                    if position < length:
                        even, odd = read_sealed(
                            payload_tile,
                            metadata,
                            slot,
                            head,
                            position,
                            pair,
                            scale[row],
                            mean_scale[row],
                            codebook,
                            row,
                        )
                        key[row, pair * 2] = even
                        key[row, pair * 2 + 1] = odd
                    else:
                        key[row, pair * 2] = 0
                        key[row, pair * 2 + 1] = 0
            else:
                # A partial seal frontier, or invalid metadata in tests.
                for row, pair in T.Parallel(bk, 32):
                    position = start + row
                    if position < length:
                        if flag[row] != 0:
                            even, odd = read_sealed(
                                payload_tile,
                                metadata,
                                slot,
                                head,
                                position,
                                pair,
                                scale[row],
                                mean_scale[row],
                                codebook,
                                row,
                            )
                            key[row, pair * 2] = even
                            key[row, pair * 2 + 1] = odd
                        else:
                            ring = (position - SINK) % WINDOW
                            key[row, pair * 2] = _bf16_at(
                                metadata,
                                slot,
                                head,
                                fields["window"] + (ring * depth + pair * 2) * 2,
                            )
                            key[row, pair * 2 + 1] = _bf16_at(
                                metadata,
                                slot,
                                head,
                                fields["window"] + (ring * depth + pair * 2 + 1) * 2,
                            )
                    else:
                        key[row, pair * 2] = 0
                        key[row, pair * 2 + 1] = 0
        T.sync_threads()

    @T.macro
    def load_mixed_tile(
        values, metadata, slot, head, start, length, key, scale, mean_scale, flag
    ):
        for row in T.Parallel(bk):
            position = start + row
            sealed_row = T.min(T.max(position - SINK, 0), fields["sealed"] - 1)
            block = T.min(sealed_row // BLOCK, T.max(0, fields["sealed"] // BLOCK - 1))
            scale[row] = _bf16_at(
                metadata, slot, head, fields["scales"] + sealed_row * 2
            )
            mean_scale[row] = _bf16_at(
                metadata,
                slot,
                head,
                fields["means"] + block * MEAN_RECORD + 64,
            )
            flag[row] = metadata[slot, head, fields["flags"] + block]
        T.sync_threads()
        for row, pair in T.Parallel(bk, 32):
            position = start + row
            even, odd = read_pair(
                values,
                metadata,
                slot,
                head,
                position,
                pair,
                scale[row],
                mean_scale[row],
                flag[row],
                0,
            )
            key[row, pair * 2] = T.if_then_else(position < length, even, 0)
            key[row, pair * 2 + 1] = T.if_then_else(position < length, odd, 0)
        T.sync_threads()

    @T.macro
    def load_tile(
        values,
        metadata,
        slot,
        head,
        start,
        length,
        key,
        scale,
        mean_scale,
        flag,
        payload_tile,
        codebook,
    ):
        if start + bk <= SINK:
            load_sink_tile(metadata, slot, head, start, length, key)
        else:
            if start >= SINK + fields["sealed"]:
                load_window_tile(metadata, slot, head, start, length, key)
            else:
                if start >= SINK and start + bk <= SINK + fields["sealed"]:
                    load_sealed_tile(
                        values,
                        metadata,
                        slot,
                        head,
                        start,
                        length,
                        key,
                        scale,
                        mean_scale,
                        flag,
                        payload_tile,
                        codebook,
                    )
                else:
                    load_mixed_tile(
                        values,
                        metadata,
                        slot,
                        head,
                        start,
                        length,
                        key,
                        scale,
                        mean_scale,
                        flag,
                    )

    @T.macro
    def consume(
        start,
        length,
        query,
        key,
        value,
        prob,
        scores,
        result,
        maximum,
        previous,
        factor,
        normalizer,
        total,
    ):
        T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
        T.copy(maximum, previous)
        for i, j in T.Parallel(qm, bk):
            scores[i, j] = T.if_then_else(
                start + j < length, scores[i, j] * 0.125, -T.infinity("float32")
            )
        T.reduce_max(scores, maximum, dim=1, clear=False)
        for i in T.Parallel(qm):
            factor[i] = T.if_then_else(
                T.isfinite(previous[i]), T.exp(previous[i] - maximum[i]), 0
            )
        for i, j in T.Parallel(qm, bk):
            scores[i, j] = T.if_then_else(
                start + j < length, T.exp(scores[i, j] - maximum[i]), 0
            )
        T.reduce_sum(scores, total, dim=1)
        for i in T.Parallel(qm):
            normalizer[i] = normalizer[i] * factor[i] + total[i]
        for i, j in T.Parallel(qm, depth):
            result[i, j] *= factor[i]
        T.copy(scores, prob)
        T.gemm(prob, value, result)

    @kernel
    def compute(
        q: Tensor((rows, heads * depth), "float32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(metadata.shape, metadata.dtype),
        vs: Tensor(metadata.shape, metadata.dtype),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor(rows * heads * splits * 66, "float32"):
        out = output(rows * heads * splits * 66, "float32", position=5)
        with T.Kernel(rows * kh, splits, threads=128) as (index, split):
            T.import_source(_cuda_source())
            T.annotate_min_blocks_per_sm(p.get("min_blocks", 1))
            slot = index // kh
            head = index % kh
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, capacity), 0
            )
            # Match the scalar partition: each split owns a contiguous
            # key range, so validation and the merge see the same partials.
            span = T.truncdiv(length + splits - 1, splits)
            query = T.alloc_shared((qm, depth), "float16")
            key = T.alloc_shared((bk, depth), "float16")
            value = T.alloc_shared((bk, depth), "float16")
            prob = T.alloc_shared((qm, bk), "float16")
            scores = T.alloc_fragment((qm, bk), "float32")
            result = T.alloc_fragment((qm, depth), "float32")
            maximum = T.alloc_fragment((qm,), "float32")
            previous = T.alloc_fragment((qm,), "float32")
            factor = T.alloc_fragment((qm,), "float32")
            normalizer = T.alloc_fragment((qm,), "float32")
            total = T.alloc_fragment((qm,), "float32")
            k_scale = T.alloc_shared((bk,), "float32")
            v_scale = T.alloc_shared((bk,), "float32")
            k_mean_scale = T.alloc_shared((bk,), "float32")
            v_mean_scale = T.alloc_shared((bk,), "float32")
            k_flag = T.alloc_shared((bk,), "int32")
            v_flag = T.alloc_shared((bk,), "int32")
            payload_tile = T.alloc_shared((bk, depth // 2), "uint8")
            codebook = T.alloc_shared((1024,), "float32")
            for i in T.Parallel(1024):
                codebook[i] = T.call_extern("float32", "sealkv_cb_value", i)
            T.sync_threads()
            for i, j in T.Parallel(qm, depth):
                query[i, j] = T.if_then_else(
                    i < group,
                    q[slot, (head * group + T.min(i, group - 1)) * depth + j],
                    0,
                )
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            begin = split * span
            end = T.min(begin + span, length)
            tiles = T.ceildiv(T.max(end - begin, 0), bk)
            for tile in T.serial(tiles):
                start = begin + tile * bk
                load_tile(
                    kc,
                    ks,
                    slot,
                    head,
                    start,
                    end,
                    key,
                    k_scale,
                    k_mean_scale,
                    k_flag,
                    payload_tile,
                    codebook,
                )
                load_tile(
                    vc,
                    vs,
                    slot,
                    head,
                    start,
                    end,
                    value,
                    v_scale,
                    v_mean_scale,
                    v_flag,
                    payload_tile,
                    codebook,
                )
                consume(
                    start,
                    end,
                    query,
                    key,
                    value,
                    prob,
                    scores,
                    result,
                    maximum,
                    previous,
                    factor,
                    normalizer,
                    total,
                )
            for i, j in T.Parallel(qm, depth):
                if i < group:
                    out[
                        ((slot * heads + head * group + i) * splits + split) * 66 + j
                    ] = result[i, j]
            for i in T.Parallel(qm):
                if i < group:
                    out[
                        ((slot * heads + head * group + i) * splits + split) * 66 + 64
                    ] = maximum[i]
                    out[
                        ((slot * heads + head * group + i) * splits + split) * 66 + 65
                    ] = normalizer[i]
        return out

    return compute.with_attr("tirx.noalias", True)


def rht(spec, schedule):
    """Normalized randomized Hadamard rotation, or its inverse, per head."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, depth = p["r"], p["h"], p["d"]
    inverse = bool(p.get("inverse", False))
    matrix = bool(p.get("matrix", True))
    if depth != DEPTH:
        raise ValueError("SealKV RHT requires 64-channel heads")
    shape = (rows, heads * depth) if matrix else (rows * heads * depth,)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(rows * heads, threads=64) as flat:
            row = flat // heads
            head = flat % heads
            tx = T.get_thread_binding()
            first = T.alloc_shared((64,), "float32")
            second = T.alloc_shared((64,), "float32")
            if matrix:
                value = x[row, head * depth + tx]
            else:
                value = x[(row * heads + head) * depth + tx]
            if inverse:
                value = value * _sign(tx)
            first[tx] = value
            T.sync_threads()
            for stage in range(6):
                length = 1 << stage
                mine = first[tx]
                other = first[tx ^ length]
                T.sync_threads()
                if (tx & length) == 0:
                    first[tx] = mine + other
                else:
                    first[tx] = other - mine
                T.sync_threads()
            value = first[tx] * T.float32(0.125)
            if not inverse:
                value = value * _sign(tx)
            if matrix:
                out[row, head * depth + tx] = value
            else:
                out[(row * heads + head) * depth + tx] = value
        return out

    return compute


def rht(spec, schedule):
    """Normalized randomized Hadamard rotation, or its inverse, per head."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, depth = p["r"], p["h"], p["d"]
    inverse = bool(p.get("inverse", False))
    matrix = bool(p.get("matrix", True))
    if depth != DEPTH:
        raise ValueError("SealKV RHT requires 64-channel heads")
    shape = (rows, heads * depth) if matrix else (rows * heads * depth,)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(rows * heads, threads=64) as flat:
            row = flat // heads
            head = flat % heads
            tx = T.get_thread_binding()
            first = T.alloc_shared((64,), "float32")
            second = T.alloc_shared((64,), "float32")
            if matrix:
                value = x[row, head * depth + tx]
            else:
                value = x[(row * heads + head) * depth + tx]
            if inverse:
                value = value * _sign(tx)
            first[tx] = value
            T.sync_threads()
            for stage in range(6):
                length = 1 << stage
                mine = first[tx]
                other = first[tx ^ length]
                T.sync_threads()
                if (tx & length) == 0:
                    first[tx] = mine + other
                else:
                    first[tx] = other - mine
                T.sync_threads()
            value = first[tx] * T.float32(0.125)
            if not inverse:
                value = value * _sign(tx)
            if matrix:
                out[row, head * depth + tx] = value
            else:
                out[(row * heads + head) * depth + tx] = value
        return out

    return compute


def rht(spec, schedule):
    """Normalized randomized Hadamard rotation, or its inverse, per head."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, depth = p["r"], p["h"], p["d"]
    inverse = bool(p.get("inverse", False))
    matrix = bool(p.get("matrix", True))
    if depth != DEPTH:
        raise ValueError("SealKV RHT requires 64-channel heads")
    shape = (rows, heads * depth) if matrix else (rows * heads * depth,)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(rows * heads, threads=64) as flat:
            row = flat // heads
            head = flat % heads
            tx = T.get_thread_binding()
            first = T.alloc_shared((64,), "float32")
            second = T.alloc_shared((64,), "float32")
            if matrix:
                value = x[row, head * depth + tx]
            else:
                value = x[(row * heads + head) * depth + tx]
            if inverse:
                value = value * _sign(tx)
            first[tx] = value
            T.sync_threads()
            for stage in range(6):
                length = 1 << stage
                mine = first[tx]
                other = first[tx ^ length]
                T.sync_threads()
                if (tx & length) == 0:
                    first[tx] = mine + other
                else:
                    first[tx] = other - mine
                T.sync_threads()
            value = first[tx] * T.float32(0.125)
            if not inverse:
                value = value * _sign(tx)
            if matrix:
                out[row, head * depth + tx] = value
            else:
                out[(row * heads + head) * depth + tx] = value
        return out

    return compute
