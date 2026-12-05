"""The GGML block layout shared by codecs and their references."""

# Encoding ID: (name, logical values per block, encoded bytes per block).
ENCODINGS = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
    40: ("NVFP4", 64, 36),
}
