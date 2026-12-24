from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import numpy as np
import tensor as tx
from akas.generation.speculative.decoding import SpeculativeDecoder
from akas.models.dflash2 import load
from akas.models.lfm3 import LFM3, LFM3Checkpoint

TARGET = r'D:\LLM\LiquidAI\LFM3-1.7B-GGUF\LFM3-1.7B-QAD-Q4_0.gguf'
DRAFTER = r'D:\Workspace\kreasof-ai\github\akas\build\checkpoints\lfm3-dflash2\q4_0.gguf'
TARGET_BUNDLE = Path(sys.argv[1])
DRAFT_BUNDLE = Path(sys.argv[2])
MODE = sys.argv[3]
PER_SET = int(sys.argv[4]) if len(sys.argv) > 4 else 2
ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 8
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else 16
EOS = 124900
SAMPLES = Path('C:/Users/akbar/AppData/Local/Temp/opencode/eval_samples')
TOP_K = int(os.environ.get('CERT_TOP_K', '64'))
TOP_P = float(os.environ.get('CERT_TOP_P', '0.95'))


def uniforms(seed, positions, tokens):
    tokens = tokens.astype(np.uint32)
    x = (
        np.uint32(seed & 0xFFFFFFFF)
        ^ (positions.astype(np.uint32).reshape(-1, 1) * np.uint32(0x9E3779B9))
        ^ (tokens * np.uint32(0x85EBCA6B))
    )
    x ^= x >> np.uint32(16)
    x = x * np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x = x * np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    return ((x & np.uint32(0xFFFFFF)).astype(np.float64) + 1.0) * (1.0 / 16777217.0)


def prescribed(logits, positions, seed=0):
    rows, vocab = logits.shape
    order = np.argsort(-logits, axis=1, kind='stable')[:, :TOP_K]
    values = np.take_along_axis(logits, order, axis=1)
    peak = values[:, 0]
    weights = np.exp((values - peak[:, None]).astype(np.float32))
    kept_tokens = []
    scores = np.full((rows, TOP_K), -np.inf, dtype=np.float64)
    u = uniforms(seed, positions, order)
    gumbel = values.astype(np.float64) - np.log(-np.log(u))
    for row in range(rows):
        norm = np.float32(0.0)
        for rank in range(TOP_K):
            norm = np.float32(norm + weights[row, rank])
        kept = TOP_K
        cumulative = np.float32(0.0)
        for rank in range(TOP_K):
            cumulative = np.float32(cumulative + weights[row, rank])
            if cumulative >= np.float32(TOP_P) * norm:
                kept = rank + 1
                break
        scores[row, :kept] = gumbel[row, :kept]
        kept_tokens.append(set(int(token) for token in order[row, :kept]))
    winners = np.argmax(scores, axis=1)
    z = order[np.arange(rows), winners].astype(np.int32)
    z_logit = values[np.arange(rows), winners]
    return z, z_logit, kept_tokens


def path_to(parents, node):
    path = []
    while node > 0:
        path.append(int(node))
        node = int(parents[node])
    path.reverse()
    return path


tokenizer = LFM3Checkpoint(TARGET, tokenizer=True).tokenizer
WINDOWS = tuple(
    int(value) for value in os.environ.get('CERT_WINDOWS', str(LIMIT)).split(',') if value
)
failures = []
prompts_checked = rounds_checked = tokens_checked = 0
window_stats = {window: dict(rounds=0, tokens=0) for window in WINDOWS}
with tx.Device(provider='hip') as device:
    target = LFM3(TARGET, TARGET_BUNDLE, device, checkpoint_options={'tokenizer': False}, graphs=True)
    proposer = load(target, checkpoint=DRAFTER, bundle=DRAFT_BUNDLE)
    decoder = SpeculativeDecoder(target, proposer, window=max(WINDOWS), certificate=MODE)
    try:
        for window in WINDOWS:
            decoder.window = window
            for name in ('MATH-500', 'GSM8K', 'HumanEval', 'MBPP', 'MT-Bench'):
                rows = json.loads((SAMPLES / f'{name}.json').read_text())[:PER_SET]
                for row in rows:
                    prompt = tokenizer.chat(row['prompt'])
                    request = SimpleNamespace(
                        slot=decoder.admit(), output=list(prompt),
                        limit=len(prompt) + ROUNDS * window + 1,
                    )
                    try:
                        prediction = decoder.prefill_batch([request], [prompt], 16)[0]
                        request.output.append(int(prediction))
                        for round_index in range(ROUNDS):
                            if len(request.output) >= request.limit:
                                break
                            position = int(target.positions[request.slot])
                            round_limit = min(
                                window,
                                request.limit - len(request.output),
                                target.context - position,
                            )
                            if round_limit < 1:
                                break
                            token_row, parent_row, _ = proposer.propose_tree(
                                [request], [round_limit - 1], target=target,
                            )[0]
                            chunk = window
                            tokens = [int(value) for value in token_row[:chunk]]
                            parents = [int(value) for value in parent_row[:chunk]]
                            accepted_values, counts, outputs = target.verify_tree(
                                [request.slot], [tokens], [parents], chunk=chunk,
                                certificate=True, limits=[round_limit],
                            )
                            accepted = int(accepted_values[0])
                            count = int(counts[0])
                            emitted = outputs[0]
                            frame = target.pending[request.slot]
                            logits = frame.forward.buffers['logits'].to_numpy().reshape(chunk, -1)
                            depths = np.asarray([len(path_to(parents, node)) for node in range(chunk)])
                            z, z_logit, kept_tokens = prescribed(logits, position + depths)
                            path = path_to(parents, accepted)
                            problems = []
                            if len(path) + 1 != count:
                                problems.append(('commit-count', accepted, count, len(path)))
                            if len(emitted) != count:
                                problems.append(('output-count', len(emitted), count))
                            if count > 1:
                                expected_prefix = [tokens[node] for node in path]
                                if emitted[:-1] != expected_prefix:
                                    problems.append(('prefix', emitted[:-1], expected_prefix))
                            for node in path:
                                parent = int(parents[node])
                                token = int(tokens[node])
                                if MODE == 'ze':
                                    if token != z[parent]:
                                        problems.append(('ze-edge', node, token, int(z[parent])))
                                elif (
                                    token not in kept_tokens[parent]
                                    or logits[parent, token] < z_logit[parent]
                                ):
                                    problems.append(('mze-edge', node, token))
                            if count:
                                last = int(emitted[-1])
                                if MODE == 'ze':
                                    if last != z[accepted]:
                                        problems.append(('ze-last', last, int(z[accepted])))
                                elif (
                                    last not in kept_tokens[accepted]
                                    or logits[accepted, last] < z_logit[accepted]
                                ):
                                    problems.append(('mze-last', last))
                            if EOS in emitted and emitted[-1] != EOS:
                                problems.append(('eos-not-last', emitted))
                            if problems:
                                failures.append(dict(
                                    window=window, dataset=name, id=row['id'],
                                    round=round_index, problems=problems,
                                ))
                            else:
                                rounds_checked += 1
                                tokens_checked += count
                                window_stats[window]['rounds'] += 1
                                window_stats[window]['tokens'] += count
                            target.commit_tree([request.slot], [accepted])
                            proposer.repair_tree(
                                [request], [accepted], [emitted], [position],
                                target=target, chunk=chunk,
                            )
                            request.output.extend(emitted)
                            if EOS in emitted:
                                break
                    finally:
                        decoder.release(request.slot)
                    prompts_checked += 1
                    print('CHECKED', MODE, window, name, row['id'], 'rounds',
                          rounds_checked, 'tokens', tokens_checked,
                          'failures', len(failures), flush=True)
    finally:
        decoder.close()
summary = dict(
    mode=MODE, windows=window_stats, prompts=prompts_checked,
    rounds=rounds_checked, tokens=tokens_checked,
    failures=failures, passed=not failures,
)
print('CERTIFICATE_SUMMARY', json.dumps(summary), flush=True)
if failures:
    raise SystemExit(1)