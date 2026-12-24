from pathlib import Path
from types import SimpleNamespace, MethodType
import json
import sys
import time
import tensor as tx
from akas.generation.speculative.decoding import SpeculativeDecoder
from akas.models.dflash2 import load
from akas.models.lfm3 import LFM3, LFM3Checkpoint

TARGET = r'D:\LLM\LiquidAI\LFM3-1.7B-GGUF\LFM3-1.7B-QAD-Q4_0.gguf'
DRAFTER = r'D:\Workspace\kreasof-ai\github\akas\build\checkpoints\lfm3-dflash2\q4_0.gguf'
TARGET_BUNDLE = Path(sys.argv[1])
DRAFT_BUNDLE = Path(sys.argv[2])
COSTS = json.loads(Path(sys.argv[3]).read_text())
DATASETS = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('MATH-500', 'GSM8K', 'HumanEval', 'MBPP', 'MT-Bench')
PER_SET = int(sys.argv[5]) if len(sys.argv) > 5 else 10
MAX_NEW = int(sys.argv[6]) if len(sys.argv) > 6 else 512
CONFIDENCE_SCALE = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
EOS = 124900
SAMPLES = Path('C:/Users/akbar/AppData/Local/Temp/opencode/eval_samples')
tokenizer = LFM3Checkpoint(TARGET, tokenizer=True).tokenizer
windows = tuple(sorted(int(key) for key in COSTS['verify']))
verify_costs = {int(key): float(value) for key, value in COSTS['verify'].items()}

def baseline(target, prompt_tokens):
    slot = target.admit()
    try:
        prediction = target.prefill([slot], [prompt_tokens], chunk=16)[0]
        generated = [int(prediction)]
        started = time.perf_counter()
        while len(generated) < MAX_NEW:
            prediction = target.decode([slot], [generated[-1]])[0]
            generated.append(int(prediction))
            if generated[-1] == EOS:
                break
        return generated, time.perf_counter() - started
    finally:
        target.release(slot)

with tx.Device(provider='hip') as device:
    target = LFM3(TARGET, TARGET_BUNDLE, device, checkpoint_options={'tokenizer': False}, graphs=True)
    proposer = load(target, checkpoint=DRAFTER, bundle=DRAFT_BUNDLE)
    decoder = SpeculativeDecoder(
        target, proposer, window=16, capture=False, adaptive=True,
        verify_windows=windows, verify_costs=verify_costs,
        draft_cost=float(COSTS['draft']), decode_cost=float(COSTS['decode']),
        confidence_scale=CONFIDENCE_SCALE,
    )
    # Warm every compiled verifier shape outside the timed region.
    saved = (
        decoder.verify_windows, decoder.verify_costs, decoder.draft_cost,
        decoder.decode_cost, decoder.confidence_scale,
    )
    warm_prompt = tokenizer.chat('Warm up the adaptive speculative decoder.')
    for window in windows:
        decoder.verify_windows = (window,)
        decoder.verify_costs = {window: 1.0}
        decoder.draft_cost = 0.0
        decoder.decode_cost = 0.0
        request = SimpleNamespace(
            slot=decoder.admit(), output=list(warm_prompt),
            limit=len(warm_prompt) + 16,
        )
        prediction = decoder.prefill_batch([request], [warm_prompt], 16)[0]
        request.output.append(int(prediction))
        decoder.decode_many([request])
        decoder.release(request.slot)
    decoder.verify_windows = (min(windows),)
    decoder.verify_costs = {min(windows): 1.0e9}
    decoder.draft_cost = 0.0
    decoder.decode_cost = 1.0
    request = SimpleNamespace(
        slot=decoder.admit(), output=list(warm_prompt),
        limit=len(warm_prompt) + 16,
    )
    prediction = decoder.prefill_batch([request], [warm_prompt], 16)[0]
    request.output.append(int(prediction))
    decoder.decode_many([request])
    decoder.release(request.slot)
    (
        decoder.verify_windows, decoder.verify_costs, decoder.draft_cost,
        decoder.decode_cost, decoder.confidence_scale,
    ) = saved
    totals = dict(rounds=0, proposed=0, accepted=0, emitted=0, elapsed=0.0, baseline_elapsed=0.0, baseline_tokens=0)
    components = dict(propose_tree=0.0, repair_tree=0.0, repair_decode=0.0, verify_tree=0.0, decode=0.0)
    window_counts = {}
    window_stats = {}
    dataset_windows = {}
    current_dataset = {'name': None}
    pending_chunks = {}
    originals = {}
    for owner, names in ((proposer, ('propose_tree', 'repair_tree', 'repair_decode')), (target, ('verify_tree', 'decode'))):
        for name in names:
            fn = getattr(owner, name, None)
            if fn is None:
                continue
            originals[owner, name] = fn
            def make_timed(fn, name):
                def timed(self, *args, **kwargs):
                    if name == 'verify_tree':
                        chunk = kwargs.get('chunk')
                        if chunk is not None:
                            window_counts[chunk] = window_counts.get(chunk, 0) + 1
                            slots = args[0] if args else kwargs.get('slots')
                            if slots is not None:
                                pending_chunks[tuple(int(s) for s in slots)] = int(chunk)
                    start = time.perf_counter()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        components[name] += time.perf_counter() - start
                return timed
            setattr(owner, name, MethodType(make_timed(fn, name), owner))
    original_commit = target.commit_tree
    def commit_timed(self, slots, accepted_nodes):
        counts = original_commit(slots, accepted_nodes)
        chunk = pending_chunks.pop(tuple(int(s) for s in slots), None)
        if chunk is not None and current_dataset['name'] is not None:
            for count in counts:
                for store in (window_stats, dataset_windows.setdefault(current_dataset['name'], {})):
                    row = store.setdefault(chunk, dict(rounds=0, proposed=0, accepted=0))
                    row['rounds'] += 1
                    row['proposed'] += chunk - 1
                    row['accepted'] += int(count) - 1
        return counts
    target.commit_tree = MethodType(commit_timed, target)
    exact_failures = []
    try:
        for name in DATASETS:
            rows = json.loads((SAMPLES / f'{name}.json').read_text())[:PER_SET]
            for row in rows:
                prompt_tokens = tokenizer.chat(row['prompt'])
                current_dataset['name'] = name
                request = SimpleNamespace(
                    slot=decoder.admit(),
                    output=list(prompt_tokens),
                    limit=len(prompt_tokens) + MAX_NEW,
                )
                before = dict(decoder.stats)
                prediction = decoder.prefill_batch([request], [prompt_tokens], 16)[0]
                request.output.append(int(prediction))
                started = time.perf_counter()
                while len(request.output) < request.limit:
                    emitted = decoder.decode_many([request])[0]
                    request.output.extend(int(token) for token in emitted)
                    if EOS in emitted:
                        break
                elapsed = time.perf_counter() - started
                after = dict(decoder.stats)
                delta = {key: after[key] - before[key] for key in before}
                for key in totals:
                    if key in delta:
                        totals[key] += delta[key]
                totals['elapsed'] += elapsed
                speculative = request.output[len(prompt_tokens):]
                if EOS in speculative:
                    speculative = speculative[:speculative.index(EOS) + 1]
                decoder.release(request.slot)
                expected, baseline_elapsed = baseline(target, prompt_tokens)
                totals['baseline_elapsed'] += baseline_elapsed
                totals['baseline_tokens'] += len(expected)
                if speculative != expected:
                    exact_failures.append((name, row['id'], len(speculative), len(expected)))
                print(name, row['id'], 'rounds', delta['rounds'], 'accepted', delta['accepted'], 'emitted', delta['emitted'], 'seconds', round(elapsed, 4), 'exact', speculative == expected, flush=True)
            print('RUNNING', totals, components, flush=True)
    finally:
        decoder.close()
    rounds = max(1, totals['rounds'])
    summary = dict(
        windows=windows,
        window_counts=window_counts,
        window_stats=window_stats,
        dataset_windows=dataset_windows,
        confidence_scale=CONFIDENCE_SCALE,
        tokens_per_second=totals['emitted'] / totals['elapsed'],
        accepted_per_round=totals['accepted'] / rounds,
        emitted_per_round=totals['emitted'] / rounds,
        propose_ms=1000 * components['propose_tree'] / rounds,
        verify_ms=1000 * components['verify_tree'] / rounds,
        repair_ms=1000 * (components['repair_tree'] + components['repair_decode']) / rounds,
        decode_ms=1000 * components['decode'] / rounds,
        baseline_tokens_per_second=totals['baseline_tokens'] / totals['baseline_elapsed'],
        exact_failures=exact_failures,
    )
    print('SUMMARY', json.dumps(summary), flush=True)