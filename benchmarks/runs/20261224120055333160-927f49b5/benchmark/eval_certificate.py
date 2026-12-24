from pathlib import Path
from types import SimpleNamespace
import json
import os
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
MODE = sys.argv[3]
PER_SET = int(sys.argv[4]) if len(sys.argv) > 4 else 10
MAX_NEW = int(sys.argv[5]) if len(sys.argv) > 5 else 512
WINDOW = int(sys.argv[6]) if len(sys.argv) > 6 else 16
EOS = 124900
SAMPLES = Path('C:/Users/akbar/AppData/Local/Temp/opencode/eval_samples')
tokenizer = LFM3Checkpoint(TARGET, tokenizer=True).tokenizer
certificate = None if MODE == 'none' else MODE
ADAPTIVE = os.environ.get('ADAPTIVE', '0') == '1'
COSTS = json.loads(Path(os.environ['COSTS']).read_text()) if os.environ.get('COSTS') else {}
CONFIDENCE = float(os.environ.get('CONFIDENCE_SCALE', '1.0'))

with tx.Device(provider='hip') as device:
    target = LFM3(TARGET, TARGET_BUNDLE, device, checkpoint_options={'tokenizer': False}, graphs=True)
    proposer = load(target, checkpoint=DRAFTER, bundle=DRAFT_BUNDLE)
    decoder = SpeculativeDecoder(
        target, proposer, window=WINDOW, capture=False, adaptive=ADAPTIVE,
        verify_windows=tuple(sorted(int(key) for key in COSTS.get('verify', {}))) or None,
        verify_costs={int(key): float(value) for key, value in COSTS.get('verify', {}).items()},
        draft_cost=float(COSTS.get('draft', 0.0)),
        decode_cost=float(COSTS.get('decode', 0.0)),
        confidence_scale=CONFIDENCE,
        certificate=certificate,
    )
    # Warm every compiled verifier shape outside the timed region.
    saved = (
        decoder.window, decoder.adaptive, decoder.verify_windows,
        decoder.verify_costs, decoder.draft_cost, decoder.decode_cost,
    )
    warm_prompt = tokenizer.chat('Warm up the certificate speculative decoder.')
    for warm_window in (2, 4, 8, 16):
        if warm_window > WINDOW:
            continue
        decoder.window = warm_window
        decoder.adaptive = True
        decoder.verify_windows = (warm_window,)
        decoder.verify_costs = {warm_window: 1.0}
        decoder.draft_cost = 0.0
        decoder.decode_cost = 0.0
        request = SimpleNamespace(
            slot=decoder.admit(), output=list(warm_prompt),
            limit=len(warm_prompt) + 32,
        )
        prediction = decoder.prefill_batch([request], [warm_prompt], 16)[0]
        request.output.append(int(prediction))
        for _ in range(2):
            emitted = decoder.decode_many([request])[0]
            request.output.extend(int(token) for token in emitted)
            if EOS in emitted:
                break
        decoder.release(request.slot)
    (
        decoder.window, decoder.adaptive, decoder.verify_windows,
        decoder.verify_costs, decoder.draft_cost, decoder.decode_cost,
    ) = saved
    totals = dict(rounds=0, proposed=0, accepted=0, emitted=0, elapsed=0.0)
    datasets = {}
    samples = []
    try:
        for name in ('MATH-500', 'GSM8K', 'HumanEval', 'MBPP', 'MT-Bench'):
            rows = json.loads((SAMPLES / f'{name}.json').read_text())[:PER_SET]
            dataset = dict(rounds=0, proposed=0, accepted=0, emitted=0, elapsed=0.0)
            for row in rows:
                prompt_tokens = tokenizer.chat(row['prompt'])
                request = SimpleNamespace(
                    slot=decoder.admit(), output=list(prompt_tokens),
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
                for key in dataset:
                    if key in delta:
                        dataset[key] += delta[key]
                dataset['elapsed'] += elapsed
                generated = request.output[len(prompt_tokens):]
                if EOS in generated:
                    generated = generated[:generated.index(EOS) + 1]
                decoder.release(request.slot)
                print(name, row['id'], 'rounds', delta['rounds'], 'proposed',
                      delta['proposed'], 'accepted', delta['accepted'], 'emitted',
                      delta['emitted'], 'seconds', round(elapsed, 4), flush=True)
                if len(samples) < 5:
                    samples.append(dict(dataset=name, id=row['id'], tokens=generated))
            for key in dataset:
                if key != 'elapsed':
                    totals[key] += dataset[key]
            totals['elapsed'] += dataset['elapsed']
            dataset['tokens_per_second'] = dataset['emitted'] / dataset['elapsed']
            dataset['acceptance_rate'] = dataset['accepted'] / max(1, dataset['proposed'])
            datasets[name] = dataset
            print('DATASET', name, json.dumps(dataset), flush=True)
    finally:
        decoder.close()
    totals['tokens_per_second'] = totals['emitted'] / totals['elapsed']
    totals['acceptance_rate'] = totals['accepted'] / max(1, totals['proposed'])
    print('SUMMARY', json.dumps(dict(
        mode=MODE, window=WINDOW, target=str(TARGET_BUNDLE), draft=str(DRAFT_BUNDLE),
        totals=totals, datasets=datasets, samples=samples,
    )), flush=True)