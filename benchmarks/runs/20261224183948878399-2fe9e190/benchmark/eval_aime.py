from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import re
import time
import numpy as np
import tensor as tx
from akas.generation.speculative.decoding import SpeculativeDecoder
from akas.models.dflash2 import load
from akas.models.lfm3 import LFM3, LFM3Checkpoint

TARGET_MODEL = r'D:\LLM\LiquidAI\LFM3-1.7B-GGUF\LFM3-1.7B-QAD-Q4_0.gguf'
DRAFTER = r'D:\Workspace\kreasof-ai\github\akas\build\checkpoints\lfm3-dflash2\q4_0.gguf'
SAMPLES = Path('C:/Users/akbar/AppData/Local/Temp/opencode/eval_samples')
EOS = 124900
CONFIGS = {
    'ar': dict(
        target='build/lfm3-ar-sampler-v1',
        draft=None,
        certificate=None,
        costs=None,
        sampler=True,
    ),
    'ar-greedy': dict(
        # Byte-identical extraction of archived program d7de74bf... from run
        # 20261221064740889927-b7665b82 (252.7056 tok/s at P32).
        target='build/hip-lfm3-comparison/program-short-s8-slide16-noncoop-full',
        program_sha256='d7de74bfc16e224f331315c2d6baf8ba1557e134a7ccd269f243cc75c252e305',
        draft=None,
        certificate=None,
        costs=None,
        sampler=False,
    ),
    'greedy': dict(
        target='build/lfm3-dflash2-int8-v49-sampler/target',
        draft='build/lfm3-dflash2-int8-v39/draft',
        certificate=None,
        costs='C:/Users/akbar/AppData/Local/Temp/opencode/v48_adaptive_costs.json',
        sampler=True,
    ),
    'ze': dict(
        target='build/lfm3-dflash2-int8-v55ze-sampler/target',
        draft='build/lfm3-dflash2-int8-v50ze/draft',
        certificate='ze',
        costs='C:/Users/akbar/AppData/Local/Temp/opencode/mze_full_costs2.json',
        sampler=True,
    ),
    'mze': dict(
        target='build/lfm3-dflash2-int8-v52mze-sampler/target',
        draft='build/lfm3-dflash2-int8-v39/draft',
        certificate='mze',
        costs='C:/Users/akbar/AppData/Local/Temp/opencode/mze_full_costs2.json',
        sampler=True,
    ),
}


def normalize_answer(value):
    value = value.strip()
    value = re.sub(r'\\text\s*\{[^{}]*\}', '', value)
    value = re.sub(r'\\mathrm\s*\{[^{}]*\}', '', value)
    value = value.replace('\\left', '').replace('\\right', '')
    value = value.replace('\\,', '').replace('\\!', '').replace('\\;', '')
    value = value.replace('$', '').replace(',', '').strip()
    value = value.strip('{}').strip()
    match = re.fullmatch(r'([+-]?\d+)', value)
    if match:
        return str(int(match.group(1)))
    return None


def extract_answer(text):
    boxes = re.findall(r'\\boxed\s*\{([^{}]*)\}', text)
    for candidate in reversed(boxes):
        answer = normalize_answer(candidate)
        if answer is not None:
            return answer, 'boxed'
    tail = text[-3000:]
    patterns = (
        r'(?i)final\s+answer\s*(?:is|:|=)?\s*\$?\\?\s*([+-]?\d{1,4})\b',
        r'(?i)answer\s*(?:is|:|=)\s*\$?\\?\s*([+-]?\d{1,4})\b',
        r'(?i)答案\s*(?:是|:|=)?\s*([+-]?\d{1,4})\b',
    )
    for pattern in patterns:
        matches = re.findall(pattern, tail)
        if matches:
            answer = normalize_answer(matches[-1])
            if answer is not None:
                return answer, 'phrase'
    matches = re.findall(r'(?<![\d.])([+-]?\d{1,4})(?![\d.])', tail)
    for candidate in reversed(matches):
        answer = normalize_answer(candidate)
        if answer is not None and 0 <= int(answer) <= 999:
            return answer, 'fallback'
    return None, 'missing'


def final_answer_visible(text):
    _answer, method = extract_answer(text)
    return method in ('boxed', 'phrase')


def stalled_suffix(tokens):
    for width in (16, 32, 64, 96):
        if len(tokens) < width * 3:
            continue
        tail = tokens[-width:]
        if all(
            tokens[-width * (repeat + 1):-width * repeat] == tail
            for repeat in (1, 2)
        ):
            return True
    if len(tokens) >= 512:
        tail = tokens[-512:]
        grams = [tuple(tail[index:index + 8]) for index in range(len(tail) - 7)]
        if len(set(grams)) * 100 < len(grams) * 82:
            return True
    return False


def write_target_history(target, slot, tokens, window):
    phase = (
        target.decode_phase([slot]) if hasattr(target, 'decode_phase') else None
    )
    frame = target.batches.select(1, 1, phase=phase)
    history = np.full((1, window), -1, dtype=np.int32)
    tail = tokens[-window:]
    history[0, :len(tail)] = tail
    frame.write('history', history)


def sample_token(logits, tokens, penalty, window, temperature, top_k, rng):
    values = np.asarray(logits, dtype=np.float32).reshape(-1).copy()
    if penalty != 1.0:
        seen = {int(token) for token in tokens[-window:]}
        for token in seen:
            if 0 <= token < len(values):
                value = float(values[token])
                values[token] = value / penalty if value > 0 else value * penalty
    if 0 < top_k < len(values):
        keep = np.argpartition(values, -top_k)[-top_k:]
        mask = np.full(len(values), -np.inf, dtype=np.float32)
        mask[keep] = values[keep]
        values = mask
    if temperature <= 0:
        return int(np.argmax(values))
    scaled = values / float(temperature)
    peak = float(np.max(scaled))
    if not np.isfinite(peak):
        return int(np.argmax(values))
    weights = np.exp(np.minimum(0.0, scaled - peak))
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0:
        return int(np.argmax(values))
    draw = float(rng.random()) * total
    cumulative = np.cumsum(weights)
    index = int(np.searchsorted(cumulative, draw, side='right'))
    return min(index, len(values) - 1)


def record_round_lengths(histogram, lengths):
    for length in lengths:
        key = str(int(length))
        histogram[key] = histogram.get(key, 0) + 1


def file_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=tuple(CONFIGS), required=True)
    parser.add_argument('--lossy', action='store_true')
    parser.add_argument('--datasets', default='AIME26,AIME26-deu,AIME26-fra,AIME26-ita,AIME26-spa')
    parser.add_argument('--prompt-limit', type=int, default=0)
    parser.add_argument('--out', required=True)
    parser.add_argument('--save-text', action='store_true')
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--repetition-penalty', type=float, default=1.1)
    parser.add_argument('--repetition-window', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--history', default='benchmarks')
    parser.add_argument('--change', default='AIME26 answer accuracy')
    args = parser.parse_args()
    is_ar = args.mode in ('ar', 'ar-greedy')
    sampling_requested = (
        args.repetition_penalty != 1.0
        or args.temperature > 0
        or args.top_k > 0
    )
    if is_ar and args.lossy:
        parser.error('--lossy applies only to speculative modes')
    if not np.isfinite(args.temperature) or args.temperature < 0:
        parser.error('--temperature must be finite and non-negative')
    if args.top_k < 0:
        parser.error('--top-k must be non-negative')
    if args.repetition_penalty <= 0:
        parser.error('--repetition-penalty must be positive')
    if args.repetition_window < 1:
        parser.error('--repetition-window must be positive')
    config = CONFIGS[args.mode]
    costs = json.loads(Path(config['costs']).read_text()) if config['costs'] else None
    tokenizer = LFM3Checkpoint(TARGET_MODEL, tokenizer=True).tokenizer
    if not args.thinking:
        tokenizer.generation_prefix = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    rows = []
    for dataset in args.datasets.split(','):
        for row in json.loads((SAMPLES / f'{dataset}.json').read_text(encoding='utf-8')):
            if args.prompt_limit and len([r for r in rows if r['dataset'] == dataset]) >= args.prompt_limit:
                break
            rows.append(dict(dataset=dataset, **row))
    results = []
    totals = dict(
        prompts=0, correct=0, completed=0, truncated=0, stalled=0,
        emitted=0, elapsed=0.0, round_lengths={},
    )
    dataset_totals = {}
    recorder = None
    program_identities = {}
    if args.record:
        from akas.benchmarking.history import Recorder

        metadata = dict(
            model='LiquidAI/LFM3-1.7B',
            runtime='akas',
            provider='hip',
            mode=(
                'ar' if is_ar
                else 'lossy' if args.lossy else 'verified'
            ),
            protocol='answer-accuracy-v1',
            purpose='answer-accuracy',
            weight_format='q4_0',
            kv_dtype='float16',
            datasets=args.datasets,
            prompt_count=len(rows),
            target=config['target'],
            draft=config['draft'],
            certificate=config['certificate'],
            accept_all=args.lossy,
            thinking=args.thinking,
            repetition_penalty=args.repetition_penalty,
            repetition_window=args.repetition_window,
        )
        recorder = Recorder(
            args.history,
            metadata,
            change=args.change,
            dependency_sources={'tensor': Path('../tensor')},
        )
        recorder.artifact(Path(__file__), 'benchmark/eval_aime.py')
        for dataset in args.datasets.split(','):
            recorder.artifact(
                SAMPLES / f'{dataset}.json', f'benchmark/data/{dataset}.json'
            )
        if config['costs']:
            recorder.artifact(config['costs'], 'benchmark/costs.json')
        for label, bundle in (
            ('target', config['target']),
            ('draft', config['draft']),
        ):
            if bundle:
                manifest = Path(bundle) / 'program.json'
                identity = file_sha256(manifest)
                recorder.artifact(
                    manifest, f'programs/{label}-{identity}/program.json'
                )
                metadata[f'{label}_program_sha256'] = identity
                program_identities[f'{label}_program_sha256'] = identity
        recorder.record['metadata'] = metadata
    with tx.Device(provider='hip') as device:
        device_info = dict(getattr(device, 'info', {}) or {})
        target = LFM3(TARGET_MODEL, config['target'], device, checkpoint_options={'tokenizer': False}, graphs=True)
        if config.get('sampler'):
            options = target.program.get('model_options', {})
            expected = dict(
                sampler_temperature=args.temperature,
                sampler_top_k=args.top_k,
                sampler_penalty=args.repetition_penalty,
                sampler_history=args.repetition_window,
                sampler_seed=args.seed,
            )
            for key, value in expected.items():
                if float(options.get(key, -1)) != float(value):
                    raise ValueError(
                        f'CLI {key}={value} does not match compiled value '
                        f'{options.get(key)}'
                    )
        if is_ar:
            proposer = None
            decoder = None
        else:
            proposer = load(target, checkpoint=DRAFTER, bundle=config['draft'])
            decoder = SpeculativeDecoder(
                target, proposer, window=16, capture=False, adaptive=True,
                verify_windows=(2, 4, 8, 16),
                verify_costs={int(key): float(value) for key, value in costs['verify'].items()},
                draft_cost=float(costs['draft']),
                decode_cost=0.0 if args.lossy else float(costs['decode']),
                certificate=config['certificate'],
                accept_all=args.lossy,
                repetition_penalty=(
                    args.repetition_penalty if args.lossy else 1.0
                ),
                repetition_window=args.repetition_window,
                sampling_temperature=(
                    args.temperature if args.lossy else 1.0
                ),
                sampling_top_k=(args.top_k if args.lossy else 0),
                sampling_seed=args.seed,
            )
        try:
            if is_ar:
                warm_prompt = tokenizer.chat('Solve 2 + 2 and put the answer in \\boxed{}.')
                warm_slot = target.admit()
                prediction = target.prefill([warm_slot], [warm_prompt], chunk=16)[0]
                for _ in range(2):
                    prediction = target.decode([warm_slot], [int(prediction)])[0]
                target.release(warm_slot)
            else:
                warm = SimpleNamespace(slot=decoder.admit(), output=[], limit=64)
                warm_prompt = tokenizer.chat('Solve 2 + 2 and put the answer in \\boxed{}.')
                warm.output = list(warm_prompt)
                pred = decoder.prefill_batch([warm], [warm_prompt], 16)[0]
                warm.output.append(int(pred))
                for _ in range(2):
                    if len(warm.output) >= warm.limit:
                        break
                    emitted = decoder.decode_many([warm])[0]
                    warm.output.extend(int(token) for token in emitted)
                decoder.release(warm.slot)
            for index, row in enumerate(rows):
                instruction = (
                    'Solve the following AIME problem. Think step by step, then give '
                    'the final integer answer in \\boxed{...}.\n\n' + row['problem']
                )
                prompt = tokenizer.chat(instruction)
                if is_ar:
                    slot = target.admit()
                    rng = np.random.default_rng(args.seed + index)
                    prediction = target.prefill([slot], [prompt], chunk=16)[0]
                    if sampling_requested:
                        prediction = sample_token(
                            target.last_prefill_frame.feature('logits').to_numpy(),
                            prompt,
                            args.repetition_penalty,
                            args.repetition_window,
                            args.temperature,
                            args.top_k,
                            rng,
                        )
                    output = [*prompt, int(prediction)]
                    started = time.perf_counter()
                    completed = False
                    truncated = False
                    stalled = False
                    emitted_count = 0
                    rounds = 0
                    round_lengths = {}
                    if config.get('sampler'):
                        write_target_history(
                            target, slot, output, args.repetition_window
                        )
                        feedback_ready = False
                        while True:
                            if len(output) >= target.context:
                                truncated = True
                                break
                            steps = min(
                                16,
                                args.repetition_window,
                                target.context - int(target.positions[slot]),
                            )
                            if steps < 1:
                                truncated = True
                                break
                            target.decode_steps(
                                [slot],
                                None if feedback_ready else [output[-1]],
                                steps,
                                read=False,
                            )
                            feedback_ready = True
                            history = target.last_frame.buffers[
                                'history'
                            ].to_numpy().reshape(1, args.repetition_window)
                            new_tokens = [
                                int(token) for token in history[0, -steps:]
                            ]
                            start = len(output)
                            output.extend(new_tokens)
                            if EOS in new_tokens:
                                index = start + new_tokens.index(EOS)
                                output = output[:index + 1]
                                completed = True
                                break
                            if final_answer_visible(
                                tokenizer.decode(output[-256:])
                            ):
                                for index in range(start, len(output)):
                                    if final_answer_visible(
                                        tokenizer.decode(output[len(prompt):index + 1])
                                    ):
                                        output = output[:index + 1]
                                        break
                                completed = True
                                break
                            if stalled_suffix(output):
                                stalled = True
                                break
                        emitted_count = max(0, len(output) - len(prompt) - 1)
                        rounds = emitted_count
                        round_lengths = (
                            {'1': emitted_count} if emitted_count else {}
                        )
                    else:
                        while True:
                            generated = output[len(prompt):]
                            if EOS in generated:
                                completed = True
                                break
                            if (
                                len(output) >= target.context
                                or int(target.positions[slot]) >= target.context - 1
                            ):
                                truncated = True
                                break
                            prediction = target.decode([slot], [output[-1]])[0]
                            if sampling_requested:
                                prediction = sample_token(
                                    target.last_frame.feature('logits').to_numpy(),
                                    output,
                                    args.repetition_penalty,
                                    args.repetition_window,
                                    args.temperature,
                                    args.top_k,
                                    rng,
                                )
                            output.append(int(prediction))
                            emitted_count += 1
                            rounds += 1
                            record_round_lengths(round_lengths, [1])
                            if final_answer_visible(tokenizer.decode(output[-256:])):
                                completed = True
                                break
                            if stalled_suffix(output):
                                stalled = True
                                break
                    elapsed = time.perf_counter() - started
                    generated = output[len(prompt):]
                    if EOS in generated:
                        generated = generated[:generated.index(EOS) + 1]
                    delta = dict(
                        emitted=emitted_count,
                        rounds=rounds,
                        proposed=0,
                        accepted=0,
                    )
                    target.release(slot)
                else:
                    if args.lossy:
                        decoder.set_sampling_seed(args.seed + index)
                    request = SimpleNamespace(
                        slot=decoder.admit(), output=list(prompt), limit=target.context,
                    )
                    prediction = decoder.prefill_batch([request], [prompt], 16)[0]
                    if config.get('sampler') and sampling_requested:
                        prediction = sample_token(
                            target.last_prefill_frame.feature('logits').to_numpy(),
                            prompt,
                            args.repetition_penalty,
                            args.repetition_window,
                            args.temperature,
                            args.top_k,
                            np.random.default_rng(args.seed + index),
                        )
                    request.output.append(int(prediction))
                    before = dict(decoder.stats)
                    started = time.perf_counter()
                    completed = False
                    truncated = False
                    stalled = False
                    round_lengths = {}
                    while True:
                        generated = request.output[len(prompt):]
                        if EOS in generated:
                            completed = True
                            break
                        if (
                            len(request.output) >= target.context
                            or int(target.positions[request.slot]) + 16 > target.context
                        ):
                            truncated = True
                            break
                        emitted = decoder.decode_many([request])[0]
                        if not emitted:
                            truncated = True
                            break
                        request.output.extend(int(token) for token in emitted)
                        record_round_lengths(round_lengths, [len(emitted)])
                        if final_answer_visible(tokenizer.decode(request.output[-256:])):
                            completed = True
                            break
                        if stalled_suffix(request.output):
                            stalled = True
                            break
                    elapsed = time.perf_counter() - started
                    after = dict(decoder.stats)
                    generated = request.output[len(prompt):]
                    if EOS in generated:
                        generated = generated[:generated.index(EOS) + 1]
                    delta = {key: after[key] - before[key] for key in before}
                text = tokenizer.decode(generated)
                predicted, method = extract_answer(text)
                expected = str(int(row['answer']))
                correct = predicted == expected
                record = dict(
                    dataset=row['dataset'], language=row.get('language'),
                    id=row['id'], original_id=row.get('original_id'),
                    answer=expected, predicted=predicted, correct=correct,
                    extraction=method, completed=completed, truncated=truncated,
                    stalled=stalled, round_lengths=round_lengths,
                    emitted=delta['emitted'], rounds=delta['rounds'],
                    proposed=delta['proposed'], accepted=delta['accepted'],
                    prompt_tokens=len(prompt),
                    seconds=elapsed,
                )
                if args.save_text:
                    record['text'] = text
                results.append(record)
                bucket = dataset_totals.setdefault(row['dataset'], dict(
                    prompts=0, correct=0, completed=0, truncated=0, stalled=0,
                    emitted=0, elapsed=0.0, round_lengths={},
                ))
                for target_bucket in (totals, bucket):
                    target_bucket['prompts'] += 1
                    target_bucket['correct'] += int(correct)
                    target_bucket['completed'] += int(completed)
                    target_bucket['truncated'] += int(truncated)
                    target_bucket['stalled'] += int(stalled)
                    target_bucket['emitted'] += delta['emitted']
                    target_bucket['elapsed'] += elapsed
                    for length, count in round_lengths.items():
                        target_bucket['round_lengths'][length] = (
                            target_bucket['round_lengths'].get(length, 0) + count
                        )
                print(
                    'RESULT', args.mode, 'lossy' if args.lossy else ('ar' if is_ar else 'verified'),
                    row['dataset'], row['id'], 'correct', correct,
                    'predicted', predicted, 'expected', expected,
                    'emitted', delta['emitted'], 'seconds', round(elapsed, 3),
                    'completed', completed, 'truncated', truncated, 'stalled', stalled,
                    'extract', method, flush=True,
                )
                Path(args.out).write_text(
                    json.dumps(
                        dict(
                            mode=args.mode, lossy=args.lossy,
                            complete=False, totals=totals,
                            datasets=dataset_totals, results=results,
                        ),
                        ensure_ascii=False,
                    ),
                    encoding='utf-8',
                )
                if not is_ar:
                    decoder.release(request.slot)
        finally:
            if decoder is not None:
                decoder.close()
    def make_summary(complete):
        for bucket in (totals, *dataset_totals.values()):
            bucket['accuracy'] = bucket['correct'] / max(1, bucket['prompts'])
            bucket['tokens_per_second'] = (
                bucket['emitted'] / max(1e-9, bucket['elapsed'])
            )
        return dict(
            mode=args.mode, lossy=args.lossy, adaptive=not is_ar,
            complete=complete,
            target=config['target'],
            program_sha256=config.get('program_sha256'),
            draft=config['draft'],
            certificate=config['certificate'],
            accept_all=args.lossy,
            thinking=args.thinking,
            sampling_requested=dict(
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                repetition_window=args.repetition_window,
                seed=args.seed,
            ),
            sampler=(
                dict(
                    algorithm=('device' if config.get('sampler') else 'host' if sampling_requested else 'argmax'),
                    temperature=args.temperature,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                    repetition_window=args.repetition_window,
                    seed=args.seed,
                )
                if is_ar
                else dict(
                    algorithm='tree-path',
                    temperature=args.temperature,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                    repetition_window=args.repetition_window,
                    seed=args.seed,
                )
                if args.lossy
                else dict(
                    algorithm=('device-sampler' if config.get('sampler') else 'greedy' if args.mode == 'greedy' else 'certificate'),
                    temperature=(args.temperature if config.get('sampler') else 0.0),
                    top_k=(args.top_k if config.get('sampler') else 64 if args.mode in ('ze', 'mze') else None),
                    top_p=(
                        target.program.get('model_options', {}).get('certificate_top_p')
                        if config.get('sampler') and args.mode in ('ze', 'mze')
                        else None
                    ),
                    repetition_penalty=(args.repetition_penalty if config.get('sampler') else 1.0),
                    verified=True,
                )
            ),
            totals=totals, datasets=dataset_totals, results=results,
        )

    summary = make_summary(True)
    Path(args.out).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('AIME_SUMMARY', json.dumps(dict(
        mode=args.mode, lossy=args.lossy, totals=totals, datasets=dataset_totals,
    )), flush=True)
    if recorder is not None:
        recorder.artifact(Path(args.out), 'answer_accuracy.json')
        report_results = []
        for row in results:
            entry = {key: value for key, value in row.items() if key != 'text'}
            entry['case'] = dict(
                batch=1,
                prompt=row['prompt_tokens'],
                generated=row['emitted'],
                dataset=row['dataset'],
                id=row['id'],
            )
            entry['status'] = 'ok'
            report_results.append(entry)
        metadata = {
            key: value for key, value in summary.items()
            if key not in ('results', 'totals', 'datasets')
        }
        metadata.update(
            mode=('ar' if is_ar else 'lossy' if args.lossy else 'verified'),
            configuration=args.mode,
            protocol='answer-accuracy-v1',
            purpose='answer-accuracy',
            model='LiquidAI/LFM3-1.7B',
            runtime='akas',
            provider='hip',
            weight_format='q4_0',
            kv_dtype='float16',
            device=device_info,
            datasets=args.datasets,
            dataset_metrics=dataset_totals,
            totals=totals,
            timing='decode-only emitted tokens / elapsed; prefill and first token excluded',
            stopping=(
                'EOS, final boxed/final-answer phrase, model context ceiling, '
                'or three identical 16/32/64/96-token suffix repeats'
            ),
            answer_extraction='last boxed integer, final-answer phrase, bounded integer fallback',
            **program_identities,
        )
        if config.get('program_sha256'):
            metadata['target_program_sha256'] = config['program_sha256']
        report = dict(
            metadata=metadata,
            results=report_results,
            summary=dict(totals=totals, datasets=dataset_totals),
        )
        recorder.update(
            report,
            final=True,
            status='passed' if results else 'failed',
        )
        print('RECORDED', recorder.id, recorder.directory, flush=True)


if __name__ == '__main__':
    main()