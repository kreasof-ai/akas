"""SealKV BOS/chat numerical probe against retained three-way references."""
import json
from pathlib import Path

import numpy as np

from akas.benchmarking.history import Recorder

root = Path('/home/sagemaker-user/akas')
reference = Path(
    'build/benchmark-archive/8ce8c3da31b2c74f0cd757be3bf152b2e25bc239/'
    'benchmarks/runs/20261101113717922004-dcb7262b'
)
bundle = root / 'build/lfm25-sealkv-final'
checkpoint = root / 'build/checkpoints/lfm2.5-24b-a2b-fp8'
references = {
    name: json.loads((reference / f'{name}_results.json').read_text())
    for name in ('vllm', 'sglang', 'akas')
}
metadata = dict(
    runtime='akas',
    purpose='numerical-qualification',
    provider='cuda',
    target='sm_89',
    model='LiquidAI/LFM2.5-24B-A2B-FP8',
    weight_format='fp8',
    kv_dtype='sealkv',
    bundle=str(bundle),
    reference_run_id='20261101113717922004-dcb7262b',
    qualified_akas_run_id='20261211201726483776-72ed26aa',
)
rec = Recorder(
    root / 'benchmarks',
    metadata,
    kind='qualification',
    change='Probe SealKV BOS and chat first-token agreement against retained vLLM, SGLang and FP16 AKAS references',
)
rec.artifact(Path(__file__), 'probe.py')
results = {}
logits = {}
summary = {}
status = 'passed'
try:
    import tensor
    from akas.models.lfm2.model import LFM2MoE

    with tensor.Device(provider='cuda') as device:
        metadata['device'] = device.info
        with LFM2MoE(
            checkpoint,
            bundle,
            device,
            checkpoint_options={'tokenizer': False},
        ) as model:
            for family in ('nobos', 'bos', 'chat'):
                rows = []
                for row in references['akas'][family]:
                    slot = model.admit()
                    try:
                        predicted = model.prefill(
                            [slot], [row['tokens']], chunk=256
                        )[0]
                        values = (
                            model.last_frame.feature('logits')
                            .to_numpy()
                            .reshape(-1)
                        )
                    finally:
                        model.release(slot)
                    key = f'{family}_{row["index"]}'
                    logits[key] = values
                    item = dict(
                        index=row['index'],
                        text=row['text'],
                        tokens=row['tokens'],
                        first_token=int(predicted),
                        argmax_logit=int(values.argmax()),
                    )
                    rows.append(item)
                    print(family, item['index'], item['first_token'], flush=True)
                results[family] = rows
    for family in ('nobos', 'bos', 'chat'):
        for name in ('vllm', 'sglang'):
            expected = {
                row['index']: row['first_token']
                for row in references[name][family]
            }
            agreed = sum(
                row['first_token'] == expected[row['index']]
                for row in results[family]
            )
            summary[f'{family}_{name}_first_token_agreement'] = (
                f'{agreed}/{len(results[family])}'
            )
        rms = []
        for row in results[family]:
            key = f'{family}_{row["index"]}'
            actual = logits[key].astype(np.float64)
            expected = np.load(reference / 'vllm_logits.npz')[key].astype(np.float64)
            rms.append(float(np.sqrt(np.mean((actual - expected) ** 2))))
        summary[f'{family}_mean_logit_rms_vs_vllm'] = float(np.mean(rms))
        if family in ('bos', 'chat'):
            for name in ('vllm', 'sglang'):
                expected = {
                    row['index']: row['first_token']
                    for row in references[name][family]
                }
                if any(
                    row['first_token'] != expected[row['index']]
                    for row in results[family]
                ):
                    status = 'failed'
    arrays = root / 'build/sealkv-numerical-probe.npz'
    np.savez(arrays, **logits)
    rec.artifact(arrays, 'sealkv_logits.npz')
    report = root / 'build/sealkv-numerical-probe.json'
    report.write_text(json.dumps(dict(results=results, summary=summary), indent=2) + '\n')
    rec.artifact(report, 'sealkv_results.json')
    metadata['summary'] = summary
    metadata['qualification_status'] = status
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)
    record = rec.update(
        dict(metadata=metadata, results=[]), final=True, status=status
    )
    print('RUN', rec.id, record['status'], flush=True)
except BaseException:
    rec.update(dict(metadata=metadata, results=[]), final=True, status='failed')
    raise