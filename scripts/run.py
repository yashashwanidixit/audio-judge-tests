"""Batch-one audio-only evaluation with resumable, isolated run outputs."""
import argparse
import collections
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
from common import ROOT, MODELS, DESTINATIONS, aggregate, inputs, parse_judgment, sha256, window_bounds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--limit', type=int)
    p.add_argument('--run-name', default='full')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-new-tokens', type=int, default=1024)
    args = p.parse_args()
    if not args.run_name.replace('_', '').replace('-', '').isalnum():
        p.error('--run-name must contain only letters, digits, underscore or hyphen')
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if not 128 <= args.max_new_tokens <= 1536:
        p.error('--max-new-tokens must be 128–1536 to preserve the SALMONN context budget')
    rows = inputs()
    if args.limit:
        rows = rows[:args.limit]
    prompt = (ROOT / 'prompts/judge.txt').read_text()
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    out = ROOT / 'results' / args.model / 'runs' / args.run_name
    if (out / 'run.json').exists() and not args.resume:
        p.error('Run already exists. Use --resume or a new --run-name; existing output is preserved.')
    config = dict(model=args.model, prompt_sha256=prompt_hash,
                  model_lock_sha256=sha256(ROOT / 'models.lock.json'),
                  input_sha256=sha256(ROOT / 'inputs.jsonl'), requested_ids=[r['clip_id'] for r in rows],
                  window_s=20, overlap_s=2, max_new_tokens=args.max_new_tokens,
                  routing_policy='strict-rubric-v1', seed=20261028, context_version='clip-id-v3-prefix')
    if args.resume and (out / 'run.json').exists():
        if json.loads((out / 'run.json').read_text())['config'] != config:
            raise ValueError('Cannot resume with changed prompt, inputs, checkpoints or generation settings')
    for name in [*DESTINATIONS.values(), 'raw', 'records']:
        (out / name).mkdir(parents=True, exist_ok=True)
    (out / 'run.json').write_text(json.dumps(dict(config=config, started_utc=datetime.now(timezone.utc).isoformat()), indent=2))
    started = time.time()
    status_path = out / 'status.json'
    completed = {}

    def update_status(state, error=None):
        for file in sorted((out / 'records').glob('*.json')):
            r = json.loads(file.read_text()); completed[r['clip_id']] = r
        counts = dict(collections.Counter(r['decision'] for r in completed.values()))
        windows = [w for r in completed.values() for w in r.get('windows', [])]
        state_data = dict(model=args.model, state=state, requested=len(rows), recorded=len(completed),
                          counts=counts, elapsed_s=time.time()-started,
                          pending=[r['clip_id'] for r in rows if r['clip_id'] not in completed], error=error,
                          valid_json_windows=sum('model_judgment' in w for w in windows),
                          format_failure_windows=sum('parse_error' in w for w in windows))
        status_path.write_text(json.dumps(state_data, indent=2) + '\n')
        (out / 'results.jsonl').write_text(''.join(json.dumps(completed[r['clip_id']], ensure_ascii=False)+'\n'
                                               for r in rows if r['clip_id'] in completed))
        return state_data

    update_status('loading')
    try:
        import torch
        import soundfile as sf
        import numpy as np
        from scipy.signal import resample_poly
        from math import gcd
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; run this on the A100 80 GB host, not the CPU workstation')
        torch.manual_seed(config['seed'])
        from loaders import load_sq_llm, load_salmonn
        infer = load_sq_llm() if args.model == 'sq_llm' else load_salmonn()
        env = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0),
                   packages={name: importlib.metadata.version(name) for name in ['transformers', 'accelerate', 'soundfile', 'librosa', 'numpy']})
        (out / 'environment.json').write_text(json.dumps(env, indent=2))
        torch.cuda.reset_peak_memory_stats()
        for item in rows:
            old = completed.get(item['clip_id'])
            if args.resume and old and old['decision'] != 'error':
                print(item['clip_id'], 'already recorded; skipping', flush=True)
                continue
            tick = time.time()
            result = dict(item, model=args.model, windows=[])
            try:
                audio, sr = sf.read(ROOT / item['file'], dtype='float32')
                for index, (begin, end) in enumerate(window_bounds(len(audio), sr)):
                    window = dict(start_s=begin/sr, end_s=end/sr)
                    raw_base = out / 'raw' / f'{item["clip_id"]}_{index:02d}'
                    try:
                        divisor = gcd(sr, 16000)
                        segment = resample_poly(audio[begin:end], 16000//divisor, sr//divisor)
                        wav = raw_base.with_suffix('.wav')
                        sf.write(wav, segment, 16000, subtype='PCM_16')
                        context = (f'\nclip_id: {item["clip_id"]}\nSet the JSON clip_id value to exactly "{item["clip_id"]}".\nWindow covers {begin/sr:.3f}–{end/sr:.3f} seconds '
                                   f'of the {item["duration_s"]:.3f}-second original. Issue times are WINDOW-RELATIVE. '
                                   f'This is the original opening: {begin == 0}. Original ending: {end == len(audio)}. '
                                   'Ignore boundary cuts at any artificial internal edge.')
                        # Fixed schema prefix: the known clip_id is written by code, and the model writes the rest.
                        prefix = f'{{"clip_id": "{item["clip_id"]}", "decision": "'
                        text = infer(wav, prompt + context, args.max_new_tokens, prefix)
                        raw_base.with_suffix('.txt').write_text(text)
                        window['raw_file'] = str(raw_base.with_suffix('.txt').relative_to(ROOT))
                        try:
                            judgment, route, warning = parse_judgment(text, item['clip_id'], (end-begin)/sr)
                            window.update(decision=route, model_judgment=judgment, validation_warning=warning)
                        except Exception as exc:
                            window.update(decision='review', parse_error=f'{type(exc).__name__}: {exc}')
                    except Exception as exc:
                        window.update(decision='error', error=f'{type(exc).__name__}: {exc}')
                    result['windows'].append(window)
                result['decision'] = aggregate(result['windows'])
                result['assessed_full_audio'] = not any(w['decision'] == 'error' for w in result['windows'])
            except Exception as exc:
                result.update(decision='error', assessed_full_audio=False, error=f'{type(exc).__name__}: {exc}')
            result['elapsed_s'] = time.time()-tick
            result['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated()/2**30
            destination = out / DESTINATIONS[result['decision']] / Path(item['file']).name
            # A retry may change an earlier error into a successful classification.
            for folder in DESTINATIONS.values():
                previous = out / folder / destination.name
                if previous.exists() and previous != destination:
                    if sha256(previous) != item['sha256']:
                        raise RuntimeError('Refusing to replace an unexpected result audio file')
                    previous.unlink()
            shutil.copy2(ROOT / item['file'], destination)
            if sha256(destination) != item['sha256']:
                raise RuntimeError('Copied result audio does not match input')
            record_path = out / 'records' / f'{item["clip_id"]}.json'
            temporary = record_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            temporary.replace(record_path)
            update_status('running')
            print(item['clip_id'], '->', DESTINATIONS[result['decision']], f'({result["elapsed_s"]:.1f}s)', flush=True)
        state = update_status('complete')
        if state['counts'].get('error', 0):
            update_status('partial', 'One or more inference errors; retry with --resume after fixing the cause.')
            return 1
        print(json.dumps(state, indent=2), flush=True)
        return 0
    except BaseException as exc:
        update_status('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
