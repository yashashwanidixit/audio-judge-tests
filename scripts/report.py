"""Verify partitioned outputs and create a cross-model comparison CSV."""
import argparse
import collections
import csv
import json
from common import ROOT, MODELS, DESTINATIONS, inputs, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-name', default='full')
    p.add_argument('--require-valid', action='store_true', help='Fail smoke check unless both models produced at least one valid judgment')
    args = p.parse_args()
    rows = inputs()
    summary, predictions = {}, {}
    for model in MODELS:
        directory = ROOT / 'results' / model / 'runs' / args.run_name
        predictions[model] = {}
        log = directory / 'results.jsonl'
        if not log.exists():
            summary[model] = {'state': 'not_run', 'recorded': 0, 'pending': len(rows)}
            continue
        records = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if len({r['clip_id'] for r in records}) != len(records):
            raise ValueError('Duplicate result records')
        known = {r['clip_id']: r for r in rows}
        for record in records:
            expected = known[record['clip_id']]
            if record['sha256'] != expected['sha256']:
                raise ValueError('Result identity mismatch')
            folder = DESTINATIONS[record['decision']]
            name = record['file'].split('/')[-1]
            destination = directory / folder / name
            if sha256(destination) != expected['sha256']:
                raise ValueError('Result copy hash mismatch')
            for other in DESTINATIONS.values():
                if other != folder and (directory / other / name).exists():
                    raise ValueError('A clip appears in multiple decision folders')
            predictions[model][record['clip_id']] = record['decision']
        expected_files = {record['file'].split('/')[-1] for record in records}
        observed_files = {f.name for folder in DESTINATIONS.values() for f in (directory / folder).glob('*.wav')}
        if expected_files != observed_files:
            raise ValueError('Decision folders contain missing or unrecorded WAVs')
        summary[model] = dict(recorded=len(records), counts=dict(collections.Counter(r['decision'] for r in records)),
                              pending=len(rows)-len(records), verified_audio_copies=True,
                              valid_json_windows=sum('model_judgment' in w for r in records for w in r.get('windows', [])),
                              format_failure_windows=sum('parse_error' in w for r in records for w in r.get('windows', [])))
    target = ROOT / 'results' / f'comparison_{args.run_name}.csv'
    with target.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['clip_id', 'sha256', *MODELS])
        writer.writeheader()
        writer.writerows(dict(clip_id=r['clip_id'], sha256=r['sha256'], **{
            model: predictions[model].get(r['clip_id'], 'pending') for model in MODELS}) for r in rows)
    (ROOT / 'results' / f'summary_{args.run_name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print('Comparison:', target)
    if args.require_valid and any(summary[m].get('valid_json_windows', 0) == 0 for m in MODELS):
        raise SystemExit('Smoke check failed: at least one model produced no valid rubric JSON. Inspect raw responses before the full run.')


if __name__ == '__main__':
    main()
