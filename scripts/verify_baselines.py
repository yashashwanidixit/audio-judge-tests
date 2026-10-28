"""Verify full-pool gate/NISQA execution, window coverage and classified copies."""
import argparse
import collections
import json
from pathlib import Path
from common import ROOT, inputs, sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-name',default='expanded_200_v1');args=p.parse_args()
    rows=inputs();expected={r['clip_id']:r for r in rows}
    original=[json.loads(l) for l in (ROOT/'datasets/original_47/inputs.jsonl').read_text().splitlines()]
    if rows[:47]!=original:raise ValueError('Original clips or assignments changed')
    report={}
    for model in ['quality_gates','nisqa']:
        folder=ROOT/'results'/model/'runs'/args.run_name
        records=[json.loads(l) for l in (folder/'results.jsonl').read_text().splitlines()]
        ids=[r['clip'] if model=='quality_gates' else r['clip_id'] for r in records]
        if len(ids)!=len(expected) or set(ids)!=set(expected):raise ValueError('Incomplete/duplicated results: '+model)
        for ident,record in zip(ids,records):
            row=expected[ident]
            if model=='quality_gates':
                if record['audio_sha256']!=row['sha256']:raise ValueError('Gate identity mismatch')
                if record['evaluation_scope']['repeat_pool']!=len(rows):raise ValueError('Wrong gate comparison pool')
                decision=record['gate']['decision']
                destination={'pass':'selected','warn':'review','reject':'rejected'}[decision]
            else:
                if record['sha256']!=row['sha256'] or not record['assessed_full_audio']:raise ValueError('Incomplete NISQA audio')
                decision=record['decision'];destination={'accept':'selected','reject':'rejected','review':'review','error':'errors'}[decision]
                last=0
                for window in record['windows']:
                    if not 0<=window['start_s']<=last+.001 or window['end_s']<window['start_s']:raise ValueError('NISQA coverage gap')
                    last=max(last,window['end_s'])
                if abs(last-row['duration_s'])>.001:raise ValueError('NISQA did not cover the ending')
            name=Path(row['file']).name
            for location in ['selected','review','rejected','errors']:
                f=folder/location/name
                if location==destination:
                    if sha256(f)!=row['sha256']:raise ValueError('Classified copy changed')
                elif f.exists():raise ValueError('Duplicate decision-folder membership')
        counts=collections.Counter((r['gate']['decision'] if model=='quality_gates' else r['decision']) for r in records)
        report[model]=dict(verified_clips=len(records),counts=dict(counts))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
