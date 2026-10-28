"""Add a reproducible challenge sample from the original local Hindi audio stores."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import wave
from common import ROOT, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--source-workspace', type=Path, required=True)
    p.add_argument('--total', type=int, default=200)
    args = p.parse_args()
    if args.total != 200:
        p.error('This version freezes a 200-clip challenge; change the sampling design explicitly for other totals.')
    seed = 20261028
    rng = random.Random(seed)
    base = ROOT / 'datasets/original_47'
    original = [json.loads(l) for l in (base/'inputs.jsonl').read_text().splitlines()]
    refs = [json.loads(l) for l in (base/'reference_annotations.jsonl').read_text().splitlines()]
    if len(original) != 47:
        raise ValueError('Expected frozen original 47-clip manifest')
    historical = {}
    for f in [*sorted((args.source_workspace/'quality_gate_listening_20261027/checkpoints').glob('*.jsonl')),
              *sorted((args.source_workspace/'reject/targeted_checkpoints').glob('*.jsonl'))]:
        for line in f.read_text().splitlines():
            row = json.loads(line); historical[row['clip']] = row
    pool = {}
    for file in sorted((args.data_root/'scoring').glob('*/clips.jsonl')):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            key = file.parent.name+'__'+r['id']
            pool[key] = dict(original_clip=key, source_path=str(file.parent/r['audio']), corpus=r['source']['corpus'],
                             recording=f"{r['source']['corpus']}:{r['source']['source_file']}",
                             start_s=r['source'].get('start'), end_s=r['source'].get('end'),
                             duration_s=float(r['duration']), sha256=r.get('sha256'),
                             transcript_origin=(r.get('draft') or {}).get('origin', 'unknown'),
                             prior_human_second_voice=None, prior_human_text_matches=None, prior_listening_note=None)
    for r in csv.DictReader((args.data_root/'listening227/labels_gate.csv').open()):
        key = 'listen__'+r['clip']
        file = args.data_root/'listening227/audio24k'/f'{r["clip"]}.wav'
        with wave.open(str(file)) as w:duration=w.getnframes()/w.getframerate()
        old = historical.get(key, {})
        pool[key] = dict(original_clip=key, source_path=str(file), corpus=r['group'],
                         recording=r.get('recording') or r['clip'], start_s=old.get('start_s'), end_s=old.get('end_s'),
                         duration_s=duration, sha256=sha256(file), transcript_origin=r.get('origin', 'unknown'),
                         prior_human_second_voice=r.get('second_voice'), prior_human_text_matches=r.get('text_matches'),
                         prior_listening_note=None)

    selected = []
    used = {r['sha256'] for r in original}
    originals_by_id = {r['clip_id']:r for r in original}
    for ref in refs:
        item = pool.get(ref['original_clip'])
        if item is None or sha256(item['source_path']) != ref['sha256']:
            raise ValueError('Original source unavailable or changed: '+ref['original_clip'])
        selected.append(dict(item, **originals_by_id[ref['clip_id']], selection_bucket=ref['selection_bucket'], cohort='original_47'))
    additions = []

    def add(key, bucket):
        r = pool[key]
        if r['sha256'] in used or not 2 <= r['duration_s'] <= 60:
            return False
        file = Path(r['source_path'])
        if not file.exists() or sha256(file) != r['sha256']:
            return False
        with wave.open(str(file)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (24000,1,2):
                return False
        used.add(r['sha256']); additions.append(dict(r, selection_bucket=bucket, cohort='added_153'))
        return True

    listening = [k for k in sorted(pool) if k.startswith('listen__') and pool[k]['duration_s']>5]
    rng.shuffle(listening)
    listening.sort(key=lambda k:pool[k]['prior_human_second_voice']!='yes')
    for key in listening:
        add(key, 'additional_prior_second_voice' if pool[key]['prior_human_second_voice']=='yes' else 'additional_listening_control')
        if len(additions)==24:break
    if len(additions)!=24:raise ValueError('Insufficient additional listening clips')
    candidate_gates=['clipping','inner_silence','low_level','muffled','hum','looped','repeat','repeat_part']
    by_gate={g:[] for g in candidate_gates}
    for key in sorted(pool):
        r=historical.get(key,{})
        if pool[key]['duration_s']>5:
            for gate in candidate_gates:
                if r.get('checks',{}).get(gate,{}).get('flag') in ('warn','fail'):by_gate[gate].append(key)
    before=len(additions)
    while len(additions)<before+16 and any(by_gate.values()):
        for gate in candidate_gates:
            if by_gate[gate]:add(by_gate[gate].pop(0),'historical_'+gate+'_challenge')
            if len(additions)==before+16:break
    if len(additions)!=40:raise ValueError('Insufficient historical warning challenges')
    short=[k for k in sorted(pool) if 2<=pool[k]['duration_s']<5]
    rng.shuffle(short)
    for key in short:
        add(key,'natural_short_clip_hard_gate_challenge')
        if len(additions)==48:break
    if len(additions)!=48:raise ValueError('Insufficient short clips')
    groups=collections.defaultdict(list)
    for key in sorted(pool):
        if not key.startswith('listen__') and pool[key]['duration_s']>5:groups[pool[key]['corpus']].append(key)
    for values in groups.values():rng.shuffle(values)
    while len(additions)<153 and any(groups.values()):
        for group in sorted(groups):
            while groups[group]:
                key=groups[group].pop()
                if add(key,'corpus_stratified_random'):break
            if len(additions)==153:break
    if len(additions)!=153:raise ValueError('Insufficient unique source clips')
    rng.shuffle(additions)
    splits={r['recording']:r['split'] for r in selected}
    for index,item in enumerate(additions,48):
        clip=f'clip_{index:03d}'
        file=f'audio/{clip}.wav'
        shutil.copy2(item['source_path'],ROOT/file)
        if sha256(ROOT/file)!=item['sha256']:raise ValueError('Copy identity mismatch')
        split=splits.setdefault(item['recording'],'dev' if int(hashlib.sha256((str(seed)+str(item['recording'])).encode()).hexdigest(),16)%3==0 else 'heldout')
        selected.append(dict(item,clip_id=clip,file=file,split=split))
    fields=['clip_id','file','split','duration_s','sha256']
    (ROOT/'inputs.jsonl').write_text(''.join(json.dumps({k:r[k] for k in fields})+'\n' for r in selected))
    ref_fields=['clip_id','file','sha256','original_clip','corpus','recording','start_s','end_s','selection_bucket','cohort',
                'prior_human_second_voice','prior_human_text_matches','prior_listening_note']
    (ROOT/'docs/reference_annotations.jsonl').write_text(''.join(json.dumps({k:r.get(k) for k in ref_fields},ensure_ascii=False)+'\n' for r in selected))
    local=ROOT/'runtime';local.mkdir(exist_ok=True)
    (local/'expanded_sources.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    existing=list(csv.DictReader((ROOT/'human_review.csv').open()))
    existing_ids={r['clip_id'] for r in existing}
    with (ROOT/'human_review.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(existing[0]),lineterminator='\n');writer.writeheader();writer.writerows(existing)
        writer.writerows({k:r[k] for k in ['clip_id','sha256','split']} for r in selected if r['clip_id'] not in existing_ids)
    summary=dict(version='expanded_200_v1',seed=seed,clip_count=len(selected),original_clips_retained=47,added=153,
                 duration_s=sum(r['duration_s'] for r in selected),
                 corpora=dict(collections.Counter(r['corpus'] for r in selected)),
                 selection_buckets=dict(collections.Counter(r['selection_bucket'] for r in selected)),
                 splits=dict(collections.Counter(r['split'] for r in selected)),
                 note='Purposive challenge expansion with a random corpus-stratified component; not a production prevalence sample. Includes eight real clips under 5 seconds to test hard gates. No synthetic damage or selection based on new gate/NISQA outcomes.')
    (ROOT/'dataset.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
