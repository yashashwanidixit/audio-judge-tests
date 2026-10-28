"""Rerun the frozen current signal gates on the entire test pool together."""
import argparse
import collections
import csv
import json
from pathlib import Path
import shutil
import sys
import time
from common import ROOT, inputs, sha256


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-workspace',type=Path,help='Optional local historical detector evidence, used only when its audio hash matches')
    p.add_argument('--evidence',type=Path,help='Portable frozen, hash-bound detector evidence JSONL')
    p.add_argument('--run-name',default='expanded_200_v1')
    args=p.parse_args()
    sys.path.insert(0,str(ROOT/'gate_source'))
    from dpipe import gate as G
    if G.RULE!='gate-v0.4.1' or 'dc_offset' in G.CANDIDATE:raise ValueError('Unexpected gate version')
    snapshot=json.loads((ROOT/'gate_source/SNAPSHOT.json').read_text())
    for name,digest in snapshot['files_sha256'].items():
        if sha256(ROOT/'gate_source/dpipe'/name)!=digest:raise ValueError('Gate snapshot source changed: '+name)
    data=inputs(); refs={r['clip_id']:r for r in map(json.loads,(ROOT/'docs/reference_annotations.jsonl').read_text().splitlines())}
    out=ROOT/'results/quality_gates/runs'/args.run_name
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.jsonl').exists():raise ValueError('Gate run exists; choose a new --run-name to preserve evidence')
    cached={}
    if args.source_workspace:
        for file in [*sorted((args.source_workspace/'quality_gate_listening_20261027/checkpoints').glob('*.jsonl')),
                     *sorted((args.source_workspace/'reject/targeted_checkpoints').glob('*.jsonl'))]:
            for line in file.read_text().splitlines():
                r=json.loads(line);cached[r['clip']]=r
    evidence={};evidence_sources=[];items=[]
    for r in data:
        ref=refs[r['clip_id']]
        items.append(dict(clip=r['clip_id'],path=str(ROOT/r['file']),group=ref['corpus'],recording=ref['recording'],
                          start_s=ref.get('start_s'),end_s=ref.get('end_s'),audio_sha256=r['sha256'],transcript_origin='corpus',transcript_revision=None))
        historical=cached.get(ref['original_clip'])
        if historical and historical['audio_sha256']==r['sha256']:
            ev={key:historical['checks'][name]['value'] for name,key in G.EVIDENCE.items()
                if name in historical['checks'] and historical['checks'][name]['value'] is not None}
            if ev:
                evidence[r['clip_id']]=ev
                evidence_sources.append(dict(clip=r['clip_id'],audio_sha256=r['sha256'],origin='historical hash-matched gate detector evidence',
                                             original_clip=ref['original_clip'],values=ev))
    if args.evidence:
        by_id={r['clip_id']:r for r in data}
        for line in args.evidence.read_text().splitlines():
            frozen=json.loads(line);ident=frozen['clip']
            if ident not in by_id or frozen['audio_sha256']!=by_id[ident]['sha256']:
                raise ValueError('Frozen detector evidence identity mismatch')
            values={k:v for k,v in frozen['values'].items() if k in G.EVIDENCE.values()}
            evidence[ident]=values;evidence_sources.append(frozen)
    (out/'evidence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in evidence_sources))
    (out/'gate_inputs.json').write_text(json.dumps(items,indent=2))
    started=time.time();original=G.measure;counter=0
    def progress(*a,**kw):
        nonlocal counter
        result=original(*a,**kw);counter+=1
        if counter%20==0:print('Gates measured',counter,'/',len(data),flush=True)
        return result
    G.measure=progress
    records=G.run(items,'open_source',evidence=evidence)
    (out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    by_id={r['clip_id']:r for r in data};table=[]
    for record in records:
        item=by_id[record['clip']]
        folder={'pass':'selected','warn':'review','reject':'rejected'}[record['gate']['decision']]
        dest=out/folder/Path(item['file']).name;dest.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT/item['file'],dest)
        if sha256(dest)!=item['sha256'] or record['audio_sha256']!=item['sha256']:raise ValueError('Gate result audio mismatch')
        signal_warn=[name for name,c in record['checks'].items() if name not in G.EVIDENCE and c['class']=='candidate' and c['flag'] in ('warn','unknown')]
        signal_decision='reject' if record['gate']['reasons'] else 'warn' if signal_warn else 'pass'
        coverage={name:('available' if key in evidence.get(record['clip'],{}) else 'missing') for name,key in G.EVIDENCE.items()}
        record['evaluation_scope']=dict(repeat_pool=len(data),cross_pool_repeats='not evaluated',model_evidence=coverage,
                                        transcript_rules='not run; no final annotation supplied',signal_only_decision=signal_decision)
        table.append(dict(clip_id=record['clip'],gate_decision=record['gate']['decision'],signal_only_decision=signal_decision,
                          reasons=';'.join(record['gate']['reasons']),warnings=';'.join(record['gate']['warnings']),
                          missing_model_evidence=';'.join(name for name,value in coverage.items() if value=='missing'),sha256=item['sha256']))
    # Save enriched scope alongside unchanged gate judgments.
    (out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    with (out/'decisions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    summary=dict(rule=G.RULE,clips=len(records),counts=dict(collections.Counter(r['gate']['decision'] for r in records)),
                 signal_only_counts=dict(collections.Counter(r['signal_only_decision'] for r in table)),
                 warnings=dict(collections.Counter(name for r in records for name in r['gate']['warnings'])),
                 model_evidence_available={name:sum(key in evidence.get(r['clip_id'],{}) for r in data) for name,key in G.EVIDENCE.items()},
                 elapsed_s=time.time()-started,source_snapshot_sha256=sha256(ROOT/'gate_source/SNAPSHOT.json'),
                 repeat_pool=len(data),note='Current signal checks rerun on every clip. Existing hash-matched model evidence reused where available; unavailable detectors are explicitly missing, never passed. No new ASR, diarization or music inference. Candidate warnings require review, not rejection.')
    (out/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
