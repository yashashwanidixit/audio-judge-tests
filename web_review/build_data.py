"""Import real audio decisions without treating missing/invalid results as rejection."""
import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
MODELS=[('quality_gates','Current quality gates','Fresh gate-v0.4.1 signal checks on all 200 clips. Speech-language, diarization and music models were not run; accepted means these executable checks passed.'),
        ('nisqa','NISQA','Provisional acoustic-score thresholds, not full usability certification.'),
        ('gemini','Gemini','Audio judgments imported from your Gemini result files.'),
        ('sq_llm','SQ-LLM','Specialist speech-quality model.'),
        ('salmonn_sqa','SALMONN-SQA','Specialist speech-quality model.')]
ALIASES={'accept':'accepted','accepted':'accepted','selected':'accepted','pass':'accepted','keep':'accepted',
         'reject':'rejected','rejected':'rejected','drop':'rejected','fail':'rejected',
         'warn':'review','review':'review','needs_review':'review','uncertain':'review','error':'error','failed':'error'}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    if path.suffix=='.csv':return list(csv.DictReader(path.open()))
    if path.suffix=='.jsonl':return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    value=json.loads(path.read_text())
    if isinstance(value,list):return value
    for key in ['results','clips','records']:
        if isinstance(value.get(key),list):return value[key]
    if isinstance(value,dict) and (value.get('clip_id') or value.get('clip')):return [value]
    return []


def clip_id(row):
    value=row.get('clip_id') or row.get('clip') or row.get('id') or row.get('file') or row.get('filename') or ''
    match=re.search(r'clip_\d+',str(value))
    return match.group() if match else str(value)


def normalized(row,model,source):
    gate=row.get('gate') or {}
    native=gate.get('decision') if model=='quality_gates' else row.get('decision') or row.get('status') or row.get('verdict')
    status=ALIASES.get(str(native).lower(),'unavailable')
    details=[];issues=[]
    if model=='quality_gates':
        details=[{'label':key.replace('_',' '),'value':', '.join(map(str,gate.get(key,[]))) or 'None'} for key in ['reasons','warnings','not_run']]
        scope=row.get('evaluation_scope',{})
        missing=[k for k,v in scope.get('model_evidence',{}).items() if v=='missing']
        if missing:details.append({'label':'Missing evidence','value':', '.join(missing)})
        reason='; '.join(gate.get('reasons',[]) or gate.get('warnings',[])) or 'Passed the checks that ran.'
        if scope.get('signal_only_decision'):details.append({'label':'Signal checks only','value':scope['signal_only_decision']})
    else:
        reason=row.get('rationale') or row.get('reason') or row.get('error') or ''
        for key in ['mean_window_mos','minimum_window_mos','policy','scope']:
            if row.get(key) is not None:details.append({'label':key.replace('_',' '),'value':row[key]})
        for part in row.get('windows',[]):
            j=part.get('model_judgment') or part.get('judgment') or {}
            if j:
                details.append({'label':f'Window {part.get("start_s",0):.1f}–{part.get("end_s",0):.1f}s',
                    'value':f'Model answer: {j.get("decision","not supplied")}. Saved window result: {part.get("decision","not supplied")}. '+str(j.get('reason') or j.get('rationale') or '')})
                if j.get('audio_access') is False:details.append({'label':'Audio access reported by model','value':'Not confirmed by the model; the saved decision remains review.'})
            if part.get('validation_warning'):details.append({'label':'Why it needs review','value':str(part['validation_warning']).replace('_',' ')})
            if part.get('parse_error'):details.append({'label':'Response format','value':part['parse_error']})
            for issue in j.get('issues',[]):
                start=issue.get('start_s');end=issue.get('end_s');offset=part.get('start_s',0)
                issues.append(dict(category=issue.get('category'),start_s=None if start is None else offset+start,
                                   end_s=None if end is None else offset+end,
                                   evidence=issue.get('evidence') or issue.get('description') or '',
                                   heard_words=issue.get('heard_words') or issue.get('heard_fragment')))
        if model=='nisqa' and not reason:reason='Acoustic-score decision under the provisional NISQA policy.'
        if not reason:reason='Imported model decision. Open the source file for the complete response.'
    return dict(status=status,native_status=native,reason=str(reason),details=details,issues=issues,source=source)


def build(root=ROOT):
    inputs=read_rows(root/'inputs.jsonl');ids={r['clip_id']:r for r in inputs}
    for row in inputs:
        audio=(root/row['file']).resolve()
        if not audio.is_relative_to((root/'audio').resolve()) or digest(audio)!=row['sha256']:
            raise ValueError('Input audio identity mismatch: '+row['clip_id'])
    refs={r['clip_id']:r for r in read_rows(root/'docs/reference_annotations.jsonl')}
    config=json.loads((root/'web_review/sources.json').read_text())
    records={key:{} for key,_,_ in MODELS};sources={};notices=[];rejected_imports=[]
    for model,label,description in MODELS:
        candidates=[]
        directory=root/'results'/model
        for base in [directory,root/model]:
            if base.exists():
                for name in ['results.jsonl','results.json','decisions.csv','results.csv']:
                    candidates.extend(base.rglob(name))
        candidates.extend(root/f'{model}_results{suffix}' for suffix in ['.jsonl','.json','.csv'] if (root/f'{model}_results{suffix}').is_file())
        candidates=[p for p in candidates if not any(term in str(p.relative_to(root)).lower() for term in ['cpu_preflight','smoke','preflight_check'])]
        if model in ('quality_gates','nisqa'):
            filename='gate_results.jsonl' if model=='quality_gates' else 'nisqa_results.jsonl'
            candidates.extend((root/'baselines').glob('*/'+filename))
        loaded=[]
        for path in sorted(set(candidates)):
            try:
                rows=read_rows(path);valid={}
                for row in rows:
                    ident=clip_id(row)
                    if ident not in ids:continue
                    claim=row.get('audio_sha256') or row.get('sha256')
                    if claim and claim!=ids[ident]['sha256']:
                        rejected_imports.append({'file':str(path.relative_to(root)),'clip_id':ident,'reason':'audio hash mismatch'});continue
                    item=normalized(row,model,str(path.relative_to(root)))
                    if item['status']=='unavailable':continue
                    item['identity_check']='hash matched' if claim else 'clip ID matched; no result hash supplied'
                    valid[ident]=item
                if valid:loaded.append((len(valid),path.stat().st_mtime,str(path.relative_to(root)),valid))
            except (ValueError,TypeError,KeyError) as exc:
                notices.append(f'Could not import {path.relative_to(root)}: {exc}')
        preferred=config.get('preferred_runs',{}).get(model)
        if preferred:
            chosen=next((entry for entry in loaded if entry[2]==preferred),None)
            if chosen:
                _,_,source,values=chosen;records[model]=values;sources[model]=source
            else:
                notices.append(f'The configured {label} run is missing or invalid. Previous runs were not substituted.')
        elif loaded:
            # Prefer broad completed runs over a later partial run; choose newest on equal coverage.
            count,_,source,values=max(loaded,key=lambda x:(x[0],x[1]))
            records[model]=values;sources[model]=source
        # Explicitly named folder layouts can supply missing clip decisions.
        if preferred:continue
        for base in [directory,root/model]:
            for name,status in [('accepted','accepted'),('selected','accepted'),('rejected','rejected'),('review','review')]:
                if not (base/name).is_dir():continue
                for path in sorted((base/name).glob('clip_*.wav')):
                    ident=path.stem
                    if ident not in ids or digest(path)!=ids[ident]['sha256']:continue
                    if ident not in records[model]:
                        records[model][ident]=dict(status=status,native_status=name,reason='Imported from a model-named decision folder.',
                            details=[],issues=[],source=str(path.relative_to(root)),identity_check='audio-copy hash matched')
                        sources.setdefault(model,str(base.relative_to(root)))
    folder_model=config.get('folder_labels_model')
    if folder_model not in (None,'gemini','sq_llm','salmonn_sqa'):raise ValueError('Unknown folder_labels_model')
    if any((root/name).is_dir() for name in ['accepted','rejected']):
        folder_reasons={}
        readme=root/'rejected/README.md'
        if readme.exists():
            for line in readme.read_text().splitlines():
                match=re.search(r'clip_\d+',line)
                parts=[part.strip() for part in line.split('|')]
                if match and len(parts)>=6:
                    folder_reasons[match.group()]=f'{parts[3]}: {parts[4]}'
        key=folder_model or 'imported_labels'
        records.setdefault(key,{})
        for folder,status in [('accepted','accepted'),('rejected','rejected'),('review','review')]:
            for path in sorted((root/folder).glob('clip_*.wav')):
                ident=path.stem
                if ident not in ids:continue
                if digest(path)!=ids[ident]['sha256']:
                    rejected_imports.append(dict(file=str(path.relative_to(root)),clip_id=ident,reason='audio-copy hash mismatch'));continue
                value=dict(status=status,native_status=folder,reason='Imported from the supplied decision folder. Model attribution '+('confirmed.' if folder_model else 'has not been confirmed.'),
                           details=[],issues=[],source=str(path.relative_to(root)),identity_check='audio-copy hash matched')
                if ident in folder_reasons:value['reason']=folder_reasons[ident]
                old=records[key].get(ident)
                if old and old['status']!=status:
                    notices.append(f'Conflicting {key} decisions for {ident}; the structured result is retained.')
                else:records[key][ident]=value
        sources[key]='Top-level accepted/, rejected/ and review/ folders'
        if folder_model is None:notices.append('The original 47 folder labels have no recorded model name. They are shown separately until Gemini attribution is confirmed.')
    models=[]
    definitions=MODELS+([('imported_labels','Imported labels','Model attribution not yet confirmed; folder labels are not assumed to be Gemini.')] if 'imported_labels' in records else [])
    for key,label,note in definitions:
        counts=collections.Counter(v['status'] for v in records[key].values())
        models.append(dict(id=key,name=label,note=note,source=sources.get(key),available=len(records[key]),
                           counts={status:counts.get(status,0) for status in ['accepted','rejected','review','error']},missing=len(inputs)-len(records[key])))
    clips=[]
    for row in inputs:
        ref=refs.get(row['clip_id'],{})
        results={key:records[key].get(row['clip_id'],dict(status='unavailable',reason='No result for this clip was found in the supplied files.',details=[],issues=[],source=None)) for key,_,_ in definitions}
        decisive={r['status'] for r in results.values() if r['status'] in ('accepted','rejected')}
        clips.append(dict(id=row['clip_id'],audio=row['file'],duration=row['duration_s'],sha256=row['sha256'],
                          corpus=ref.get('corpus') or 'Unknown source',cohort=ref.get('cohort') or 'original_47',
                          split=row.get('split'),disagreement=len(decisive)>1,results=results))
    return dict(generated_at=datetime.now(timezone.utc).isoformat(),clips=clips,models=models,notices=notices,
                rejected_imports=rejected_imports,total_duration=sum(c['duration'] for c in clips),
                disagreement_count=sum(c['disagreement'] for c in clips))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'web_review/data.json');p.add_argument('--static-dir',type=Path);args=p.parse_args()
    data=build();args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
    if args.static_dir:
        args.static_dir.mkdir(parents=True,exist_ok=True)
        for name in ['index.html','app.js','style.css']:shutil.copy2(ROOT/'web_review'/name,args.static_dir/name)
        shutil.copy2(args.output,args.static_dir/'data.json')
        (args.static_dir/'audio').mkdir(exist_ok=True)
        for clip in data['clips']:shutil.copy2(ROOT/clip['audio'],args.static_dir/clip['audio'])
    print(json.dumps({'clips':len(data['clips']),'models':[{k:m[k] for k in ['id','available','missing','counts']} for m in data['models']],
                      'notices':data['notices'],'rejected_imports':len(data['rejected_imports'])},indent=2))


if __name__=='__main__':main()
