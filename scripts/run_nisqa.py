"""CPU NISQA baseline on every clip, after a matching quality-gate run."""
import argparse
import collections
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time
from common import ROOT, inputs, sha256, window_bounds

sys.path.insert(0,str(ROOT/'runtime/pydeps'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runtime/mpl'))
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'runtime/numba'))
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-name',default='expanded_200_v1')
    p.add_argument('--gate-run',default='expanded_200_v1')
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    data=inputs()
    gate_path=ROOT/'results/quality_gates/runs'/args.gate_run/'results.jsonl'
    gates={r['clip']:r for r in map(json.loads,gate_path.read_text().splitlines())}
    if set(gates)!={r['clip_id'] for r in data}:
        raise ValueError('Complete gate results for the identical input set are required before NISQA')
    for r in data:
        if gates[r['clip_id']]['audio_sha256']!=r['sha256']:raise ValueError('Gate input hash mismatch')
    if args.limit:data=data[:args.limit]
    out=ROOT/'results/nisqa/runs'/args.run_name
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.jsonl').exists():raise ValueError('NISQA run exists; use another --run-name')
    for name in ['selected','rejected','review','errors']:(out/name).mkdir(exist_ok=True)
    import torch
    import soundfile as sf
    import pandas as pd
    import math
    torch.set_num_threads(2)
    vendor=ROOT/'vendor/NISQA';sys.path.insert(0,str(vendor))
    checkpoint=(vendor/'weights/nisqa.tar').resolve()
    digest=sha256(checkpoint)
    expected='7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c'
    if digest!=expected:raise ValueError('NISQA checkpoint differs from the pinned v2 model')
    original_load=torch.load
    def trusted_load(path,*a,**kw):
        if isinstance(path,(str,Path)) and Path(path).resolve()==checkpoint:kw['weights_only']=False
        return original_load(path,*a,**kw)
    torch.load=trusted_load
    from nisqa.NISQA_model import nisqaModel
    from nisqa import NISQA_lib as NL
    policy=dict(id='nisqa-acoustic-pilot-v2-48khz',window_s=6,overlap_s=3,analysis_sample_rate=48000,
                selection='mean window MOS >=3.5 and every window MOS >=3.0',
                rejection='any window MOS <2.0',review='otherwise',
                scope='Uncalibrated acoustic quality proxy only. Not speaker, language or verbatim-intelligibility certification.',
                preprocessing='Official NISQA mel preprocessing with ms_sr explicitly set to 48000 to cover its 20 kHz mel range; resampling adds no genuine source bandwidth. Original WAVs unchanged.',
                difference_from_old_47_run='Earlier local baseline used native 24 kHz and emitted empty-mel-filter warnings; these v2 scores should not be treated as identical preprocessing.')
    (out/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    (out/'environment.json').write_text(json.dumps(dict(torch=torch.__version__,device='cpu',checkpoint_sha256=digest,
        source_commit=__import__('subprocess').check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip(),
        input_manifest_sha256=sha256(ROOT/'inputs.jsonl'),gate_results_sha256=sha256(gate_path)),indent=2)+'\n')
    temp=ROOT/'runtime/nisqa_windows';temp.mkdir(exist_ok=True)
    model=None;records=[];started=time.time()
    metrics=['mos_pred','noi_pred','dis_pred','col_pred','loud_pred']
    with (out/'results.jsonl').open('w') as log:
        for item in data:
            tick=time.time();gate=gates[item['clip_id']]
            result=dict(item,model='NISQA v2 nisqa.tar',policy=policy['id'],
                        gate_decision=gate['gate']['decision'],signal_gate_decision=gate['evaluation_scope']['signal_only_decision'],
                        scope='acoustic_quality_only')
            try:
                audio,sr=sf.read(ROOT/item['file'])
                bounds=window_bounds(len(audio),sr,width_s=6,overlap_s=3)
                files=[]
                for i,(begin,end) in enumerate(bounds):
                    path=temp/f'{item["clip_id"]}_{i:03d}.wav'
                    sf.write(path,audio[begin:end],sr,subtype='PCM_16');files.append(str(path))
                if model is None:
                    model=nisqaModel(dict(mode='predict_file',pretrained_model=str(checkpoint),deg=files[0],
                        output_dir=None,tr_bs_val=1,tr_num_workers=0,tr_parallel=False,ms_channel=None,ms_max_segments=None,ms_sr=48000))
                ds=NL.SpeechQualityDataset(pd.DataFrame({'deg':files}),df_con=None,data_dir='',filename_column='deg',mos_column='predict_only',
                    seg_length=model.args['ms_seg_length'],max_length=None,to_memory=None,to_memory_workers=None,
                    seg_hop_length=model.args['ms_seg_hop_length'],transform=None,ms_n_fft=model.args['ms_n_fft'],
                    ms_hop_length=model.args['ms_hop_length'],ms_win_length=model.args['ms_win_length'],ms_n_mels=model.args['ms_n_mels'],
                    ms_sr=48000,ms_fmax=model.args['ms_fmax'],ms_channel=None,double_ended=False,dim=True,filename_column_ref=None)
                with torch.inference_mode():NL.predict_dim(model.model,ds,1,model.dev,num_workers=0)
                windows=[]
                for (_,scores),(begin,end) in zip(ds.df.iterrows(),bounds):
                    values={name:float(scores[name]) for name in metrics}
                    if not all(math.isfinite(v) for v in values.values()):raise ValueError('Non-finite score')
                    windows.append(dict(start_s=begin/sr,end_s=end/sr,**values))
                mos=[w['mos_pred'] for w in windows];mean=sum(mos)/len(mos)
                decision='reject' if min(mos)<2 else 'accept' if min(mos)>=3 and mean>=3.5 else 'review'
                result.update(decision=decision,windows=windows,mean_window_mos=mean,minimum_window_mos=min(mos),assessed_full_audio=True)
            except Exception as exc:
                result.update(decision='error',error=f'{type(exc).__name__}: {exc}',assessed_full_audio=False)
            result['elapsed_s']=time.time()-tick
            folder={'accept':'selected','reject':'rejected','review':'review','error':'errors'}[result['decision']]
            destination=out/folder/Path(item['file']).name
            shutil.copy2(ROOT/item['file'],destination)
            if sha256(destination)!=item['sha256']:raise ValueError('Result-copy hash mismatch')
            records.append(result);log.write(json.dumps(result)+'\n');log.flush()
            counts=dict(collections.Counter(r['decision'] for r in records))
            status=dict(model='NISQA v2',state='running',requested=len(data),recorded=len(records),counts=counts,
                        elapsed_s=time.time()-started,policy=policy['id'])
            (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
            if len(records)%10==0 or result['decision']=='error':
                print('NISQA',len(records),'/',len(data),counts,result.get('error',''),flush=True)
            if result['decision']=='error' and model is None:break
    status.update(state='complete' if len(records)==len(data) and not any(r['decision']=='error' for r in records) else 'partial')
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    table=[dict(clip_id=r['clip_id'],gate_decision=r['gate_decision'],signal_gate_decision=r['signal_gate_decision'],
                nisqa_decision=r['decision'],mean_window_mos=r.get('mean_window_mos'),minimum_window_mos=r.get('minimum_window_mos'),
                gate_warnings=';'.join(gates[r['clip_id']]['gate']['warnings']),sha256=r['sha256']) for r in records]
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    print(json.dumps(status,indent=2),flush=True)
    if status['state']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
