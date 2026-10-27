import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
from common import ROOT, inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['sq_llm', 'salmonn_sqa'])
    p.add_argument('--imports-only', action='store_true')
    p.add_argument('--inputs-only', action='store_true')
    args = p.parse_args()
    data = inputs()
    print(f'Audio integrity OK: {len(data)} unique PCM16 mono 24 kHz WAVs, {sum(r["duration_s"] for r in data)/60:.2f} minutes.')
    if args.inputs_only:
        return
    if not args.model:
        p.error('--model is required unless --inputs-only')
    import torch
    import transformers
    import soundfile
    import scipy
    import librosa
    import jsonschema
    # Exercise lazy librosa imports too: dependency errors otherwise emerge mid-run.
    audio, sr = librosa.load(ROOT / data[0]['file'], sr=16000, duration=1)
    if sr != 16000 or len(audio) == 0:
        raise RuntimeError('Audio preprocessing failed')
    if args.model == 'sq_llm':
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    else:
        import sys
        sys.path.insert(0, str(ROOT / 'vendor/SALMONN'))
        # The vendor source is fetched with model downloads. Check base dependencies first.
        import peft
        import omegaconf
        import torchaudio
        if (ROOT / 'vendor/SALMONN').exists():
            from models.salmonn import SALMONN
    print('Imports OK:', 'torch', torch.__version__, 'transformers', transformers.__version__)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use a CUDA-enabled environment on the A100 host.')
    print('GPU:', torch.cuda.get_device_name(0), 'VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/2**30, 1))
    if args.imports_only:
        return
    lock = json.loads((ROOT / 'models.lock.json').read_text())
    required = ['sq_llm'] if args.model == 'sq_llm' else ['salmonn_sqa', 'vicuna', 'whisper', 'bert']
    for key in required:
        location = ROOT / 'models' / lock[key]['directory']
        if not location.is_dir() or not any(location.iterdir()):
            raise RuntimeError('Missing model files: ' + key + '; run scripts/download_models.py')
    if args.model == 'salmonn_sqa':
        checkpoint = ROOT / 'models/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt'
        if not checkpoint.is_file():
            raise RuntimeError('Missing BEATs cpt2 checkpoint')
        revision = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/SALMONN'), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != lock['salmonn_code']['revision']:
            raise RuntimeError('Incorrect SALMONN code revision')
    print('Preflight passed. Run a one-clip smoke test next.')


if __name__ == '__main__':
    main()
