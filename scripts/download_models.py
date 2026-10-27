"""Fetch exact public checkpoints onto the GPU host; no private credentials in files."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
from common import ROOT, sha256


def download_beats(lock, supplied):
    target = ROOT / 'models/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    source_description = 'existing local file'
    if supplied:
        source = Path(supplied).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if source != target.resolve():
            shutil.copy2(source, target)
    elif not target.exists():
        from huggingface_hub import hf_hub_download
        card = lock['beats_source_card']
        path = hf_hub_download(card['repo'], card['filename'], revision=card['revision'])
        text = Path(path).read_text()
        candidates = re.findall(r'\((https://valle\.blob\.core\.windows\.net/[^)]+)\)', text)
        candidates = [url for url in candidates if card['expected_filename'] in url]
        if len(candidates) != 1:
            raise RuntimeError('Official BEATs link missing; use --beats-file with the official cpt2 checkpoint.')
        temporary = target.with_suffix('.part')
        print('Downloading BEATs from the official SALMONN model-card link...', flush=True)
        try:
            with urllib.request.urlopen(candidates[0], timeout=120) as response, temporary.open('wb') as stream:
                shutil.copyfileobj(response, stream, 1024*1024)
            if temporary.stat().st_size < 100_000_000:
                raise RuntimeError('BEATs response is too small to be the expected checkpoint')
            temporary.replace(target)
            source_description = 'official SALMONN-7B model-card link'
        except Exception:
            mirror = lock['beats_mirror']
            print('Official BEATs link failed; using the explicitly pinned community mirror with SHA-256 verification.', flush=True)
            mirrored = hf_hub_download(mirror['repo'], mirror['filename'], revision=mirror['revision'])
            if sha256(mirrored) != mirror['sha256']:
                raise RuntimeError('BEATs mirror checksum mismatch; refusing this checkpoint')
            shutil.copy2(mirrored, target)
            source_description = mirror['repo'] + '@' + mirror['revision']
    if target.stat().st_size < 100_000_000:
        raise RuntimeError('BEATs file is unexpectedly small')
    digest = sha256(target)
    if digest != lock['beats_mirror']['sha256']:
        raise RuntimeError('BEATs cpt2 checksum differs from the pinned artifact; no weights loaded')
    return {'path': str(target.relative_to(ROOT)), 'sha256': digest, 'bytes': target.stat().st_size, 'source': source_description}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['sq_llm', 'salmonn_sqa', 'both'], default='both')
    p.add_argument('--beats-file', help='Optional existing official BEATs cpt2 file')
    args = p.parse_args()
    from huggingface_hub import snapshot_download
    lock = json.loads((ROOT / 'models.lock.json').read_text())
    metadata_path = ROOT / 'models/downloads.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    keys = (['sq_llm'] if args.model == 'sq_llm' else ['salmonn_sqa', 'vicuna', 'whisper', 'bert']
            if args.model == 'salmonn_sqa' else ['sq_llm', 'salmonn_sqa', 'vicuna', 'whisper', 'bert'])
    for key in keys:
        info = lock[key]
        target = ROOT / 'models' / info['directory']
        print('Downloading', info['repo'], '@', info['revision'], flush=True)
        snapshot_download(repo_id=info['repo'], revision=info['revision'], local_dir=str(target),
                          allow_patterns=info['patterns'], max_workers=2)
        metadata[key] = dict(repo=info['repo'], revision=info['revision'], path=str(target.relative_to(ROOT)))
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    if args.model in ('salmonn_sqa', 'both'):
        vendor = ROOT / 'vendor/SALMONN'
        if not vendor.exists():
            subprocess.run(['git', 'clone', '--no-checkout', lock['salmonn_code']['repo'], str(vendor)], check=True)
        subprocess.run(['git', '-C', str(vendor), 'checkout', '--detach', lock['salmonn_code']['revision']], check=True)
        revision = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != lock['salmonn_code']['revision']:
            raise RuntimeError('SALMONN source version mismatch')
        metadata['salmonn_code'] = dict(revision=revision, path='vendor/SALMONN')
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
        metadata['beats'] = download_beats(lock, args.beats_file)
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print('Requested checkpoints are ready under models/.', flush=True)


if __name__ == '__main__':
    main()
