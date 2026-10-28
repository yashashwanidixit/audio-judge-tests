"""Audio input integrity, strict result validation and conservative routing."""
import hashlib
import json
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('sq_llm', 'salmonn_sqa')
DESTINATIONS = {'accept': 'selected', 'reject': 'rejected', 'review': 'review', 'error': 'errors'}
FIELDS = {'clip_id', 'decision', 'audio_access', 'intelligibility', 'second_speech',
          'noise_masking', 'music_masking', 'distortion', 'boundary_damage', 'language',
          'critical_uncertainty', 'reason', 'issues'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inputs(root=ROOT):
    rows = [json.loads(line) for line in (root / 'inputs.jsonl').read_text().splitlines() if line.strip()]
    ids, hashes = set(), set()
    for row in rows:
        if row['clip_id'] in ids or row['sha256'] in hashes:
            raise ValueError('Duplicate clip id or audio hash')
        ids.add(row['clip_id']); hashes.add(row['sha256'])
        path = (root / row['file']).resolve()
        if not path.is_relative_to((root / 'audio').resolve()):
            raise ValueError('Audio path escapes audio directory')
        if sha256(path) != row['sha256']:
            raise ValueError(f'Audio hash mismatch: {row["clip_id"]}')
        with wave.open(str(path)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (24000, 1, 2):
                raise ValueError('Expected 24 kHz mono PCM16 WAV')
            if abs(w.getnframes()/w.getframerate() - row['duration_s']) > .001:
                raise ValueError('Duration mismatch')
    return rows


def window_bounds(n_samples, sr, width_s=20, overlap_s=2):
    if n_samples <= 0 or sr <= 0 or not 0 <= overlap_s < width_s:
        raise ValueError('Invalid audio/window parameters')
    width, stride = int(width_s*sr), int((width_s-overlap_s)*sr)
    offsets = list(range(0, max(1, n_samples-width+1), stride))
    if n_samples > width and offsets[-1] != n_samples-width:
        offsets.append(n_samples-width)
    return [(a, min(n_samples, a+width)) for a in offsets]


def parse_judgment(raw, clip_id, duration_s):
    """Validate types, timestamps and verdict consistency; return routing separately."""
    value = raw.strip()
    if value.startswith('```') and value.endswith('```'):
        value = value.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    # SALMONN's upstream decoder retains Llama BOS/EOS strings.
    value = value.removeprefix('<s>').removesuffix('</s>').strip()
    def strict_object(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError('Duplicate JSON field: ' + key)
            result[key] = item
        return result
    j = json.loads(value, object_pairs_hook=strict_object,
                   parse_constant=lambda s: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
    if not isinstance(j, dict) or set(j) != FIELDS:
        raise ValueError('Missing or unexpected judgment fields')
    if isinstance(j.get('decision'), str):
        j['decision'] = j['decision'].strip().lower()
    if j['clip_id'] != clip_id or j['decision'] not in ('accept', 'reject', 'review'):
        raise ValueError('Invalid clip id or verdict')
    if type(j['audio_access']) is not bool or type(j['critical_uncertainty']) is not bool:
        raise ValueError('Expected booleans')
    scores = ['intelligibility', 'noise_masking', 'music_masking', 'distortion', 'boundary_damage']
    for name in scores:
        if j[name] is not None and (type(j[name]) is not int or not 0 <= j[name] <= 4):
            raise ValueError('Score must be integer 0–4 or null')
    if j['second_speech'] not in ('absent', 'indistinct_background', 'intelligible_words', 'uncertain'):
        raise ValueError('Unknown secondary-speech category')
    if j['language'] not in ('hindi', 'hindi_english', 'other', 'uncertain'):
        raise ValueError('Unknown language category')
    if not isinstance(j['reason'], str) or not j['reason'].strip() or not isinstance(j['issues'], list):
        raise ValueError('Missing explanation/issues')
    categories = {'second_speaker', 'noise', 'music', 'distortion', 'boundary', 'intelligibility', 'language', 'audio_access'}
    for issue in j['issues']:
        if not isinstance(issue, dict) or set(issue) != {'category', 'start_s', 'end_s', 'evidence', 'heard_words'}:
            raise ValueError('Invalid issue shape')
        if issue['category'] not in categories or not isinstance(issue['evidence'], str) or not issue['evidence'].strip():
            raise ValueError('Invalid issue evidence/category')
        if issue['heard_words'] is not None and not isinstance(issue['heard_words'], str):
            raise ValueError('Invalid heard words')
        a, b = issue['start_s'], issue['end_s']
        if a is None and b is None:
            continue
        if type(a) not in (int, float) or type(b) not in (int, float) or not 0 <= a <= b <= duration_s+.05:
            raise ValueError('Issue timestamps outside audio window')
    # Do not silently repair an inconsistent answer into an automatic rejection.
    if not j['audio_access']:
        return j, 'review', 'audio_unavailable'
    rejection_evidence = (j['second_speech'] == 'intelligible_words' or j['language'] == 'other'
                          or (j['intelligibility'] is not None and j['intelligibility'] <= 1))
    has_observed_issue = bool(j['issues'])
    if j['decision'] == 'reject':
        if not rejection_evidence or not has_observed_issue:
            return j, 'review', 'unsupported_rejection'
        if j['second_speech'] == 'intelligible_words' and not any(
                i['category'] == 'second_speaker' and i['heard_words'] and i['heard_words'].strip() for i in j['issues']):
            return j, 'review', 'missing_secondary_words_evidence'
        return j, 'reject', None
    uncertainty = (any(j[s] is None for s in scores) or j['intelligibility'] == 2 or j['boundary_damage'] >= 2
                   or j['second_speech'] == 'uncertain' or j['language'] == 'uncertain' or j['critical_uncertainty'])
    if j['decision'] == 'accept' and (rejection_evidence or uncertainty):
        return j, 'review', 'inconsistent_acceptance'
    return j, j['decision'], None


def aggregate(windows):
    # Any inference failure leaves the recording incomplete, even if another window rejects.
    if not windows or any(w['decision'] == 'error' for w in windows):
        return 'error'
    if any(w['decision'] == 'reject' for w in windows):
        return 'reject'
    return 'accept' if all(w['decision'] == 'accept' for w in windows) else 'review'
