"""Validator for the Part A manifest (PS section 5.2) and the hour count.

Usage: python3 -m dpipe.validate manifest.jsonl [--root DIR] [--ledger ledger/ledger.csv] [--catalog clips.jsonl ...] [--final]
Errors are hard rules from the PS and our decided rules; warnings are quality rules from the team plan.
Scores and quality pass/fail come from the tiered scoring that is still being researched (#2): a score not filled yet is never an
error here, and a clip our provisional rule failed is only a warning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import wave
from collections import defaultdict
from pathlib import Path

LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9०-९]")
FINAL = ("।", "?", "!")
PUNCT = "।?!,.;:\"'()-–—"
MAX_CLIP_S = 60.0
REQUIRED = ("id", "audio", "duration", "source", "sentences", "hi_words", "translation_method")
ALLOWED = ("use", "conditional")  # ledger decisions whose clips may be in the dataset
# DECISIONS #8: the hidden test is 10-60 s. Under 5 s a clip is a fragment (a word or two, no sentence or intent to translate) and
# costs L/W/T as much per clip as a long one; 5-10 s keeps a little room for short entity-dense questions. select.py uses the same.
MIN_S, TEST_MIN_S, SHORT_SHARE = 5.0, 10.0, 0.10


def load_ledger(path: Path) -> dict[str, str]:
    """ledger.csv -> {corpus id: decision}. Flip a decision to 'exclude' and every clip of that corpus fails validation."""
    with open(path, newline="") as f:
        return {r["id"]: r["decision"] for r in csv.DictReader(f)}


def load_parents(path: Path) -> dict[str, str]:
    """ledger.csv -> {corpus id: parent corpus id} for corpora built from another one's audio ("indicvoices (~47%)" -> indicvoices)."""
    with open(path, newline="") as f:
        return {r["id"]: r["parent"].split()[0] for r in csv.DictReader(f) if r.get("parent", "").strip()}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        return {"rate": w.getframerate(), "channels": w.getnchannels(), "width": w.getsampwidth(),
                "duration": w.getnframes() / w.getframerate()}


def tokens(text: str) -> list[str]:
    return [t for t in (x.strip(PUNCT) for x in text.split()) if t]


def validate_record(rec: dict, root: Path | None = None, final: bool = False) -> tuple[list[str], list[str]]:
    """final: the submission check, where every sentence must carry its English (while T is still working it is a warning)."""
    err, warn = [], []
    for k in REQUIRED:
        if k not in rec:
            err.append(f"missing field {k}")
    if err:
        return err, warn
    dur = rec["duration"]
    if not (0 < dur <= MAX_CLIP_S):
        err.append(f"duration {dur} outside (0, {MAX_CLIP_S}]")
    elif dur < MIN_S:
        err.append(f"duration {dur:.2f}s under the {MIN_S:g} s minimum (DECISIONS #8)")
    src = rec["source"]
    for k in ("corpus", "source_file", "start", "end", "synthetic"):
        if k not in src or src[k] in ("", None):
            err.append(f"source.{k} empty")
    if src.get("synthetic") and not (src.get("model") and src.get("voice")):
        err.append("synthetic record needs source.model and source.voice")
    if isinstance(src.get("start"), (int, float)) and isinstance(src.get("end"), (int, float)):
        if src["end"] <= src["start"]:
            err.append("source.end <= source.start")
        elif abs((src["end"] - src["start"]) - dur) > 0.05:
            warn.append(f"source interval {src['end'] - src['start']:.2f}s differs from duration {dur:.2f}s")
    for i, s in enumerate(rec["sentences"]):
        t = s.get("hi_text", "")
        if not t.strip().endswith(FINAL):
            err.append(f"sentence {i}: must end with । ? or !")
        if LATIN.search(t):
            err.append(f"sentence {i}: Latin letters (English must be in Devanagari)")
        if DIGIT.search(t):
            err.append(f"sentence {i}: digits (numbers must be spoken words)")
        if not s.get("en_text"):
            (err if final else warn).append(f"sentence {i}: no en_text" + ("" if final else " yet"))
        if not (0 <= s.get("hi_start", -1) < s.get("hi_end", -1) <= dur + 1e-6):
            err.append(f"sentence {i}: hi_start/hi_end not ordered inside the clip")
    prev = -1.0
    for j, w in enumerate(rec["hi_words"]):
        a, b = w.get("start"), w.get("end")
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or a < 0 or b < a or b > dur + 1e-6:
            err.append(f"word {j}: bad or out-of-clip time"); continue
        if a < prev - 1e-9:
            err.append(f"word {j}: starts before the previous word")
        prev = a
        if b - a < 0.03 or b - a > 1.5:
            warn.append(f"word {j} '{w.get('w')}': length {b - a:.3f}s outside 0.03-1.5s")
    text_toks = [t for s in rec["sentences"] for t in tokens(s.get("hi_text", ""))]
    if rec["hi_words"] and text_toks != [w.get("w") for w in rec["hi_words"]]:
        warn.append("hi_words do not match the transcript tokens one to one")
    if root is not None:
        p = root / rec["audio"]
        if not p.exists():
            err.append(f"audio file missing: {rec['audio']}")
        else:
            info = wav_info(p)
            if (info["rate"], info["channels"], info["width"]) != (24000, 1, 2):
                err.append(f"audio must be 24 kHz mono 16-bit, got {info['rate']} Hz/{info['channels']}ch/{8 * info['width']}bit")
            if abs(info["duration"] - dur) > 0.02:
                err.append(f"audio length {info['duration']:.3f}s differs from duration {dur:.3f}s")
    return err, warn


def dataset_checks(recs: list[dict], root: Path | None = None, parents: dict[str, str] | None = None,
                   catalog: dict[str, dict] | None = None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Checks across records: (id or "dataset", message) errors and warnings.
    - length mix (DECISIONS #8): clips under TEST_MIN_S at most SHORT_SHARE of the hours
    - the same audio twice (same file hash), and a corpus whose ledger parent is also in the dataset (its audio may repeat)
    - against our catalog (clips.jsonl): one speaker (PS), file unchanged since we cut it, and our provisional quality rule"""
    err, warn = [], []
    total = sum(r["duration"] for r in recs)
    short = sum(r["duration"] for r in recs if r["duration"] < TEST_MIN_S)
    if total and short > SHORT_SHARE * total + 1e-9:
        err.append(("dataset", f"clips under {TEST_MIN_S:g} s are {short / total:.1%} of the hours; at most {SHORT_SHARE:.0%} (DECISIONS #8)"))
    corpora = {r["source"]["corpus"] for r in recs}
    for c in sorted(corpora):
        p = (parents or {}).get(c)
        if p in corpora:  # ponytail: corpus-level warning; an audio fingerprint across corpora would find the actual repeats
            warn.append(("dataset", f"{c} is built from {p}'s audio and both are in the dataset: clips and hours may repeat"))
    hashes = {}
    for r in recs:
        p = root / r["audio"] if root is not None else None
        h = file_sha256(p) if p is not None and p.exists() else None
        if h and h in hashes:
            err.append((r["id"], f"same audio as {hashes[h]}"))
        elif h:
            hashes[h] = r["id"]
        if catalog is None or r["source"].get("synthetic"):
            continue
        c = catalog.get(r["id"])
        if c is None:
            warn.append((r["id"], "not in the catalog given: speaker and file checks skipped")); continue
        if (c.get("speakers") or {}).get("n", 1) != 1:
            err.append((r["id"], f"catalog says {c['speakers']['n']} speakers; the PS allows one"))
        if (c.get("meta") or {}).get("speaker_check") == "needs_diarization":
            err.append((r["id"], "one speaker not checked yet (needs_diarization); the PS allows one"))
        if h and c.get("sha256") and h != c["sha256"]:
            err.append((r["id"], "audio file changed since the catalog row was written"))
        if (c.get("quality") or {}).get("pass") is False:  # provisional rule (#2): warn, the rule is still changing
            warn.append((r["id"], f"failed our provisional quality rule: {c['quality'].get('fails') or ''}"))
    return err, warn


def union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(intervals):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    return total + (cur_b - cur_a if cur_b is not None else 0.0)


def hours(records: list[dict]) -> dict:
    """Real: union of used source intervals per (corpus, file). Synthetic: every distinct generated clip counts."""
    real: dict[tuple, list] = defaultdict(list)
    synth: dict[tuple, float] = {}
    for r in records:
        s = r["source"]
        if s.get("synthetic"):
            synth[(s["source_file"], s["start"], s["end"])] = s["end"] - s["start"]
        else:
            real[(s["corpus"], s["source_file"])].append((s["start"], s["end"]))
    real_s = sum(union_seconds(v) for v in real.values())
    per_corpus: dict[str, float] = defaultdict(float)
    for (corpus, _f), v in real.items():
        per_corpus[corpus] += union_seconds(v)
    naive = sum(b - a for v in real.values() for a, b in v)
    return {"real_h": real_s / 3600, "synthetic_h": sum(synth.values()) / 3600,
            "total_h": (real_s + sum(synth.values())) / 3600, "naive_real_h": naive / 3600,
            "per_corpus_h": {k: v / 3600 for k, v in per_corpus.items()}, "cap_h": 200.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--root", default=None)
    ap.add_argument("--ledger", default=None, help="ledger.csv; records whose corpus is not use/conditional are errors")
    ap.add_argument("--catalog", nargs="*", default=[], help="our clips.jsonl / selected.jsonl: speaker, hash and quality checks")
    ap.add_argument("--final", action="store_true", help="submission check: missing English is an error")
    a = ap.parse_args()
    ledger = load_ledger(Path(a.ledger)) if a.ledger else None
    catalog = {r["id"]: r for c in a.catalog for r in map(json.loads, Path(c).read_text().splitlines()) if r} if a.catalog else None
    recs = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    root = Path(a.root) if a.root else None
    n_err = n_warn = 0
    ids = set()
    for r in recs:
        e, w = validate_record(r, root, a.final)
        if r.get("id") in ids:
            e.append("duplicate id")
        corpus = r.get("source", {}).get("corpus")
        if ledger is not None and not r.get("source", {}).get("synthetic") and ledger.get(corpus) not in ALLOWED:
            e.append(f"corpus {corpus!r} is {ledger.get(corpus, 'not in the ledger')!r} in the ledger")
        ids.add(r.get("id"))
        for m in e:
            print(f"ERROR {r.get('id')}: {m}")
        for m in w:
            print(f"warn  {r.get('id')}: {m}")
        n_err += len(e); n_warn += len(w)
    if all("source" in r and "duration" in r for r in recs):
        de, dw = dataset_checks(recs, root, load_parents(Path(a.ledger)) if a.ledger else None, catalog)
        for i, m in de:
            print(f"ERROR {i}: {m}")
        for i, m in dw:
            print(f"warn  {i}: {m}")
        n_err += len(de); n_warn += len(dw)
    h = hours(recs) if all("source" in r for r in recs) else {}
    if ledger is not None and h:
        h["conditional_h"] = sum(v for k, v in h["per_corpus_h"].items() if ledger.get(k) == "conditional")
    print(json.dumps(h, ensure_ascii=False, indent=1))
    print(f"{len(recs)} records, {n_err} errors, {n_warn} warnings")
    raise SystemExit(1 if n_err or h.get("total_h", 0) > 200 else 0)


if __name__ == "__main__":
    main()
