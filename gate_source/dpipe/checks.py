"""Clip checks beyond the audio floor (#2, #21): the corpus's own labels, words cut at the clip edges, and repeated audio.

Usage: python3 -m dpipe.checks CLIPS.jsonl [...] [--recompute]
Prints per corpus: floor pass, warnings, duplicates, and the survival range (passes the floor and is not a repeat; strict: also no
warning). Audio paths are relative to each catalog's folder; --recompute recomputes the features from the audio.

What fails and what warns (thresholds are provisional, like the floor, until the listening pass and Team G's gold set):
- fails: the audio floor (`features.quality_check`), and repeated audio (the later clip of a pair: it adds hours, not content)
- warns: labels the corpus's transcribers put on the clip that make the transcript or the speaker doubtful (stray-voice tags go to
  diarization or listening, DECISIONS #11; unintelligible spans, words the corpus says were skipped, low volume, a corpus verdict
  other than excellent/good), and speech running into a clip edge (a cut word: Team W cannot time half a word)
Noise labels never warn: noise is wanted. They are reported (`labels.noise`) so a noise quota can use them.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .audio import RATE, read_wav
from .features import features, quality_check
from .validate import MIN_S

STRAY_VOICE = re.compile(r"[<\[](talking|child_talking|crosstalk|overlap|background[_ ]speech)[>\]]", re.I)
UNINTELLIGIBLE = re.compile(r"[<\[]unintelligible[>\]]", re.I)
NOISE_TAG = re.compile(r"[<\[]/?(noise|static|static[_ ]noise|persistent-noise-start|horn|motorcycle|clanking)[>\]]", re.I)
# Warning kinds: code -> message. Selection penalties (select.WARN_PENALTY) and L's hints (handoff.HINTS) look a warning up by its
# code (warning_code), never by its wording, so rewording a message here cannot silently drop its penalty or hint; a test checks
# that every code is handled in both. The messages are the strings stored in catalogs and in for_L.jsonl: keep them stable.
WARN = {"stray_voice": "stray voice tag: diarize or listen (#11)",
        "unintelligible": "unintelligible span in the transcript",
        "words_skipped": "corpus says words were skipped",
        "low_volume": "corpus says low volume",
        "corpus_verdict": "corpus verdict {}",
        "start_cut": "starts inside speech: first word may be cut",
        "end_cut": "ends inside speech: last word may be cut",
        "same_transcript": "same transcript as {}: the same script again"}
# a message is recognised by its head (the text before any ":" or "{}"), so short forms and stored older messages still match
_HEADS = {c: m.split("{")[0].split(":")[0].strip() for c, m in WARN.items()}
CORPUS_WARN = {"skipping_words": "words_skipped", "low_volume": "low_volume"}
CORPUS_NOISE = ("noise_persistent", "noise_intermittent")
GOOD_VERDICTS = {"excellent", "good"}
EDGE_REL_DB = -6.0  # an edge frame within 6 dB of the speech level is inside loud speech (provisional)
# repeated audio: fingerprints of two clips of similar length agree on at least 1 - DUP_BER of their bits at the best small offset
DUP_BER, DUP_LEN_RATIO, DUP_MAX_SHIFT, MIN_LOUD = 0.25, 0.8, 48, 40  # shifts of up to 48 steps (~0.5 s)
MIN_VOTES, MAX_HITS = 8, 200  # index candidates: identical words at one offset; words in more clips than this are skipped


def warning_code(msg: str) -> str | None:
    """The code of a warning message (a key of WARN), or None for a message no check produces."""
    return next((c for c, head in _HEADS.items() if msg.startswith(head)), None)


def label_check(row: dict) -> tuple[list[str], dict]:
    """Warnings from the corpus's own labels, and the labels themselves (tag counts, noise yes/no)."""
    m = row.get("meta") or {}
    text = " ".join(str(t) for t in ((row.get("draft") or {}).get("text"), m.get("verbatim_tagged")) if t)
    cq = m.get("corpus_quality") or {}
    warn = []
    if STRAY_VOICE.search(text):
        warn.append(WARN["stray_voice"])
    if UNINTELLIGIBLE.search(text):
        warn.append(WARN["unintelligible"])
    warn += [WARN[code] for k, code in CORPUS_WARN.items() if cq.get(k) is True]
    if cq.get("decision") and str(cq["decision"]).lower() not in GOOD_VERDICTS:
        warn.append(WARN["corpus_verdict"].format(repr(cq["decision"])))
    return warn, {"noise": bool(NOISE_TAG.search(text)) or any(cq.get(k) is True for k in CORPUS_NOISE)}


def edge_check(f: dict) -> list[str]:
    return [WARN[code] for k, code in (("onset_rel_db", "start_cut"), ("offset_rel_db", "end_cut")) if f.get(k, -99.0) > EDGE_REL_DB]


def clip_quality(row: dict) -> dict:
    """The floor's pass/fail plus warnings from the corpus labels and the clip edges."""
    q = quality_check(row["features"])
    warn, labels = label_check(row)
    return {**q, "warnings": warn + edge_check(row["features"]), "labels": labels}


def fingerprint(x: np.ndarray) -> np.ndarray:
    """Per ~11 ms step (2048-sample window, 256 hop): 16 bits, the sign of the change over time of the energy difference between
    neighbouring bands (17 log-spaced, 300-3000 Hz), plus a 17th column marking frames within 30 dB of the clip's loud frames.
    Survives re-encoding, gain, light noise and small offsets; two different recordings agree on about half the bits."""
    n, hop = 2048, 256
    if len(x) < n * 2:
        return np.zeros((0, 17), dtype=bool)
    idx = np.arange(0, len(x) - n + 1, hop)
    spec = np.abs(np.fft.rfft(np.stack([x[i:i + n] for i in idx]) * np.hanning(n), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    edges = np.geomspace(300, 3000, 18)
    e = np.stack([spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    le = np.log(e + 1e-12)
    bits = np.diff(np.diff(le, axis=1), axis=0) > 0
    level = 10 * np.log10(e.sum(axis=1) + 1e-20)[1:]
    return np.column_stack([bits, level >= np.percentile(level, 90) - 30])


def bit_error(a: np.ndarray, b: np.ndarray, max_shift: int = DUP_MAX_SHIFT) -> float:
    """Lowest share of differing bits over offsets of up to max_shift steps, on frames loud in both clips (overlap at least
    DUP_LEN_RATIO of the shorter clip, and at least MIN_LOUD loud frames)."""
    best = 1.0
    for s in range(-max_shift, max_shift + 1):
        x, y = (a[s:], b) if s >= 0 else (a, b[-s:])
        k = min(len(x), len(y))
        if not k or k < DUP_LEN_RATIO * min(len(a), len(b)):
            continue
        loud = x[:k, 16] & y[:k, 16]
        if loud.sum() >= MIN_LOUD:
            best = min(best, float((x[:k, :16][loud] != y[:k, :16][loud]).mean()))
    return best


def words(fp: np.ndarray) -> np.ndarray:
    """The 16 bits of each loud frame as one integer (frames that are not loud get -1)."""
    w = fp[:, :16].astype(np.int64) @ (1 << np.arange(16, dtype=np.int64)) if len(fp) else np.zeros(0, np.int64)
    return np.where(fp[:, 16], w, -1) if len(fp) else w


def candidates(rows: list[dict], prints: dict[str, np.ndarray]) -> set[tuple[str, str]]:
    """Pairs of clips that share at least MIN_VOTES identical 16-bit words at one offset (within 2 steps): the index lookup of
    Haitsma and Kalker (2002). A repeat at bit error 0.2 keeps about 3% of its words exact, a few dozen in a clip of seconds;
    unrelated clips almost never line up. Only these pairs get the full bit_error comparison, so the check scales to catalogs."""
    index = defaultdict(list)
    for r in rows:
        for f, w in enumerate(words(prints.get(r["id"], np.zeros((0, 17), bool)))):
            if w >= 0:
                index[w].append((r["id"], f))
    votes = Counter()
    for hits in index.values():
        if len(hits) > MAX_HITS:  # a word in very many clips (near-constant spectra) carries no identity
            continue
        for i, (a, fa) in enumerate(hits):
            for b, fb in hits[i + 1:]:
                if a != b:
                    key = (a, b, (fa - fb) // 3) if a < b else (b, a, (fb - fa) // 3)
                    votes[key] += 1
    best = Counter()
    for (a, b, off), n in votes.items():
        best[(a, b)] = max(best[(a, b)], n + votes.get((a, b, off + 1), 0))
    return {k for k, n in best.items() if n >= MIN_VOTES}


def duplicates(rows: list[dict], prints: dict[str, np.ndarray]) -> dict[str, str]:
    """{later clip id: earlier clip id} for clips whose audio repeats: index candidates, confirmed by bit_error and similar length."""
    dur = {r["id"]: r["duration"] for r in rows}
    pos = {r["id"]: i for i, r in enumerate(rows)}
    dup = {}
    for a, b in sorted(candidates(rows, prints), key=lambda p: (pos[p[0]], pos[p[1]])):
        first, later = sorted((a, b), key=pos.get)
        if later in dup or min(dur[a], dur[b]) < DUP_LEN_RATIO * max(dur[a], dur[b]):
            continue
        if bit_error(prints[a], prints[b]) <= DUP_BER:
            dup[later] = dup.get(first, first)
    return dup


def same_text(rows: list[dict]) -> dict[str, str]:
    """{later clip id: earlier clip id} for clips of one corpus with the same transcript (at least 5 words) but not the same audio:
    the same script read or announced again. A warning: it is a new recording, but it adds no new words."""
    seen, out = {}, {}
    for r in rows:
        t = " ".join(re.sub(r"[<\[{][^>\]}]*[>\]}]|[।?!,.]", " ", (r.get("draft") or {}).get("text", "")).split())
        if len(t.split()) < 5:
            continue
        k = (r["source"]["corpus"], t)
        if k in seen:
            out[r["id"]] = seen[k]
        else:
            seen[k] = r["id"]
    return out


def survey(catalog: Path, recompute: bool = False) -> dict:
    """Checks on one catalog: clips of MIN_S and over (shorter never ship). Survival is a share of hours."""
    rows = [json.loads(l) for l in catalog.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["duration"] >= MIN_S] or rows
    prints = {}
    for r in rows:
        wav = catalog.parent / r.get("audio", "")
        if wav.is_file():  # without the audio: stored features, no fingerprint (no repeat check for that clip)
            x = read_wav(wav)
            if recompute or "onset_rel_db" not in r["features"]:
                r["features"] = features(x)
            prints[r["id"]] = fingerprint(x)
        r["quality"] = clip_quality(r)
    rows_by = {r["id"]: r for r in rows}
    dup = duplicates(rows, prints)
    for later, first in same_text(rows).items():
        if later not in dup:
            rows_by[later]["quality"]["warnings"].append(WARN["same_transcript"].format(first))
    total = sum(r["duration"] for r in rows) or 1.0
    ok = [r for r in rows if r["quality"]["pass"] and r["id"] not in dup]
    return {"clips": len(rows), "passes_floor": sum(r["quality"]["pass"] for r in rows),
            "fails": dict(Counter(f for r in rows for f in r["quality"]["fails"])),
            "warnings": dict(Counter(w for r in rows for w in r["quality"]["warnings"])),
            "clips_with_warning": sum(bool(r["quality"]["warnings"]) for r in rows),
            "noise_labelled": sum(r["quality"]["labels"]["noise"] for r in rows),
            "duplicates": dup, "rule": rows[0]["quality"]["rule"] if rows else None,
            "survival": sum(r["duration"] for r in ok) / total,
            "survival_strict": sum(r["duration"] for r in ok if not r["quality"]["warnings"]) / total,
            "sample": f"{catalog.parent.name}/{catalog.name}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogs", nargs="+", type=Path); ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    out = defaultdict(dict)
    for c in a.catalogs:
        out[str(c)] = survey(c, a.recompute)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
