"""Shared quality gate (#61, PR #106): one per-clip check record for every source, YouTube creators and open-source corpora alike.

Detectors only measure; what a value means comes from a named threshold set (`gate_thresholds.json`: open_source, tuned by
Natural; creator, tuned by Mayookh). Classes, as decided by the lead on #106 (26 Oct):
- hard: rejects for every source, never tuned: undecodable audio (a recorded reason, not a crash), exact digital silence, format
  (24 kHz mono 16-bit), the 60 s maximum, the 5 s selection minimum (team rule, record 0001), transcript rules once annotations exist.
- candidate: warns and sends the clip to human review; never rejects automatically; validation is deferred until rejection is proposed (clipping, inner silence, low level,
  muffled, hum, looped audio, repeated audio). A value that cannot be measured is a warning, never clean.
- rank / measure: reported only (speech-frame SNR, telephone band, longest clipped run, speech-frame level and bandwidth).
- evidence checks (candidates too): language, intelligibility, second voice (time and words), music. Their values come from an
  evidence file made by a separate runner (scripts/gate_evidence_*.py, optional model libraries), so this module stays numpy-only.
  A check runs only when an evidence file carries its key; a clip missing from that file is a warning (unknown), never clean.
Review rule (lead, #106): a warned clip is eligible for release only after a reviewer keeps it (its penalty still applies, in
select.py); a drop removes it. A keep or drop counts only with its evidence: a reviewer, the hash of the audio heard (equal to the
record's) and the interval heard covering the whole clip; otherwise the clip stays needs_review. A keep clears only the
warnings inside its `reviewed_checks` scope, and a review of text binds to the transcript revision read.
Identity: the gate hashes the bytes it measures. A supplied audio_sha256 that differs is a hard failure (audio_identity), and the
record carries the measured hash, never the claimed one. Converted input keeps both identities (native file, measured derivative).
Memory: each clip is decoded, measured and released before the next; only fingerprints and values are kept for the repeat check.
Shadow mode: select.py does not read these records yet; #105's release/mix gate consumes them (`release_gate.py`, proposed on #107).

Usage: python3 -m dpipe.gate CLIPS.jsonl [...] --set open_source --out gate.jsonl [--evidence EVIDENCE.jsonl ...]
       python3 -m dpipe.gate --wav-dir DIR --labels CLIPS.csv --set open_source --out gate.jsonl   (columns: clip, group[, recording,
       presenter, audio_sha256, transcript_origin, transcript_revision, second_voice, text_matches, reviewer, review_decision,
       review_audio_sha256, review_start_s, review_end_s, review_id, reviewed_checks, review_transcript_revision,
       review_derivative_sha256, review_derivative_evidence]; audio at any rate is converted to 24 kHz mono 16-bit first)
Prints aggregate counts per group only (no clip ids).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import checks
from .audio import RATE, sha256
from .features import effective_bandwidth, features
from .segment import FRAME, frame_db, silence_runs, inner_silence_ratio
from .validate import MAX_CLIP_S, MIN_S, union_seconds, validate_record

RULE = "gate-v0.4.1"
THRESHOLDS = Path(__file__).with_name("gate_thresholds.json")
HARD = ("decode", "audio_identity", "digital_silence", "format", "max_duration", "min_duration", "transcript_rules")
# candidate check -> measurement it reads
CANDIDATE = {"clipping": "clipping_ratio", "inner_silence": "pause_ratio_inner", "low_level": "rms_dbfs",
             "muffled": "bandwidth_hz_eff", "hum": "hum_share",
             "looped": "loop_bit_error", "repeat": "repeat_bit_error", "repeat_part": "repeat_part_s"}
# evidence check -> key in an evidence file (one JSON object per clip, with "clip")
EVIDENCE = {"language": "lang_hindustani_prob", "intelligibility": "asr_word_prob_mean", "music": "music_prob",
            "second_voice_time": "other_speaker_s", "second_voice_words": "other_words"}
RANK = {"snr": "wada_snr_speech_db", "telephone_band": "telephone_band"}
MEASURE = ("clip_run_max", "speech_level_dbfs", "bandwidth_speech_hz")
LOOP_MIN_STEPS = 170  # a loop repeats a stretch at least 2 s later (170 fingerprint steps of ~11.6 ms)
STEP_S = 256 / RATE  # one fingerprint step (dpipe.checks: 256-sample hop)
PART_WINDOW_S = 3.0  # a partial repeat is judged on 3 s windows of the shared stretch
HUMAN = ("usable_acoustic", "failure_kind", "second_voice", "text_matches", "intelligible", "music", "reviewer", "review_seconds",
         "review_decision", "review_audio_sha256", "review_start_s", "review_end_s", "review_id", "reviewed_checks",
         "review_transcript_revision", "review_derivative_sha256", "review_derivative_evidence")
TEXT_CHECKS = {"transcript_rules", "text_matches"}  # a review covering these also attests to the transcript revision it read
REVIEW_EDGE_S = 0.05  # the interval heard must reach within this of both clip ends
CONVERT = ["-ac", "1", "-ar", str(RATE), "-sample_fmt", "s16", "-map_metadata", "-1"]
DECODE_ERRORS = (wave.Error, EOFError, OSError, ValueError, AssertionError, subprocess.CalledProcessError)


def load_thresholds(name: str, path: Path = THRESHOLDS) -> tuple[dict, str]:
    cfg = json.loads(Path(path).read_text())
    if name not in cfg["sets"]:
        raise SystemExit(f"unknown threshold set {name!r}; sets: {', '.join(cfg['sets'])}")
    missing = (set(CANDIDATE) | set(EVIDENCE)) - set(cfg["sets"][name])
    if missing:
        raise SystemExit(f"threshold set {name!r} lacks {sorted(missing)}")
    return cfg["sets"][name], cfg["version"]


def read_pcm(path: Path) -> tuple[bytes, tuple[int, int, int]]:
    """A WAV's PCM payload, checked against its header: a file holding less audio than it declares (truncated, or a partial last
    sample) raises ValueError instead of being measured as a shorter clip."""
    with wave.open(str(path), "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError(f"compressed WAV ({w.getcomptype()})")
        fmt, n = (w.getframerate(), w.getnchannels(), w.getsampwidth()), w.getnframes()
        data = w.readframes(n)
    want = n * fmt[1] * fmt[2]
    if len(data) != want:
        raise ValueError(f"truncated: the header declares {n / fmt[0]:.2f} s, the file holds {len(data) / (fmt[0] * fmt[1] * fmt[2]):.2f} s")
    return data, fmt


def _ffmpeg_version() -> str:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        return "ffmpeg unavailable"


def decode(path: Path) -> tuple[np.ndarray | None, dict]:
    """The clip as 24 kHz mono float, and what was read. Anything malformed gives (None, {"error": ...}), never a crash.
    info: native = format and sha256 of the file as given; measured = sha256 of the PCM file measured (the same file, or the
    24 kHz mono 16-bit derivative ffmpeg made, with the command and ffmpeg version)."""
    info = {"native": {"format": None, "sha256": None}, "measured": {"sha256": None, "converted": False}}
    try:
        info["native"]["sha256"] = sha256(path)
    except OSError as e:
        return None, {**info, "error": f"undecodable: {type(e).__name__}"}
    try:
        try:
            data, fmt = read_pcm(path)
            info["native"]["format"] = f"{fmt[0]} Hz/{fmt[1]} ch/{8 * fmt[2]} bit"
            native_ok = fmt == (RATE, 1, 2)
        except wave.Error:  # not a WAV at all: ffmpeg may still read it (FLAC, MP3, ...)
            native_ok, info["native"]["format"] = False, "not WAV"
        if native_ok:
            info["measured"]["sha256"] = info["native"]["sha256"]
        else:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td) / "c.wav"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(path), *CONVERT, str(tmp)],
                               check=True, capture_output=True)
                data, _ = read_pcm(tmp)
                info["measured"] = {"sha256": sha256(tmp), "converted": True,
                                    "conversion": f"ffmpeg {' '.join(CONVERT)} ({_ffmpeg_version()})"}
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    except DECODE_ERRORS as e:
        msg = str(e).splitlines()[0][:120] if str(e) else ""
        return None, {**info, "error": f"undecodable: {type(e).__name__}" + (f": {msg}" if msg else "")}
    if not len(x):
        return None, {**info, "error": "undecodable: no samples"}
    return x, info


def longest_run(mask: np.ndarray, inner_only: bool = False) -> int:
    """Longest run of True; inner_only skips runs touching either end (edge runs are excluded)."""
    if not mask.any():
        return 0
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return int(max(((b - a) for a, b in zip(s, e) if not inner_only or (a > 0 and b < len(mask))), default=0))


def speech_frames(x: np.ndarray) -> np.ndarray:
    """Mask of FRAME-long frames outside the pauses `features` finds."""
    db = frame_db(x)
    keep = np.ones(len(db), bool)
    for a, b in silence_runs(db, min_pause_s=0.2):
        keep[int(round(a / FRAME)):int(round(b / FRAME))] = False
    return keep


def speech_level_dbfs(x: np.ndarray) -> float:
    """Level over the frames outside pauses, so long silences do not pull it down."""
    keep, n = speech_frames(x), int(FRAME * RATE)
    p = (x[: len(keep) * n].reshape(len(keep), n).astype(np.float64) ** 2).mean(axis=1)[keep]
    return float(10 * np.log10(p.mean() + 1e-12)) if len(p) else float("nan")


def bandwidth_speech_hz(x: np.ndarray) -> float:
    """Effective bandwidth (features.effective_bandwidth) of the speech frames only."""
    keep, n = speech_frames(x), int(FRAME * RATE)
    s = x[: len(keep) * n].reshape(len(keep), n)[keep].ravel()
    return float(effective_bandwidth(s)) if len(s) >= RATE // 2 else float("nan")


def hum_share(x: np.ndarray, f0s=(50.0, 60.0)) -> float:
    """Share of the energy under 500 Hz within 2 Hz of a mains harmonic (best of 50 and 60 Hz). PR #72 tiers_proto."""
    if len(x) < RATE:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    low = spec[f < 500].sum()
    if low <= 0:
        return 0.0
    best = 0.0
    for f0 in f0s:
        m = np.zeros(len(f), bool)
        for h in range(1, int(500 // f0) + 1):
            m |= np.abs(f - h * f0) < 2.0
        best = max(best, float(spec[m & (f < 500)].sum() / low))
    return best


def loop_bit_error(fp: np.ndarray) -> float:
    """Self-match of the clip's fingerprint (dpipe.checks) at an offset of at least 2 s: repeated audio reads 0.25 or less, different
    stretches of speech about 0.5, and 1.0 when no offset collects enough identical words. PR #72 tiers_proto."""
    w = checks.words(fp)
    votes = Counter()
    for v in np.unique(w[w >= 0]):
        pos = np.where(w == v)[0]
        if 1 < len(pos) <= checks.MAX_HITS:
            d = pos[None, :] - pos[:, None]
            votes.update((d[d >= LOOP_MIN_STEPS] // 3).tolist())
    best = 1.0
    for off, n in votes.most_common(3):
        if n + votes.get(off + 1, 0) < checks.MIN_VOTES:
            break
        for d in (off * 3, off * 3 + 3):
            a, b = fp[d:], fp[:len(fp) - d]
            loud = a[:, 16] & b[:, 16]
            if loud.sum() >= checks.MIN_LOUD:
                best = min(best, float((a[:, :16][loud] != b[:, :16][loud]).mean()))
    return best


def offset_votes(ids: list[str], prints: dict[str, np.ndarray]) -> dict[tuple[str, str], list[int]]:
    """{(earlier, later): candidate offsets in steps (frame in earlier minus frame in later)}: identical 16-bit words voting for
    one offset, as in checks.candidates, but at any offset and for clips of any length, so a stretch shared by a short and a long
    clip is found too. Votes are counted one query clip at a time and released after it (bounded memory, as in #109); a word
    found in more than checks.MAX_HITS frames carries no identity and is ignored, as before."""
    pos = {c: i for i, c in enumerate(ids)}
    index = {}
    for c in ids:
        for f, w in enumerate(checks.words(prints[c])):
            if w >= 0:
                hits = index.setdefault(w, [])
                if hits is not None:
                    hits.append((c, f))
                    if len(hits) > checks.MAX_HITS:
                        index[w] = None
    out = {}
    for a in ids:
        votes = Counter()
        for fa, w in enumerate(checks.words(prints[a])):
            for b, fb in index.get(w) or ():
                if pos[b] > pos[a]:
                    votes[(b, (fa - fb) // 3)] += 1
        best = defaultdict(list)
        for (b, off), n in votes.most_common():
            if n + votes.get((b, off + 1), 0) >= checks.MIN_VOTES and len(best[b]) < 3:
                best[b].append(off * 3)
        out.update({(a, b): offs for b, offs in best.items()})
    return out


def shared_stretch(pa: np.ndarray, pb: np.ndarray, d: int) -> tuple[float, float, float, float]:
    """With frame j of b aligned to frame j + d of a: the longest stretch where every PART_WINDOW_S window over it has a bit
    error of at most checks.DUP_BER on frames loud in both. (seconds, bit error over it, start in a, start in b) in seconds."""
    j0, j1 = max(0, -d), min(len(pb), len(pa) - d)
    w = int(round(PART_WINDOW_S / STEP_S))
    if j1 - j0 < w:
        return 0.0, 1.0, 0.0, 0.0
    A, B = pa[j0 + d:j1 + d], pb[j0:j1]
    loud = A[:, 16] & B[:, 16]
    mis = (A[:, :16] != B[:, :16]).sum(axis=1) * loud
    cl, cm = np.concatenate(([0], np.cumsum(loud))), np.concatenate(([0], np.cumsum(mis)))
    nl, nm = cl[w:] - cl[:-w], cm[w:] - cm[:-w]
    ok = (nl >= min(checks.MIN_LOUD, w // 2)) & (nm <= checks.DUP_BER * 16 * np.maximum(nl, 1))
    if not ok.any():
        return 0.0, 1.0, 0.0, 0.0
    cover = np.zeros(len(A) + 1, int)
    idx = np.where(ok)[0]
    np.add.at(cover, idx, 1); np.add.at(cover, idx + w, -1)
    covered = np.cumsum(cover)[:-1] > 0
    d2 = np.diff(np.concatenate(([0], covered.view(np.int8), [0])))
    s, e = np.where(d2 == 1)[0], np.where(d2 == -1)[0]
    k = int(np.argmax(e - s))
    sl = slice(s[k], e[k])
    rate = float(mis[sl].sum() / max(16 * loud[sl].sum(), 1))
    return float((e[k] - s[k]) * STEP_S), rate, float((s[k] + j0 + d) * STEP_S), float((s[k] + j0) * STEP_S)


def partial_repeats(ids: list[str], prints: dict[str, np.ndarray], skip: set[str] = frozenset()) -> dict[str, dict]:
    """{later clip: {repeat_part_of, seconds, at_s, in_first_at_s, bit_error}} for the longest stretch a later clip shares with an
    earlier one (any length, any offset). Clips in `skip` (whole repeats) are left out."""
    best = {}
    for (a, b), offs in offset_votes(ids, prints).items():
        if b in skip:
            continue
        for off in offs:
            for d in (off - 3, off, off + 3):
                sec, ber, at_a, at_b = shared_stretch(prints[a], prints[b], d)
                if sec > best.get(b, {}).get("seconds", 0.0):
                    best[b] = {"repeat_part_of": a, "seconds": round(sec, 2), "at_s": round(at_b, 2),
                               "in_first_at_s": round(at_a, 2), "bit_error": round(ber, 3)}
    return best


def measure(x: np.ndarray, fp: np.ndarray | None = None) -> dict:
    """Every value the gate reads, for one clip (24 kHz mono float)."""
    f = features(x)
    # Gate-only correction; other consumers retain the original relative pauses.
    f["pause_ratio_inner"] = inner_silence_ratio(x)
    fp = checks.fingerprint(x) if fp is None else fp
    return {**{k: f[k] for k in ("duration_s", "clipping_ratio", "pause_ratio_inner", "rms_dbfs", "bandwidth_hz_eff",
                                 "wada_snr_speech_db", "telephone_band")},
            "digital_silence": not bool(np.any(x)),
            "clip_run_max": longest_run(np.abs(x) >= 0.999),
            "speech_level_dbfs": speech_level_dbfs(x), "bandwidth_speech_hz": bandwidth_speech_hz(x),
            "hum_share": hum_share(x),
            "loop_bit_error": loop_bit_error(fp) if len(fp) else float("nan")}


def _finite(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def flag(value, rule: dict) -> str:
    """'warn' when the value is on the warn side of the rule, 'unknown' when it could not be measured, else 'pass'."""
    if not _finite(value):
        return "unknown"
    t, op = rule["value"], rule["warn_if"]
    bad = {"above": value > t, "below": value < t, "at_or_above": value >= t, "at_or_below": value <= t}[op]
    return "warn" if bad else "pass"


def transcript_check(item: dict) -> tuple[object, str, str]:
    """(value, flag, detector) of the transcript rules. Not applicable before annotation. Errors supplied by an upstream step
    count only with their source; an annotated row that cannot be checked here is 'unknown' (a warning, never a pass)."""
    if "transcript_errors" in item:
        src = item.get("transcript_errors_source")
        if not src:
            return item["transcript_errors"], "unknown", "upstream errors without a source"
        return item["transcript_errors"], "fail" if item["transcript_errors"] else "pass", f"upstream: {src}"
    row = item.get("annotation")
    if not row:
        return None, "n/a", "validate.py, once annotations exist"
    err, _ = validate_record(row)
    if any(e.startswith("missing field") for e in err):
        return [e for e in err if e.startswith("missing field")], "unknown", "validate.validate_record (record incomplete)"
    errs = [e for e in err if e.startswith(("sentence", "word", "hi_words"))]
    return errs, "fail" if errs else "pass", "validate.validate_record"


def reviewed_scope(h: dict) -> set[str]:
    """The check names a review assessed: a list, or a string separated by ';' or ','."""
    s = h.get("reviewed_checks")
    items = s if isinstance(s, (list, tuple, set)) else str(s or "").replace(",", ";").split(";")
    return {str(c).strip() for c in items if str(c).strip()}


def _check_name(warning: str) -> str:
    return warning.split(":", 1)[1] if warning.startswith("unknown:") else warning


def review_check(rec: dict) -> dict:
    """Whether the human keep/drop applies to this audio (#107 review). Verified only with: a review_id and a reviewer; a
    finite clip-time interval 0 <= start <= end <= duration that covers the whole clip (within REVIEW_EDGE_S); the hash of the
    audio heard equal to the audio the checks measured (the native file counts for a converted clip only through an explicit
    review_derivative_sha256 mapping with review_derivative_evidence); a reviewed_checks scope; and, when the scope covers text, the transcript revision read
    equal to the record's. A keep resolves only the warnings inside its scope (`unresolved` lists the others); the threshold
    version is not part of the binding, so a judgment on the same audio and failure kind survives a threshold change."""
    h, dur = rec.get("human") or {}, rec.get("duration_s")
    decision = str(h.get("review_decision") or "").strip().lower() or None
    if decision is None:
        return {"decision": None, "verified": False, "why": "no review", "review_id": None, "unresolved": []}
    why = []
    if decision not in ("keep", "drop"):
        why.append(f"unknown decision {decision!r}")
    if not str(h.get("review_id") or "").strip():
        why.append("no review_id")
    if not str(h.get("reviewer") or "").strip():
        why.append("no reviewer")
    try:
        a, b, d = float(h.get("review_start_s")), float(h.get("review_end_s")), float(dur)
        if not all(math.isfinite(v) for v in (a, b, d)):
            why.append("interval or duration not finite")
        elif d <= 0 or not 0 <= a <= b <= d:
            why.append("interval heard is not a valid clip-time interval (0 <= start <= end <= duration)")
        elif a > REVIEW_EDGE_S or b < d - REVIEW_EDGE_S:
            why.append("interval heard does not cover the clip")
    except (TypeError, ValueError, OverflowError):
        why.append("no interval heard")
    heard = str(h.get("review_audio_sha256") or "").strip()
    measured = (rec.get("measured_audio") or {}).get("sha256")
    converted = (rec.get("measured_audio") or {}).get("converted", False)
    if not heard:
        why.append("no hash of the audio heard")
    elif heard == measured:
        pass
    elif heard == rec.get("audio_sha256") and converted:
        if str(h.get("review_derivative_sha256") or "").strip() != measured:
            why.append("heard the native file; no mapping to the measured derivative")
        if not str(h.get("review_derivative_evidence") or "").strip():
            why.append("no evidence that the native review applies to this derivative and check scope")
    else:
        why.append("audio heard is not this audio (hash differs)")
    scope = reviewed_scope(h)
    if not scope:
        why.append("no reviewed_checks scope")
    if scope & TEXT_CHECKS and (not str(rec.get("transcript_revision") or "").strip() or
                                str(h.get("review_transcript_revision") or "") != str(rec.get("transcript_revision") or "")):
        why.append("text reviewed against another transcript revision")
    unresolved = [w for w in (rec.get("gate") or {}).get("warnings", []) if _check_name(w) not in scope]
    return {"decision": decision, "verified": not why, "why": "; ".join(why) or "ok", "review_id": h.get("review_id"),
            "reviewed_checks": sorted(scope), "audio_heard": heard,
            "audio_kind": "measured_derivative" if converted and heard == measured else "native",
            "unresolved": unresolved}


def judge(item: dict, x: np.ndarray | None, info: dict, values: dict, tset: dict, set_name: str, version: str,
          evidence_keys: frozenset = frozenset()) -> dict:
    """The per-clip record (fields agreed on #106): identity, checks, transcript, human labels (blank until reviewed), gate."""
    def entry(value, cls, fl, detector):
        cand = cls == "candidate"
        return {"value": value, "class": cls, "flag": fl, "detector": detector, "detector_version": RULE,
                "threshold_set": set_name if cand else None, "threshold_version": version if cand else None}
    ck = {}
    dur = values.get("duration_s")
    ck["decode"] = entry(info.get("error"), "hard", "fail" if x is None else "pass", "wave / ffmpeg, payload checked against header")
    claimed, actual = item.get("audio_sha256"), info["native"]["sha256"]
    ck["audio_identity"] = entry({"claimed": claimed, "measured": actual}, "hard",
                                 "fail" if claimed and actual and claimed != actual else ("pass" if actual else "n/a"),
                                 "sha256 of the bytes measured against the supplied audio_sha256")
    if x is not None:
        ck["digital_silence"] = entry(values["digital_silence"], "hard", "fail" if values["digital_silence"] else "pass",
                                      "all samples exactly zero")
        ck["format"] = entry(info["native"]["format"], "hard", "pass",
                             "24 kHz mono 16-bit" + (" after conversion" if info["measured"]["converted"] else ""))
        ck["max_duration"] = entry(dur, "hard", "fail" if dur > MAX_CLIP_S else "pass", f"duration <= {MAX_CLIP_S:g} s (PS 5.2)")
        ck["min_duration"] = entry(dur, "hard", "fail" if dur < MIN_S else "pass", f"duration >= {MIN_S:g} s (team rule, record 0001)")
    tv, tf, td = transcript_check(item)
    ck["transcript_rules"] = entry(tv, "hard", tf, td)
    if x is not None and not values["digital_silence"]:
        for name, key in CANDIDATE.items():
            ck[name] = entry(values.get(key), "candidate", flag(values.get(key), tset[name]),
                             "pause_ratio_inner (relative quiet AND < -40 dBFS, >= 0.2 s runs)" if name == "inner_silence" else key)
        for name, key in EVIDENCE.items():
            if key in evidence_keys:
                ck[name] = entry(values.get(key), "candidate", flag(values.get(key), tset[name]), f"evidence:{key}")
        for name, key in RANK.items():
            ck[name] = entry(values.get(key), "rank", "n/a", key)
        for key in MEASURE:
            ck[key] = entry(values.get(key), "measure", "n/a", key)
    reasons = [n for n, c in ck.items() if c["class"] == "hard" and c["flag"] == "fail"]
    warnings = [n for n, c in ck.items() if c["class"] == "candidate" and c["flag"] == "warn"]
    warnings += [f"unknown:{n}" for n, c in ck.items() if c["class"] in ("candidate", "hard") and c["flag"] == "unknown"]
    human = {k: item.get(k) for k in HUMAN}
    rec = {"clip": item["clip"], "recording": item.get("recording"), "group": item.get("group"), "presenter": item.get("presenter"),
           "audio_sha256": actual, "measured_audio": info["measured"], "start_s": item.get("start_s"), "end_s": item.get("end_s"),
           "duration_s": dur, "checks": ck, "transcript_origin": item.get("transcript_origin"),
           "transcript_revision": item.get("transcript_revision"), "human": human,
           "gate": {"decision": "reject" if reasons else ("warn" if warnings else "pass"), "reasons": reasons, "warnings": warnings,
                    "rule": RULE, "threshold_set": set_name, "threshold_version": version,
                    "not_run": sorted(n for n, k in EVIDENCE.items() if k not in evidence_keys)}}
    rec["gate"]["review"] = review_check(rec)
    rec["gate"]["release_status"] = release_status(rec)
    return rec


def release_status(rec: dict) -> str:
    """Lead's review rule (#106): rejected (hard fail); dropped (a verified review said drop); needs_review (a warning not
    resolved by a verified keep whose scope covers it: not eligible for release selection, assessment runs may use it marked
    preliminary); eligible (no warning, or every warning inside a verified keep's scope). An unverified keep or drop is ignored
    (review_check says why); invalid evidence never aborts a batch."""
    g, rv = rec["gate"], review_check(rec)
    decision = rv["decision"] if rv["verified"] else None
    if g["reasons"]:
        return "rejected"
    if decision == "drop":
        return "dropped"
    if g["warnings"] and (decision != "keep" or rv["unresolved"]):
        return "needs_review"
    return "eligible"


def run(items: list[dict], set_name: str = "open_source", thresholds: Path = THRESHOLDS, evidence: dict | None = None) -> list[dict]:
    """Records for items ({clip, path, group, ...}) in input order. Each clip is decoded, measured and released before the next
    (only its values and fingerprint are kept), and a clip that fails anywhere in that step becomes a failed record without
    stopping the batch. Repeats are then found across all items; the first copy is kept and each later copy warns with its bit
    error against the first (1.0 means no copy found). A later clip that shares a stretch with an earlier one warns
    `repeat_part` with the shared seconds. evidence: {clip: {key: value}} from the runners."""
    tset, version = load_thresholds(set_name, thresholds)
    evidence = evidence or {}
    evidence_keys = frozenset(k for ev in evidence.values() for k in ev if k in EVIDENCE.values())
    done, prints = [], {}
    for it in items:
        x, info = decode(Path(it["path"]))
        values = {}
        if x is not None:
            try:
                values = {"duration_s": len(x) / RATE, "digital_silence": not bool(np.any(x))}
                if not values["digital_silence"]:
                    fp = checks.fingerprint(x)
                    values = measure(x, fp)
                    prints[it["clip"]] = fp
            except Exception as e:  # a measurement bug on one clip must not stop the batch; it is recorded, not hidden
                x, values = None, {}
                info = {**info, "error": f"measurement failed: {type(e).__name__}: {str(e)[:120]}"}
        done.append((it, x is not None, info, values))
        del x
    rows = [{"id": it["clip"], "duration": v["duration_s"]} for it, ok, info, v in done if it["clip"] in prints]
    dup = checks.duplicates(rows, prints) if rows else {}
    part = partial_repeats([r["id"] for r in rows], prints, skip=set(dup)) if rows else {}
    out = []
    for it, ok, info, values in done:
        if it["clip"] in prints:
            first = dup.get(it["clip"])
            values["repeat_bit_error"] = checks.bit_error(prints[first], prints[it["clip"]]) if first else 1.0
            values["repeat_part_s"] = part.get(it["clip"], {}).get("seconds", 0.0)
        if ok:
            values.update({k: v for k, v in evidence.get(it["clip"], {}).items() if k in EVIDENCE.values()})
        rec = judge(it, np.zeros(1) if ok else None, info, values, tset, set_name, version, evidence_keys)
        if it["clip"] in dup:
            rec["checks"]["repeat"]["repeat_of"] = dup[it["clip"]]
        if it["clip"] in part:
            rec["checks"]["repeat_part"].update(part[it["clip"]])
        out.append(rec)
    return out


ANNOTATION_KEYS = ("hi_sentences", "hi_words")


def items_from_catalog(path: Path) -> list[dict]:
    """Catalog rows (dpipe.process) as gate items. The transcript origin and revision are the row's own (draft.origin, never
    guessed from the text); annotated rows carry the row for the transcript rules, and upstream errors keep their source."""
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        d = r.get("draft") or {}
        it = {"clip": r["id"], "path": str(path.parent / r["audio"]), "group": r["source"]["corpus"],
              "recording": f"{r['source']['corpus']}:{r['source']['source_file']}", "presenter": r.get("speaker_id"),
              "audio_sha256": r.get("sha256"), "start_s": r["source"].get("start"), "end_s": r["source"].get("end"),
              "transcript_origin": r.get("transcript_origin") or d.get("origin") or "unknown",
              "transcript_revision": r.get("transcript_revision") or d.get("revision")}
        if any(k in r for k in ANNOTATION_KEYS):
            it["annotation"] = r
        if "transcript_errors" in r:
            it["transcript_errors"], it["transcript_errors_source"] = r["transcript_errors"], r.get("transcript_errors_source")
        it.update({k: r[k] for k in HUMAN if k in r})
        out.append(it)
    return out


def items_from_labels(csv_path: Path, wav_dir: Path) -> list[dict]:
    out = []
    with open(csv_path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        it = {"clip": r["clip"], "path": str(wav_dir / f"{r['clip']}.wav"), "group": r.get("group"),
              "recording": r.get("recording") or r["clip"], "presenter": r.get("presenter") or None,
              "audio_sha256": r.get("audio_sha256") or None,
              "transcript_origin": r.get("transcript_origin") or r.get("origin") or "unknown",
              "transcript_revision": r.get("transcript_revision") or None}
        it.update({k: r[k] for k in HUMAN if r.get(k)})
        out.append(it)
    return out


def summary(recs: list[dict]) -> dict:
    """Aggregate counts per group: denominators, rejections by reason, warnings by check with the distinct recordings behind them.
    Hours: playback_hours_summed adds clip durations; source_interval_hours is the union of source intervals per recording (the PS
    count), over the clips that carry an interval; eligible counts release-eligible clips only. They are different numbers."""
    by = defaultdict(list)
    for r in recs:
        by[r["group"] or "?"].append(r)
    out = {}
    for g, rs in sorted(by.items()):
        warn_recs = defaultdict(set)
        for r in rs:
            for w in r["gate"]["warnings"]:
                warn_recs[w].add(r["recording"])
        spans = defaultdict(list)
        for r in rs:
            if isinstance(r.get("start_s"), (int, float)) and isinstance(r.get("end_s"), (int, float)):
                spans[r["recording"] or r["clip"]].append((r["start_s"], r["end_s"]))
        elig = [r for r in rs if r["gate"]["release_status"] == "eligible"]
        out[g] = {"clips": len(rs), "playback_hours_summed": round(sum(r["duration_s"] or 0 for r in rs) / 3600, 3),
                  "source_interval_hours": round(sum(union_seconds(v) for v in spans.values()) / 3600, 3),
                  "clips_with_source_interval": sum(len(v) for v in spans.values()),
                  "eligible_playback_hours_summed": round(sum(r["duration_s"] or 0 for r in elig) / 3600, 3),
                  "release_status": dict(Counter(r["gate"]["release_status"] for r in rs)),
                  "rejected_by": dict(Counter(x for r in rs for x in r["gate"]["reasons"])),
                  "warned_by": {w: {"clips": sum(w in r["gate"]["warnings"] for r in rs), "recordings": len(v)}
                                for w, v in sorted(warn_recs.items())}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("catalogs", nargs="*", type=Path)
    ap.add_argument("--wav-dir", type=Path); ap.add_argument("--labels", type=Path)
    ap.add_argument("--set", default="open_source", help="threshold set in gate_thresholds.json (open_source, creator)")
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, action="append", default=[], help="JSONL from scripts/gate_evidence_*.py, one per runner")
    a = ap.parse_args()
    items = [it for c in a.catalogs for it in items_from_catalog(c)]
    if a.labels:
        if not a.wav_dir:
            ap.error("--labels needs --wav-dir")
        items += items_from_labels(a.labels, a.wav_dir)
    if not items:
        ap.error("give catalogs or --labels with --wav-dir")
    evidence = defaultdict(dict)
    for p in a.evidence:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ev = json.loads(line)
                evidence[ev["clip"]].update({k: v for k, v in ev.items() if k != "clip"})
    recs = run(items, a.set, a.thresholds, evidence)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(json.dumps({"rule": RULE, "set": a.set, "clips": len(recs), "groups": summary(recs)}, indent=1))


if __name__ == "__main__":
    main()
