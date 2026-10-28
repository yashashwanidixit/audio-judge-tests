"""Cut long audio into 10-60 s clips at pauses. Energy-based, numpy only (a VAD can replace `frame_db`)."""
from __future__ import annotations

import numpy as np

from .audio import RATE

FRAME = 0.02


def frame_db(x: np.ndarray) -> np.ndarray:
    n = int(FRAME * RATE)
    k = len(x) // n
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms)


def silence_runs(db: np.ndarray, margin_db: float = 12.0, min_pause_s: float = 0.30,
                 max_quiet_dbfs: float | None = None) -> list[tuple[float, float]]:
    """Runs of frames within `margin_db` of the noise floor (10th percentile level), at least `min_pause_s` long.
    A frame must also sit 10 dB under the speech level (90th percentile): without that, pause-free audio has
    floor == speech level and the whole file counts as one pause."""
    # Optional absolute ceiling is used only by the shared inner-silence gate.
    # Segmentation and other callers retain the original relative-energy rule.
    if len(db) == 0:
        return []
    floor, speech = np.percentile(db, 10), np.percentile(db, 90)
    threshold = min(floor + margin_db, speech - 10.0)
    if max_quiet_dbfs is not None:
        threshold = min(threshold, max_quiet_dbfs)
    quiet = db < threshold
    runs, start = [], None
    for i, q in enumerate(list(quiet) + [False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * FRAME >= min_pause_s:
                runs.append((start * FRAME, i * FRAME))
            start = None
    return runs


# Provisional absolute ceiling, calibrated on the saved 2,233-clip local pool.
# This is quiet-audio detection, not speech VAD or proof of digital silence.
INNER_SILENCE_MAX_DBFS = -40.0


def inner_silence_ratio(x: np.ndarray) -> float:
    """Internal quiet share after excluding quiet edges; frames must satisfy both
    the relative pause rule and the -40 dBFS ceiling. Keeps the 0.2 s minimum
    run and the existing 60% warning threshold in the gate configuration.
    Does not change segmentation, speech SNR, or other feature measurements.
    """
    if not len(x):
        return float("nan")
    total = len(x) / RATE
    pauses = silence_runs(frame_db(x), min_pause_s=0.2, max_quiet_dbfs=INNER_SILENCE_MAX_DBFS)
    edge = sum(b - a for a, b in pauses if a <= FRAME or b >= total - 2 * FRAME)
    inner = sum(b - a for a, b in pauses) - edge
    return float(inner / max(total - edge, 1e-9))


def segment(x: np.ndarray, min_s: float = 10.0, max_s: float = 60.0, **kw) -> list[dict]:
    """Greedy: from each start, cut at the centre of the latest pause that keeps the clip within max_s.
    Each segment records how it ended ('pause', 'hard' or 'end') so boundary quality can be reported."""
    total = len(x) / RATE
    db = frame_db(x)
    cuts = [((a + b) / 2, b - a) for a, b in silence_runs(db, **kw)]
    segs, start = [], 0.0
    while total - start > max_s:
        ok = [(c, p) for c, p in cuts if start + min_s <= c <= start + max_s]
        if ok:
            c, p = max(ok, key=lambda t: t[0])
            segs.append({"start": start, "end": c, "ended": "pause", "pause_s": p}); start = c
        else:  # no pause in range: cut at the quietest 20 ms frame (a breath or stop closure), never blindly at max_s
            # ponytail: energy minimum, not a word boundary guarantee; W drops edge words that the cut clips
            i0, i1 = int(np.ceil((start + min_s) / FRAME)), int((start + max_s) / FRAME)
            c = (i0 + int(np.argmin(db[i0:i1]))) * FRAME + FRAME / 2
            segs.append({"start": start, "end": c, "ended": "hard", "pause_s": 0.0}); start = c
    if total - start > 0.5:
        if segs and total - start < min_s and (total - segs[-1]["start"]) <= max_s:
            segs[-1]["end"], segs[-1]["ended"] = total, "end"
        else:
            segs.append({"start": start, "end": total, "ended": "end", "pause_s": 0.0})
    return segs
