"""Per-clip acoustic features for the quality table (numpy only). Estimates, not calibrated measurements.
Definitions, samples and provisional thresholds: docs/SCORING.md."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .audio import RATE
from .segment import FRAME, frame_db, silence_runs

WADA_ALPHA = 0.4  # gamma shape of clean-speech amplitudes assumed by WADA-SNR (Kim and Stern 2008)
BAND_HZ = 250.0  # band width for the effective-bandwidth spectrum
BW_DROP_DB = 50.0  # a band counts as carrying signal if it is within this many dB of the loudest band
EDGE_S = 0.010  # the first / last 10 ms of a clip for onset_rel_db / offset_rel_db: wider windows also catch tightly trimmed onsets
TELEPHONE_MAX_HZ = 4500.0  # 8 kHz telephony stops at 4 kHz; a 4 kHz low-pass reads 4,250 Hz (band edge + leakage)


@lru_cache(maxsize=1)
def _wada_table() -> tuple[np.ndarray, np.ndarray]:
    """G = log(mean|x|) - mean(log|x|) for gamma(0.4) speech plus Gaussian noise at -20..100 dB SNR.
    Built by simulation with a fixed seed instead of copying the paper's table, so it is reproducible here."""
    rng = np.random.default_rng(0)
    n = 200_000
    s = rng.gamma(WADA_ALPHA, 1.0, n) * rng.choice([-1.0, 1.0], n)
    s /= np.sqrt((s ** 2).mean())
    w = rng.standard_normal(n)
    snrs = np.arange(-20.0, 101.0, 1.0)
    g = []
    for snr in snrs:
        a = np.abs(s * 10 ** (snr / 20) + w) + 1e-20
        g.append(np.log(a.mean()) - np.log(a).mean())
    return snrs, np.array(g)


def wada_snr(x: np.ndarray) -> float:
    """Blind SNR (dB) from the waveform amplitude distribution. Silent input returns -20 (the table floor)."""
    a = np.abs(x.astype(np.float64))
    a = a[a > 1e-10]
    if len(a) < 100:
        return -20.0
    g = np.log(a.mean()) - np.log(a).mean()
    snrs, table = _wada_table()  # G rises with SNR
    return float(np.interp(g, table, snrs, left=-20.0, right=100.0))


def wada_snr_speech(x: np.ndarray, pauses: list[tuple[float, float]]) -> float:
    """WADA-SNR on the speech stretches only (pause runs cut out). Whole-clip WADA reads noise-gated pauses (codec digital
    near-silence, Digital Green) as noise-free and hits the 100 dB ceiling; long pauses inflate it too. -20 under 0.5 s of speech."""
    keep = np.ones(len(x), dtype=bool)
    for a, b in pauses:
        keep[int(a * RATE):int(b * RATE)] = False
    return wada_snr(x[keep]) if keep.sum() >= RATE // 2 else -20.0


def split_pauses(pauses: list[tuple[float, float]], total: float) -> tuple[float, float]:
    """(edge, inner) pause seconds: runs touching the clip start or end are edge silence (lead-in, tail), the rest are inside."""
    edge = sum(b - a for a, b in pauses if a <= FRAME or b >= total - 2 * FRAME)
    return edge, sum(b - a for a, b in pauses) - edge


def band_spectrum(x: np.ndarray, loud_share: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Average power (dB) per BAND_HZ band over the loudest `loud_share` of 1024-sample frames (speech, not pauses)."""
    n, hop = 1024, 512
    if len(x) < n:
        return np.array([]), np.array([])
    idx = np.arange(0, len(x) - n + 1, hop)
    frames = np.stack([x[i:i + n] for i in idx]) * np.hanning(n)
    energy = (frames ** 2).sum(axis=1)
    keep = energy >= np.quantile(energy, 1 - loud_share)
    spec = (np.abs(np.fft.rfft(frames[keep], axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    edges = np.arange(0.0, RATE / 2 + BAND_HZ, BAND_HZ)
    band = np.array([spec[(freqs >= lo) & (freqs < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    return edges[1:], 10 * np.log10(band + 1e-20)


def effective_bandwidth(x: np.ndarray) -> float:
    """Upper edge (Hz) of the highest band within BW_DROP_DB of the loudest band. Unlike the 99% roll-off, this finds the
    real low-pass of the channel: telephone audio stops near 4 kHz, 16 kHz recordings near 8 kHz. 0.0 for silence."""
    top, db = band_spectrum(x)
    if len(db) == 0 or db.max() <= -150:
        return 0.0
    on = np.nonzero(db >= db.max() - BW_DROP_DB)[0]
    return float(top[on[-1]])


# Provisional pass/fail floor, rule "provisional-v1" (docs/SCORING.md): drops only clips that are unusable, not merely noisy;
# noise and telephone band are wanted. Set from the 20 Oct pilot (267 Rural Women v2 + 300 Digital Green clips); replace
# after Team G's gold set.
# v2 (#21 safety): noise is judged on speech frames (wada_snr_speech_db) and silence inside the clip (pause_ratio_inner), so
# noise-gated pauses and long lead-in / tail silence no longer decide pass or fail. Thresholds unchanged until the listening pass.
FLOOR = {"min_duration_s": 2.0, "max_clipping_ratio": 0.001, "min_speech_snr_db": 5.0, "max_pause_ratio_inner": 0.6,
         "min_rms_dbfs": -45.0, "min_bandwidth_hz_eff": 3000.0}


RULE = "provisional-v2"
NEEDS = ("duration_s", "clipping_ratio", "wada_snr_speech_db", "pause_ratio_inner", "rms_dbfs", "bandwidth_hz_eff")


def quality_check(f: dict) -> dict:
    """pass/fail of one clip's features against FLOOR, with the names of the failed checks."""
    missing = [k for k in NEEDS if k not in f]
    if missing:  # a catalog from before floor v2 (no wada_snr_speech_db / pause_ratio_inner): say how to fix it, not KeyError
        raise ValueError(f"features lack {', '.join(missing)}: the catalog predates floor {RULE}; recompute the features from the "
                         f"audio: re-run process.py on it, or pass --recompute to dpipe.scorereport, dpipe.checks or dpipe.supply --quality")
    fails = [name for name, bad in (
        ("too_short", f["duration_s"] < FLOOR["min_duration_s"]),
        ("clipping", f["clipping_ratio"] > FLOOR["max_clipping_ratio"]),
        ("too_noisy", f["wada_snr_speech_db"] < FLOOR["min_speech_snr_db"]),
        ("mostly_silence", f["pause_ratio_inner"] > FLOOR["max_pause_ratio_inner"]),
        ("too_quiet", f["rms_dbfs"] < FLOOR["min_rms_dbfs"]),
        ("muffled", f["bandwidth_hz_eff"] < FLOOR["min_bandwidth_hz_eff"])) if bad]
    return {"pass": not fails, "fails": fails, "rule": RULE}


def edge_level(seg: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt((seg.astype(np.float64) ** 2).mean()) + 1e-12))


def features(x: np.ndarray) -> dict:
    db = frame_db(x)
    noise, speech = np.percentile(db, 10), np.percentile(db, 90)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 if len(x) < 2**22 else None
    if spec is None:  # long clips: average over 1 s windows
        n = RATE
        w = np.hanning(n)
        spec = sum(np.abs(np.fft.rfft(x[i:i + n] * w)) ** 2 for i in range(0, len(x) - n, n)) if len(x) > n else np.zeros(n // 2 + 1)
        freqs = np.fft.rfftfreq(n, 1 / RATE)
    else:
        freqs = np.fft.rfftfreq(len(x), 1 / RATE)
    cum = np.cumsum(spec) / max(spec.sum(), 1e-12)
    pauses = silence_runs(db, min_pause_s=0.2)
    bw = effective_bandwidth(x)
    total = len(x) / RATE
    edge, inner = split_pauses(pauses, total)
    return {
        "duration_s": len(x) / RATE,
        "rms_dbfs": float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)),
        "peak": float(np.abs(x).max()),
        "clipping_ratio": float((np.abs(x) >= 0.999).mean()),
        "snr_db_est": float(speech - noise),  # frame-level dynamic range, kept for comparison; use wada_snr_db
        "wada_snr_db": wada_snr(x),  # whole clip, kept for comparison; the floor uses wada_snr_speech_db
        "wada_snr_speech_db": wada_snr_speech(x, pauses),
        # 99% energy roll-off: where speech energy sits (2-4 kHz), not the channel bandwidth; kept for comparison
        "bandwidth_hz_99": float(freqs[min(np.searchsorted(cum, 0.99), len(freqs) - 1)]),  # all-zero audio: no energy, top bin
        "bandwidth_hz_eff": bw,
        "telephone_band": bool(0 < bw <= TELEPHONE_MAX_HZ),
        "pause_ratio": float(sum(b - a for a, b in pauses) / (len(x) / RATE)),
        "n_pauses": len(pauses),
        "edge_silence_s": edge,
        "pause_ratio_inner": inner / max(total - edge, 1e-9),
        # level of the first / last EDGE_S relative to the speech level (p90 frame): near 0 dB means the clip starts or ends inside
        # loud speech, so a word may be cut (dpipe.checks warns). Pilot share above -6 dB at the start, 20 Oct: DG 0%, IV 5%, RW 7%,
        # Vaani 11%, Mann Ki Baat 35% (chunks cut from the broadcast at alignment boundaries)
        "onset_rel_db": edge_level(x[:int(EDGE_S * RATE)]) - float(speech) if len(db) else 0.0,
        "offset_rel_db": edge_level(x[-int(EDGE_S * RATE):]) - float(speech) if len(db) else 0.0,
    }
