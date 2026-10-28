"""Audio plumbing: one pinned conversion to 24 kHz mono 16-bit, and WAV read/write with numpy."""
from __future__ import annotations

import hashlib
import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 24000


def ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0]


def to_24k_mono(src: Path, dst: Path, channel: int | None = None) -> None:
    """Resample with ffmpeg's default (swr) resampler; time axis is preserved, so source times carry over unchanged.
    channel=None downmixes; channel=k keeps only channel k (stereo calls with one speaker per side must not be mixed)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    mono = ["-ac", "1"] if channel is None else ["-af", f"pan=mono|c0=c{channel}"]
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), *mono, "-ar", str(RATE),
                    "-sample_fmt", "s16", "-map_metadata", "-1", str(dst)], check=True)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2), "expected 24 kHz mono s16"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
