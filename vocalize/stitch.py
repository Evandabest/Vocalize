"""Join separately spoken lines into one take with controlled pacing.

Each line is trimmed of silence, has its long inner pauses shortened and is
brought to a common level; the lines are then joined with a set gap after each.
The pauses, not the speech engine, set the cadence.
"""

import numpy as np
import soundfile as sf

_LEAD_SECONDS = 0.06
_TAIL_SECONDS = 0.3
_SILENCE_DB = -38  # relative to the line's loud frames
_LEVEL_RMS = 0.09
_PEAK = 0.99


def _tighten(y: np.ndarray, sr: int, max_pause: float) -> np.ndarray:
    """Trim one line, shorten its pauses to max_pause and level it."""
    hop = sr // 100  # 10 ms frames
    rms = np.array(
        [np.sqrt(np.mean(y[i : i + hop] ** 2)) for i in range(0, len(y) - hop, hop)]
    )
    if not rms.size or np.percentile(rms, 95) == 0:
        raise ValueError("a line produced no audible speech")
    voiced = 20 * np.log10(rms / np.percentile(rms, 95) + 1e-9) > _SILENCE_DB
    index = np.flatnonzero(voiced)
    start, end = max(0, index[0] - 4), min(len(voiced), index[-1] + 7)

    keep, i = [], start
    while i < end:
        j = i
        while j < end and voiced[j] == voiced[i]:
            j += 1
        if not voiced[i] and (j - i) * 0.01 > max_pause:
            half = int(max_pause * 50)
            keep += [(i, i + half), (j - half, j)]
        else:
            keep.append((i, j))
        i = j

    merged = []
    for first, last in keep:
        if merged and merged[-1][1] == first:
            merged[-1][1] = last
        else:
            merged.append([first, last])

    fade = int(0.005 * sr)
    parts = []
    for first, last in merged:
        part = y[first * hop : last * hop].copy()
        n = min(fade, len(part))
        if n:
            part[:n] *= np.linspace(0, 1, n)
            part[-n:] *= np.linspace(1, 0, n)
        parts.append(part)
    out = np.concatenate(parts)
    audible = out[np.abs(out) > 0.01]
    if audible.size:
        out *= _LEVEL_RMS / np.sqrt(np.mean(audible**2))
    return out


def stitch(takes: list, out_path: str) -> list:
    """Write ``takes``, a list of (wav path, gap_after, max_pause), as one WAV.

    Returns each line's (start, end) in the joined file, in seconds. The span is
    the line after trimming and pause shortening, without the gap that follows.
    """
    sr = None
    pieces = []
    spans = []
    position = 0  # samples written so far
    for path, gap_after, max_pause in takes:
        y, rate = sf.read(path, dtype="float32")
        y = y if y.ndim == 1 else y.mean(axis=1)
        if sr is None:
            sr = rate
            pieces.append(np.zeros(int(_LEAD_SECONDS * sr), np.float32))
            position = len(pieces[0])
        elif rate != sr:
            raise ValueError("lines have different sample rates")
        line = _tighten(y, sr, max_pause)
        gap = np.zeros(int(gap_after * sr), np.float32)
        spans.append((position / sr, (position + len(line)) / sr))
        position += len(line) + len(gap)
        pieces += [line, gap]
    pieces.append(np.zeros(int(_TAIL_SECONDS * sr), np.float32))

    out = np.concatenate(pieces)
    peak = np.abs(out).max()
    if peak > _PEAK:  # scale the whole take so levelled lines stay matched
        out *= _PEAK / peak
    sf.write(out_path, out, sr)
    return spans
