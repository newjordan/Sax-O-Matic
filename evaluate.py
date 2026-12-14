"""Title score only. Fixed clock and post-hoc fitted clock, not a perceptual metric."""

import json, numpy as np, subprocess, sys
from pathlib import Path

SR, HOP, FRAME = 12000, 240, 720


def decode(path: Path) -> np.ndarray:
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(pcm, "<f4").astype(float)


def pitches(x: np.ndarray) -> np.ndarray:
    """60 ms NSDF frames, 20 ms hop. -1 indicates quiet, uncertain or unpitched."""
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    out = np.full(len(frames), -1, dtype=int)
    floor = FRAME * (x.std() * 0.10) ** 2
    for left in range(0, len(frames), 256):
        a = frames[left : left + 256]
        a = a - a.mean(axis=1, keepdims=True)
        # Normalized autocorrelation at lags for ~80-1000 Hz. Choose the first
        # strong peak, not the maximum, to limit octave-down errors.
        energy = np.pad(np.cumsum(a * a, axis=1), ((0, 0), (1, 0)))
        ac = np.fft.irfft(abs(np.fft.rfft(a, 2048)) ** 2)[:, :152]
        den = energy[:, -1:] + energy[:, : FRAME - 152 : -1] - energy[:, :152]
        nsdf = 2 * ac / np.maximum(den, 1e-12)
        p = nsdf[:, 12:-1]
        peaks = np.where((p > nsdf[:, 11:-2]) & (p >= nsdf[:, 13:]), p, 0.0)
        best = peaks.max(axis=1)
        lag = 12 + np.argmax(peaks >= 0.90 * best[:, None], axis=1)
        u, v, w = nsdf[np.arange(len(a))[:, None], lag[:, None] + [-1, 0, 1]].T
        t = lag + np.clip(0.5 * (w - u) / np.maximum(2 * v - u - w, 1e-10), -0.5, 0.5)
        midi = 69 + 12 * np.log2(SR / (440 * t))
        voiced = (best >= 0.70) & (energy[:, -1] > floor)
        out[left : left + len(a)] = np.where(voiced, midi.round(), -1)
    return out


def evaluate(path):
    tr = pitches(decode(path))
    u, d, m = np.array(
        json.loads(
            Path(__file__).with_name("examples").joinpath("notes.json").read_text()
        )
    ).T
    windows = u[:, None] + d[:, None] * np.linspace(0.28, 0.72, 9)

    def fit(bpms, sh):
        best = -1
        for b in bpms:
            ix = np.rint((windows * 7.5 / b - sh[:, None, None] - 0.03) / 0.02).astype(
                int
            )
            y = tr[ix.clip(0, len(tr) - 1)]
            ok = (y >= 0) & (ix >= 0) & (ix < len(tr))
            exact = ((y == m[:, None]) & ok).mean(2)
            pc = (((y - m[:, None]) % 12 == 0) & ok).mean(2)
            q = (exact * 0.42 + pc * 0.58).mean(1)
            r = q.argmax()
            if q[r] > best:
                best = q[r]
                a = dict(
                    bpm=round(float(b), 2),
                    offset=round(float(sh[r]), 3),
                    exact=int((exact[r] > 0.5).sum()),
                    hits=int((pc[r] > 0.5).sum()),
                    count=len(m),
                    support=float(best),
                )
        return a

    return dict(
        fixed=fit([70], np.array([0])),
        fitted=fit(np.arange(65, 75, 0.1), np.arange(-1.4, 1.81, 0.02)),
    )


if __name__ == "__main__":
    print(json.dumps({p: evaluate(p) for p in sys.argv[1:]}))
