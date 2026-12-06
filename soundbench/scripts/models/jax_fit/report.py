"""Shared held-out evaluation, loudness-matched audio pair export, and triptych figures."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm
import soundfile as sf

from soundbench.scripts.models.jax_fit.losses import partial_beating_metrics

SR = 48000


def _a_weight_db(f):
    f2 = np.asarray(f, dtype=np.float64) ** 2
    ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0


def _pad_for_lufs(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Pad time axis (axis 0) only to >=0.45 s for ITU-R BS.1770-4 measurement."""
    min_len = int(0.45 * sr)
    if x.shape[0] >= min_len:
        return x
    pad_w = [(0, min_len - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad_w)


def match_lufs(x: np.ndarray, target_lufs: float = -20.0, sr: int = SR) -> np.ndarray:
    """Normalize mono or `(samples, channels)` stereo audio to `target_lufs` LUFS."""
    meter = pyloudnorm.Meter(sr)
    y = np.asarray(x, dtype=np.float64)
    # Multiple passes handle decaying transients whose tail crosses the -70 LUFS absolute gate
    for _ in range(3):
        lufs = meter.integrated_loudness(_pad_for_lufs(y, sr))
        if not np.isfinite(lufs) or abs(target_lufs - lufs) < 0.01:
            break
        y = y * (10.0 ** ((target_lufs - lufs) / 20.0))
    return y


def write_loudness_matched_pair_mp3(
    real: np.ndarray,
    model: np.ndarray,
    out_mp3: Path,
    *,
    before: np.ndarray | None = None,
    target_lufs: float = -20.0,
    gap_s: float = 0.45,
    sr: int = SR,
) -> dict:
    """Export loudness-matched `real -> model` (or `real -> before -> after`) MP3 and return LUFS audit."""
    meter = pyloudnorm.Meter(sr)

    raw_clips = [real]
    labels = ["real"]
    if before is not None:
        raw_clips.append(before)
        labels.append("before")
    raw_clips.append(model)
    labels.append("after" if before is not None else "model")

    # Normalize to target_lufs; if any transient exceeds 0.92, lower the shared target
    # and re-normalize every clip directly so ITU-R BS.1770 gating stays identical across clips.
    clips = [match_lufs(c, target_lufs, sr) for c in raw_clips]
    peak = max(float(np.max(np.abs(c))) for c in clips)
    if peak > 0.92:
        eff_target = target_lufs + 20.0 * np.log10(0.92 / max(peak, 1e-9)) - 0.5
        clips = [match_lufs(c, float(eff_target), sr) for c in raw_clips]
        peak2 = max(float(np.max(np.abs(c))) for c in clips)
        if peak2 > 0.95:
            clips = [c * (0.95 / peak2) for c in clips]

    gap_shape = (round(gap_s * sr),) + clips[0].shape[1:]
    gap = np.zeros(gap_shape, dtype=np.float64)
    lufs_vals = {}
    for lbl, c in zip(labels, clips):
        lufs_vals[lbl] = round(float(meter.integrated_loudness(_pad_for_lufs(c, sr))), 2)

    pieces = []
    for i, c in enumerate(clips):
        if i > 0:
            pieces.append(gap)
        pieces.append(c)
    joined = np.concatenate(pieces, axis=0).astype(np.float32)

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        sf.write(tmp.name, joined, sr, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmp.name, "-c:a", "libmp3lame", "-b:a", "256k", str(out_mp3)],
            check=True,
        )
    return lufs_vals


def write_audio_mp3(audio: np.ndarray, out_mp3: Path, *, target_lufs: float = -18.0, sr: int = SR) -> float:
    """Normalize a phrase/clip to `target_lufs` and encode as 256 kbps MP3."""
    y = match_lufs(audio, target_lufs, sr)
    peak = float(np.max(np.abs(y)))
    if peak > 0.94:
        y = y * (0.94 / peak)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        sf.write(tmp.name, y.astype(np.float32), sr, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmp.name, "-c:a", "libmp3lame", "-b:a", "256k", str(out_mp3)],
            check=True,
        )
    meter = pyloudnorm.Meter(sr)
    return round(float(meter.integrated_loudness(_pad_for_lufs(y, sr))), 2)


def plot_comparison_triptych(
    real: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    f0: float,
    title: str,
    out_png: Path,
    *,
    sr: int = SR,
    fmax: float = 8000.0,
):
    """4-panel comparison: A-weighted spectrograms (real/before/after) + spectrum & beating summary."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    n, hop = 2048, 256
    f_spec = np.fft.rfftfreq(n, 1.0 / sr)
    aw = _a_weight_db(f_spec)

    for ax, sig, lbl in zip(axes[:3], (real, before, after), ("Recorded (real)", "Before (shipped)", "After (GPU physics)")):
        s = np.asarray(sig, dtype=np.float64)
        if len(s) >= n:
            frames = np.lib.stride_tricks.sliding_window_view(s, n)[::hop] * np.hanning(n)
            db = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + aw
            db -= db.max()
            ax.imshow(db.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma",
                      extent=[0, len(s) / sr, 0, sr / 2])
        ax.set_ylim(0, fmax)
        ax.set_title(lbl, fontsize=9)
        ax.set_xlabel("s")
        ax.set_ylabel("Hz (A-wt)")

    # Panel 4: Steady-state spectrum overlay + slow-beating depth
    ax = axes[3]
    for sig, lbl, col in ((real, "real", "#111111"), (before, "before", "#d95f02"), (after, "after", "#1b9e77")):
        s = np.asarray(sig, dtype=np.float64)
        a, b = int(0.15 * len(s)), int(0.85 * len(s))
        seg = s[a:b] if b - a > 1024 else s
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        ff = np.fft.rfftfreq(len(seg), 1.0 / sr)
        db = 20.0 * np.log10(spec + 1e-12)
        db -= np.max(db)
        # Smooth 1/12-oct envelope for readability
        grid = np.geomspace(max(50.0, f0 * 0.7), fmax, 200)
        env = np.array([np.max(db[(ff >= g * 0.94) & (ff <= g * 1.06)]) if np.any((ff >= g * 0.94) & (ff <= g * 1.06)) else -80.0 for g in grid])
        bm = partial_beating_metrics(seg, f0, sr)
        ax.semilogx(grid, env, color=col, lw=1.4, label=f"{lbl} (mod={bm['mean_mod_db']:.1f}dB)")
    ax.set_xlim(max(50.0, f0 * 0.7), fmax)
    ax.set_ylim(-70, 3)
    ax.set_xlabel("Hz")
    ax.set_ylabel("dB re peak")
    ax.set_title("Spectrum & slow mod", fontsize=9)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
