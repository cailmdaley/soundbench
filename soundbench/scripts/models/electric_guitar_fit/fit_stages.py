#!/usr/bin/env python3
"""Fit amplifier/speaker on Guitar-TECHS DI->Amp pairs and spring tank on EGFxSet Clean->Spring."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.signal import coherence, correlate, resample_poly, stft, welch
import soundfile as sf

from soundbench.scripts.models.amplifier import amplify, spring_reverb_stage, SR


def _resample_48k(y, sr):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    return y - np.mean(y)


def _stft_loss(pred, target):
    loss = 0.0
    for win in (256, 1024, 4096):
        _, _, Zp = stft(pred, fs=SR, nperseg=win, noverlap=win * 3 // 4)
        _, _, Zt = stft(target, fs=SR, nperseg=win, noverlap=win * 3 // 4)
        mp, mt = np.abs(Zp), np.abs(Zt)
        fl = 1e-3 * float(mt.max()) + 1e-6
        lg = float(np.mean(np.abs(np.log(mp + fl) - np.log(mt + fl))))
        sc = float(np.linalg.norm(mp - mt) / (np.linalg.norm(mt) + 1e-8))
        loss += lg + sc
    return loss / 3.0


def _align_lag(x, y, max_lag=600):
    """Find sample lag where y lags x (mic propagation delay)."""
    n = min(len(x), len(y), SR * 10)
    xc = correlate(y[:n] / (np.std(y[:n]) + 1e-9), x[:n] / (np.std(x[:n]) + 1e-9), mode="full", method="fft")
    mid = n - 1
    window = xc[mid - max_lag:mid + max_lag + 1]
    return int(np.argmax(window) - max_lag)


def _segment_notes(x, y, win_s=1.2, max_notes=24):
    """Find isolated single-note onsets from continuous DI/amp tracks."""
    hop = 480  # 10 ms
    frames = np.pad(x, (0, (-len(x)) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thr = 0.08 * np.percentile(rms, 98)
    win = round(win_s * SR)
    pairs = []
    i = 5
    while i < len(rms) - int(win_s * 100) and len(pairs) < max_notes:
        if rms[i] > thr and rms[i - 1] <= thr * 0.6 and np.mean(rms[max(0, i - 5):i]) < thr * 0.5:
            start = max(0, (i - 1) * hop)
            if start + win <= len(x) and start + win <= len(y):
                xd = x[start:start + win].copy()
                ya = y[start:start + win].copy()
                # Normalize each pair by the DI RMS so amp gain/drive stays meaningful across notes
                s_di = float(np.sqrt(np.mean(xd ** 2))) + 1e-12
                s_am = float(np.sqrt(np.mean(ya ** 2))) + 1e-12
                if s_di > 1e-4 and s_am > 1e-4:
                    pairs.append((xd * (0.08 / s_di), ya * (0.08 / s_am)))
            i += int(win_s * 100)
        else:
            i += 1
    return pairs


def fit_amp_speaker(di_path: Path, amp_path: Path, out_dir: Path):
    """Fit valve amp + loudspeaker cabinet on Guitar-TECHS DI -> Amp-mic pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_raw, sr1 = sf.read(di_path, always_2d=True)
    y_raw, sr2 = sf.read(amp_path, always_2d=True)
    x = _resample_48k(x_raw, sr1)
    y = _resample_48k(y_raw, sr2)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    lag = _align_lag(x, y)
    if lag > 0:
        y = y[lag:]
        x = x[:len(y)]
    elif lag < 0:
        x = x[-lag:]
        y = y[:len(x)]
    print(f"[amp] Guitar-TECHS aligned lag={lag} samples ({lag / SR * 1000:.2f} ms), dur={len(x) / SR:.1f}s", flush=True)

    pairs = _segment_notes(x, y, win_s=1.0, max_notes=24)
    print(f"[amp] Segmented {len(pairs)} isolated DI->Amp note pairs", flush=True)
    train_pairs = pairs[::2]   # 12 train
    val_pairs = pairs[1::2]    # 12 held-out

    def unpack(v):
        return {
            "tone": float(np.clip(v[0], 0.05, 0.98)),
            "drive": float(np.clip(v[1], 0.0, 6.0)),
            "asymmetry": float(np.clip(v[2], -0.30, 0.30)),
            "sag": float(np.clip(v[3], 0.0, 0.6)),
            "speaker": {
                "highpass_hz": float(np.clip(v[4], 50.0, 180.0)),
                "resonance_hz": float(np.clip(v[5], 80.0, 240.0)),
                "resonance_db": float(np.clip(v[6], -3.0, 8.5)),
                "resonance_q": 1.1,
                "mid_dip_hz": float(np.clip(v[7], 350.0, 1800.0)),
                "mid_dip_db": float(np.clip(v[8], -9.0, 4.0)),
                "mid_dip_q": 0.75,
                "presence_hz": float(np.clip(v[9], 2600.0, 5600.0)),
                "presence_db": float(np.clip(v[10], -2.0, 16.0)),
                "presence_q": float(np.clip(v[11], 0.7, 4.5)),
                "lowpass_hz": float(np.clip(v[12], 5200.0, 9000.0)),
                "lowpass_order": 3,
            },
        }

    # Precompute empirical DI -> Amp transfer function (log-spaced bins, weighted by coherence)
    # on the training slice so speaker breakup resonances (4-6 kHz) get full weight alongside STFT loss.
    f_w, pxx_tr = welch(x[:len(x) // 2], fs=SR, nperseg=4096)
    _, pyy_tr = welch(y[:len(y) // 2], fs=SR, nperseg=4096)
    _, coh_tr = coherence(x[:len(x) // 2], y[:len(y) // 2], fs=SR, nperseg=4096)
    tf_edges = np.geomspace(85.0, 7200.0, 29)
    tf_target_db, tf_weights, tf_masks = [], [], []
    for lo, hi in zip(tf_edges[:-1], tf_edges[1:]):
        m = (f_w >= lo) & (f_w < hi)
        if not np.any(m):
            continue
        w_coh = float(np.median(coh_tr[m]))
        if w_coh < 0.45:
            continue
        g_db = float(10.0 * np.log10((np.sum(pyy_tr[m]) + 1e-18) / (np.sum(pxx_tr[m]) + 1e-18)))
        tf_target_db.append(g_db)
        tf_weights.append(w_coh)
        tf_masks.append(m)
    tf_target_db = np.array(tf_target_db, dtype=np.float64)
    tf_target_db -= float(np.mean(tf_target_db))
    tf_weights = np.array(tf_weights, dtype=np.float64)
    tf_weights /= float(np.sum(tf_weights))
    # Short broadband probe to evaluate the linear+nonlinear amp/speaker transfer function quickly
    probe = np.concatenate([xd for xd, _ in train_pairs[:6]])
    _, p_probe_in = welch(probe, fs=SR, nperseg=4096)

    def eval_stft(v, dataset):
        cfg = unpack(v)
        errs = []
        for xd, ya in dataset:
            yp = amplify(xd, cfg, sr=SR)
            yp = yp * (0.08 / (float(np.sqrt(np.mean(yp ** 2))) + 1e-12))
            errs.append(_stft_loss(yp, ya))
        return float(np.mean(errs))

    def eval_tf_rmse_db(v):
        cfg = unpack(v)
        yp = amplify(probe, cfg, sr=SR)
        _, p_out = welch(yp, fs=SR, nperseg=4096)
        mod_db = np.array([
            float(10.0 * np.log10((np.sum(p_out[m]) + 1e-18) / (np.sum(p_probe_in[m]) + 1e-18)))
            for m in tf_masks
        ], dtype=np.float64)
        mod_db -= float(np.mean(mod_db))
        return float(np.sqrt(np.sum(tf_weights * (mod_db - tf_target_db) ** 2)))

    def eval_joint(v):
        return eval_stft(v, train_pairs[:6]) + 0.045 * eval_tf_rmse_db(v)

    v0 = np.array([0.65, 0.4, 0.08, 0.04, 145.0, 165.0, 4.5, 1100.0, -5.0, 4800.0, 11.0, 1.8, 6800.0])
    # Baseline: raw DI with no amp/speaker vs real amp
    di_baseline = float(np.mean([_stft_loss(xd, ya) for xd, ya in val_pairs]))
    init_val = eval_stft(v0, val_pairs)
    init_tf = eval_tf_rmse_db(v0)
    print(f"[amp] Raw DI vs Amp held-out loss={di_baseline:.4f}, prior amp loss={init_val:.4f}, prior TF RMSE={init_tf:.2f} dB", flush=True)

    res = minimize(eval_joint, v0, method="Nelder-Mead",
                   options={"maxfev": 420, "xatol": 1e-2, "fatol": 1e-3})
    best_cfg = unpack(res.x)
    fit_train = eval_stft(res.x, train_pairs)
    fit_val = eval_stft(res.x, val_pairs)
    fit_tf = eval_tf_rmse_db(res.x)
    print(f"[amp] Fitted train={fit_train:.4f}, held-out val={fit_val:.4f}, TF RMSE={fit_tf:.2f} dB", flush=True)
    print(f"[amp] Best config: {json.dumps(best_cfg, indent=2)}", flush=True)

    # Plot 2-panel held-out comparison: (1) Held-out PSD, (2) Empirical DI->Amp transfer function vs model
    f_ref = None
    psds_di, psds_real, psds_mod = [], [], []
    for xd, ya in val_pairs:
        yp = amplify(xd, best_cfg, sr=SR)
        yp = yp * (0.08 / (float(np.sqrt(np.mean(yp ** 2))) + 1e-12))
        f_ref, p1 = welch(xd, fs=SR, nperseg=4096)
        _, p2 = welch(ya, fs=SR, nperseg=4096)
        _, p3 = welch(yp, fs=SR, nperseg=4096)
        psds_di.append(p1); psds_real.append(p2); psds_mod.append(p3)
    m = (f_ref >= 60) & (f_ref <= 12000)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    axes[0].semilogx(f_ref[m], 10 * np.log10(np.mean(psds_di, 0)[m] + 1e-15), label="Raw DI input", alpha=0.5, ls="--")
    axes[0].semilogx(f_ref[m], 10 * np.log10(np.mean(psds_real, 0)[m] + 1e-15), label="Real miked amp (Guitar-TECHS)", lw=2)
    axes[0].semilogx(f_ref[m], 10 * np.log10(np.mean(psds_mod, 0)[m] + 1e-15), label="Fitted amplifier.py stage", lw=2)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (dB)")
    axes[0].set_title(f"Held-out Guitar-TECHS DI → Amp-Mic ({len(val_pairs)} notes): loss {di_baseline:.3f} → {fit_val:.3f}")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Empirical held-out transfer function (second half of track, unseen by TF fit)
    f_ho, pxx_ho = welch(x[len(x) // 2:], fs=SR, nperseg=4096)
    _, pyy_ho = welch(y[len(y) // 2:], fs=SR, nperseg=4096)
    _, coh_ho = coherence(x[len(x) // 2:], y[len(y) // 2:], fs=SR, nperseg=4096)
    yp_ho = amplify(x[len(x) // 2:len(x) // 2 + SR * 12], best_cfg, sr=SR)
    _, p_x12 = welch(x[len(x) // 2:len(x) // 2 + SR * 12], fs=SR, nperseg=4096)
    _, p_m12 = welch(yp_ho, fs=SR, nperseg=4096)
    m_tf = (f_ho >= 80) & (f_ho <= 8500) & (coh_ho >= 0.45)
    m_ref = (f_ho >= 300) & (f_ho <= 600)
    tf_real = 10 * np.log10((pyy_ho + 1e-18) / (pxx_ho + 1e-18))
    tf_real -= float(np.median(tf_real[m_ref]))
    tf_mod = 10 * np.log10((p_m12 + 1e-18) / (p_x12 + 1e-18))
    tf_mod -= float(np.median(tf_mod[m_ref]))
    axes[1].semilogx(f_ho[m_tf], tf_real[m_tf], label="Real amp/speaker TF (held-out half, coh≥0.45)", lw=1.8, color="tab:orange")
    axes[1].semilogx(f_ho[m_tf], tf_mod[m_tf], label=f"Fitted amplifier.py TF (RMSE {fit_tf:.2f} dB)", lw=2.2, color="tab:green")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Transfer gain (dB re 300–600 Hz)")
    axes[1].set_title("Held-out speaker/cabinet transfer function (4–5 kHz presence peak)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "amp_speaker_heldout.png", dpi=115)
    plt.close(fig)

    out = dict(
        lag_samples=lag, train_count=len(train_pairs), val_count=len(val_pairs),
        di_baseline_val=di_baseline, prior_val=init_val, prior_tf_rmse_db=round(init_tf, 2),
        fitted_train=fit_train, fitted_val=fit_val, fitted_tf_rmse_db=round(fit_tf, 2),
        config=best_cfg,
    )
    (out_dir / "amp_fit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def fit_spring_reverb(clean_dir: Path, spring_dir: Path, out_dir: Path):
    """Fit dispersive 3-spring reverb tank on EGFxSet Clean -> Spring-Reverb pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 12 train pairs (frets 0, 7 across 6 strings) and 6 held-out pairs (fret 5 across 6 strings)
    def load_pairs(frets):
        out = []
        for s in range(1, 7):
            for fr in frets:
                fc = clean_dir / f"{s}-{fr}.wav"
                fs = spring_dir / f"{s}-{fr}.wav"
                if fc.exists() and fs.exists():
                    yc, sr1 = sf.read(fc, always_2d=True)
                    ys, sr2 = sf.read(fs, always_2d=True)
                    xc = _resample_48k(yc, sr1)[:SR * 3]
                    xs = _resample_48k(ys, sr2)[:SR * 3]
                    # Onset align each to its own attack so spring delay matches cleanly
                    for arr_name in ("xc", "xs"):
                        pass
                    fr_c = np.pad(xc, (0, (-len(xc)) % 48)).reshape(-1, 48)
                    o_c = max(0, int(np.flatnonzero(np.sqrt(np.mean(fr_c ** 2, 1)) > 0.12 * np.sqrt(np.mean(fr_c ** 2, 1)).max())[0]) * 48 - 240)
                    fr_s = np.pad(xs, (0, (-len(xs)) % 48)).reshape(-1, 48)
                    o_s = max(0, int(np.flatnonzero(np.sqrt(np.mean(fr_s ** 2, 1)) > 0.12 * np.sqrt(np.mean(fr_s ** 2, 1)).max())[0]) * 48 - 240)
                    xc = xc[o_c:o_c + SR * 2]
                    xs = xs[o_s:o_s + SR * 2]
                    n = min(len(xc), len(xs), SR * 2)
                    xc = xc[:n] * (0.05 / (float(np.sqrt(np.mean(xc[:n] ** 2))) + 1e-12))
                    xs = xs[:n] * (0.05 / (float(np.sqrt(np.mean(xs[:n] ** 2))) + 1e-12))
                    out.append((xc, xs, f"{s}-{fr}"))
        return out

    train_pairs = load_pairs((0, 7))
    val_pairs = load_pairs((5,))
    print(f"[spring] Loaded {len(train_pairs)} train, {len(val_pairs)} held-out Clean->Spring pairs", flush=True)

    def unpack(v):
        return dict(
            mix=float(np.clip(v[0], 0.05, 1.0)),
            decay_s=float(np.clip(v[1], 0.4, 4.5)),
            damping_hz=float(np.clip(v[2], 1200.0, 6000.0)),
            highpass_hz=float(np.clip(v[3], 80.0, 600.0)),
            dispersion=float(np.clip(v[4], 0.25, 0.78)),
            chirp_hz=float(np.clip(v[5], 2400.0, 5500.0)),
            coupling=float(np.clip(v[6], 0.05, 0.85)),
        )

    def eval_set(v, dataset):
        cfg = unpack(v)
        errs = []
        for xc, xs, _ in dataset:
            yp = spring_reverb_stage(xc, sr=SR, **cfg)
            yp = yp * (0.05 / (float(np.sqrt(np.mean(yp ** 2))) + 1e-12))
            errs.append(_stft_loss(yp, xs))
        return float(np.mean(errs))

    dry_baseline = float(np.mean([_stft_loss(xc, xs) for xc, xs, _ in val_pairs]))
    v0 = np.array([0.45, 1.8, 3200.0, 220.0, 0.58, 4000.0, 0.35])
    init_val = eval_set(v0, val_pairs)
    print(f"[spring] Dry vs Spring held-out loss={dry_baseline:.4f}, prior spring loss={init_val:.4f}", flush=True)

    bounds = [(0.05, 1.0), (0.4, 4.5), (1200.0, 6000.0), (80.0, 600.0), (0.25, 0.78), (2400.0, 5500.0), (0.05, 0.85)]
    res = minimize(lambda v: eval_set(v, train_pairs[:8]), v0, method="Nelder-Mead",
                   options={"maxfev": 200, "xatol": 1e-2, "fatol": 2e-3})
    best_cfg = unpack(res.x)
    fit_train = eval_set(res.x, train_pairs)
    fit_val = eval_set(res.x, val_pairs)
    print(f"[spring] Fitted train={fit_train:.4f}, held-out val={fit_val:.4f}", flush=True)
    print(f"[spring] Best config: {json.dumps(best_cfg, indent=2)}", flush=True)

    # Measure energy-decay curves (0..2s in 50ms hops) for Real Spring vs Model Spring vs Dry
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    t_grid = np.arange(0, 2.0, 0.05)
    for idx, (xc, xs, tag) in enumerate(val_pairs[:3]):
        yp = spring_reverb_stage(xc, sr=SR, **best_cfg)
        yp = yp * (0.05 / (float(np.sqrt(np.mean(yp ** 2))) + 1e-12))
        if idx == 1:  # string 2 fret 5 (E4)
            hop = round(0.05 * SR)
            for arr, lbl in ((xc, "Clean dry"), (xs, "Real Spring (EGFxSet)"), (yp, "Fitted Spring tank")):
                env = [20 * math.log10(float(np.sqrt(np.mean(arr[k * hop:(k + 1) * hop] ** 2))) + 1e-9) for k in range(len(t_grid))]
                axes[0].plot(t_grid, env, label=lbl, lw=1.8)
            axes[0].set_title(f"Decay envelope (held-out S{tag})")
            axes[0].set_xlabel("Time (s)")
            axes[0].set_ylabel("RMS (dBFS)")
            axes[0].legend()
            axes[0].grid(alpha=0.3)

            f_r, p_c = welch(xc[SR // 2:], fs=SR, nperseg=4096)
            _, p_s = welch(xs[SR // 2:], fs=SR, nperseg=4096)
            _, p_m = welch(yp[SR // 2:], fs=SR, nperseg=4096)
            m = (f_r >= 80) & (f_r <= 10000)
            axes[1].semilogx(f_r[m], 10 * np.log10(p_c[m] + 1e-15), label="Clean dry tail", alpha=0.5, ls="--")
            axes[1].semilogx(f_r[m], 10 * np.log10(p_s[m] + 1e-15), label="Real Spring tail", lw=1.8)
            axes[1].semilogx(f_r[m], 10 * np.log10(p_m[m] + 1e-15), label="Fitted Spring tail", lw=1.8)
            axes[1].set_title("Reverb tail spectrum (0.5–2.0 s)")
            axes[1].set_xlabel("Frequency (Hz)")
            axes[1].set_ylabel("PSD (dB)")
            axes[1].legend()
            axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "spring_heldout.png", dpi=110)
    plt.close(fig)

    out = dict(
        train_count=len(train_pairs), val_count=len(val_pairs),
        dry_baseline_val=dry_baseline, prior_val=init_val,
        fitted_train=fit_train, fitted_val=fit_val, config=best_cfg,
    )
    (out_dir / "spring_fit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gtechs-di", type=Path)
    ap.add_argument("--gtechs-amp", type=Path)
    ap.add_argument("--egfx-clean", type=Path)
    ap.add_argument("--egfx-spring", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.gtechs_di and args.gtechs_amp:
        fit_amp_speaker(args.gtechs_di, args.gtechs_amp, args.out)
    if args.egfx_clean and args.egfx_spring:
        fit_spring_reverb(args.egfx_clean, args.egfx_spring, args.out)


if __name__ == "__main__":
    main()
