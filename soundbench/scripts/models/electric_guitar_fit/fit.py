#!/usr/bin/env python3
"""GPU-accelerated differentiable fit of electric_guitar (dry) to isolated notes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from scipy.signal import resample_poly, stft
import soundfile as sf
import tomli_w

from soundbench.scripts.models.banjo_fit import loss as b_loss
from soundbench.scripts.models.electric_guitar import render as engine_render
from soundbench.scripts.models.electric_guitar_fit import twin

SR = 48000
OPEN_MIDI = [64, 59, 55, 50, 45, 40]


def load_note(path: Path, string: int, fret: int, seconds: float):
    """Load, onset-align (5 ms pre-roll), pitch-measure, and RMS-normalize one note."""
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1).astype(np.float64)
    if sr != SR:
        g = math.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    y -= np.mean(y)
    frames = np.pad(y, (0, (-len(y)) % 48)).reshape(-1, 48)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    onset = max(0, int(np.flatnonzero(rms > 0.12 * rms.max())[0]) * 48 - 240)
    y = y[onset:]
    pitch = OPEN_MIDI[string - 1] + fret
    nominal = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)

    # Measure exact fundamental from lowest 5 harmonics (robust to bridge pickup comb).
    seg = y[4800:min(len(y), 38400)]
    nfft = 2 ** 18
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    ests = []
    for k in range(1, 6):
        cand = np.flatnonzero((freqs > nominal * k * 0.95) & (freqs < nominal * k * 1.05))
        if not len(cand):
            continue
        pk = cand[np.argmax(spec[cand])]
        if spec[pk] < 0.015 * spec.max():
            continue
        lg = np.log(spec[pk - 1:pk + 2] + 1e-20)
        shift = 0.5 * (lg[0] - lg[2]) / (lg[0] - 2 * lg[1] + lg[2])
        ests.append(((pk + shift) * SR / nfft / k, float(spec[pk]), k))
    if not ests:
        freq = nominal
    else:
        sel = ests[:2]
        freq = float(np.average([x[0] for x in sel], weights=[x[1] for x in sel]))

    count = round(seconds * SR)
    y = np.pad(y[:count], (0, max(0, count - len(y))))
    rms_raw = float(np.sqrt(np.mean(y ** 2)))
    y = y * (0.05 / max(rms_raw, 1e-10))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    meta = dict(
        path=str(path), string=int(string), fret=int(fret),
        pitch=int(pitch), open_midi=float(OPEN_MIDI[string - 1]),
        frequency=float(freq), tuning_cents=float(1200.0 * math.log2(freq / nominal)),
        onset_s=float(onset / SR), rms_raw=rms_raw, sha256=sha,
    )
    return y.astype(np.float32), meta


def load_egfx_split(pickup_dir: Path, train_frets=(0, 5, 12), val_frets=(3, 9), seconds=2.0):
    train_y, train_m, val_y, val_m = [], [], [], []
    for s in range(1, 7):
        for fr in train_frets:
            fp = pickup_dir / f"{s}-{fr}.wav"
            if fp.exists():
                y, m = load_note(fp, s, fr, seconds)
                train_y.append(y)
                train_m.append(m)
        for fr in val_frets:
            fp = pickup_dir / f"{s}-{fr}.wav"
            if fp.exists():
                y, m = load_note(fp, s, fr, seconds)
                val_y.append(y)
                val_m.append(m)
    return np.stack(train_y), train_m, np.stack(val_y), val_m


def build_config(q, *, pickup_name="bridge", output_gain=6.0):
    """Build a deployable electric_guitar config table from fitted physical parameters."""
    rates = np.asarray(q["rates"], dtype=float)
    t60_curve = (np.log(1000.0) / rates).tolist()
    t60_fund = [float(row[0]) for row in t60_curve]
    return {
        "engine": {
            "sample_rate": SR,
            "seed": 817,
            "tail_seconds": 1.6,
            "output_gain": float(output_gain),
            "silence_threshold": 1e-18,
        },
        "strings": {
            "open_midi": list(OPEN_MIDI),
            "string_detune_cents": [0.0] * 6,
            "max_fret": 22,
            "t60": t60_fund,
            "loss_mix": [0.10, 0.10, 0.10, 0.12, 0.12, 0.12],
            "dispersion": [-0.03, -0.03, -0.04, -0.05, -0.06, -0.07],
            "inharmonicity": [0.0] * 6,
            "dispersion_stages": np.asarray(q["stages"], dtype=float).tolist(),
            "decay_hz": twin.KNOTS.tolist(),
            "decay_t60": t60_curve,
            "polarization_mix": np.asarray(q["second_mix"], dtype=float).tolist(),
            "polarization_rate": np.asarray(q["second_rate"], dtype=float).tolist(),
            "polarization_cents": np.asarray(q["second_detune"], dtype=float).tolist(),
            "choke_seconds": 0.035,
            "pitch_smoothing_ms": 2.5,
            "release_hz": [80, 200, 500, 1200],
            "release_t60": [0.65, 0.55, 0.45, 0.35],
            "release_residual_multiplier": 3.0,
            "damping_glide_ms": 1.0,
            "refret_ms": 22.0,
            "refret_t60": 0.035,
            "max_bend_semitones": 2.0,
            "course_mix": 0.0,
            "course_octave": [0, 0, 12, 12, 12, 12],
            "course_detune_cents": [5.0, 4.5, 3.5, 3.0, 2.5, 2.0],
            "course_delay_ms": 2.0,
            "course_position_spread": 0.012,
        },
        "excitation": {
            "position": float(np.median(q["pluck_pos"])),
            "position_strings": np.asarray(q["pluck_pos"], dtype=float).tolist(),
            "jitter": 0.015,
            "pick_ms": float(np.median(q["pick_ms"])),
            "pick_ms_strings": np.asarray(q["pick_ms"], dtype=float).tolist(),
            "lowpass_hz": float(np.median(q["corner"])),
            "lowpass_hz_strings": np.asarray(q["corner"], dtype=float).tolist(),
            "velocity_exponent": 1.4,
            "velocity_corner_exponent": 0.35,
            "slide_noise": 0.0015,
            "pick_noise": 0.0,
            "contact_ms": 1.5,
            "restrike_keep": 0.5,
            "fractional_pluck": True,
        },
        "body": {
            "mix": 0.0,
            "frequency_hz": [130.0, 260.0, 480.0, 920.0],
            "t60_seconds": [0.08, 0.06, 0.045, 0.03],
            "weights": [1.0, 0.8, 0.5, 0.25],
        },
        "bridge": {"coupling": 0.0002},
        "pickup": {
            "position": [float(q["pickup_pos"])],
            "aperture": [float(q["pickup_ap"])],
            "weight": [1.0],
            "resonant_hz": float(q["pickup_fr"]),
            "resonant_q": float(q["pickup_q"]),
            "tone": 1.0,
            "tone_min_hz": 480.0,
        },
        "amp": {"bypass": True},
    }


def evaluate_runtime(cfg, notes, target, seconds):
    """Render notes through the Numba electric_guitar runtime and score against target."""
    c_det = copy.deepcopy(cfg)
    c_det["excitation"]["jitter"] = 0.0
    c_det["excitation"]["velocity_corner_exponent"] = 0.0
    c_det["bridge"]["coupling"] = 0.0
    c_det["amp"] = {"bypass": True}
    ys = []
    n_samples = target.shape[-1]
    for m in notes:
        matched_pitch = 69.0 + 12.0 * math.log2(m["frequency"] / 440.0)
        # 5 ms onset matches load_note pre-roll
        row = [[240, 0, m["string"] - 1, 0, matched_pitch, 127, 0, 0, 0, 0, 0]]
        y = engine_render(row, seconds + 0.02, owners=1, config=c_det, bypass_amp=True)[0, :n_samples]
        y = y * (0.05 / max(float(np.sqrt(np.mean(y ** 2))), 1e-12))
        ys.append(y)
    ys = np.stack(ys)
    prep = b_loss.prepare(jnp.array(target), notes)
    spec, env = b_loss.terms(jnp.array(ys), prep)
    return ys, dict(spectral=float(spec), partial_envelope=float(env), total=float(spec + 0.25 * env))


def plot_triptych(target, model, notes, out_path: Path, title: str):
    """A-weighted STFT spectrogram triptych: Real | Model | Difference (Model - Real)."""
    n_show = min(6, len(notes))
    fig, axes = plt.subplots(n_show, 3, figsize=(14, 2.3 * n_show), sharex=True, sharey=True)
    if n_show == 1:
        axes = axes[None, :]
    for i in range(n_show):
        f, t, Zr = stft(target[i], fs=SR, nperseg=2048, noverlap=1536)
        _, _, Zm = stft(model[i], fs=SR, nperseg=2048, noverlap=1536)
        mask = (f >= 60) & (f <= 8000)
        f_m = f[mask]
        # A-weighting approximation in dB
        f2 = f_m ** 2
        ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
        aw_db = 20 * np.log10(ra + 1e-20) + 2.0
        dr = 20 * np.log10(np.abs(Zr[mask]) + 1e-7) + aw_db[:, None]
        dm = 20 * np.log10(np.abs(Zm[mask]) + 1e-7) + aw_db[:, None]
        peak = max(float(dr.max()), float(dm.max()))
        dr -= peak
        dm -= peak
        diff = np.clip(dm - dr, -24, 24)
        ext = [t[0], t[-1], f_m[0], f_m[-1]]
        axes[i, 0].imshow(dr, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=-65, vmax=0)
        axes[i, 1].imshow(dm, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=-65, vmax=0)
        axes[i, 2].imshow(diff, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r", vmin=-24, vmax=24)
        axes[i, 0].set_ylabel(f"S{notes[i]['string']} F{notes[i]['fret']}\n({notes[i]['frequency']:.0f} Hz)", fontsize=8)
        if i == 0:
            axes[i, 0].set_title("Real (EGFxSet, A-wt dB)")
            axes[i, 1].set_title("Model (Runtime, A-wt dB)")
            axes[i, 2].set_title("Diff (Model - Real, ±24 dB)")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pickup-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pickup-pos", type=float, default=0.078)
    ap.add_argument("--pickup-fr", type=float, default=3200.0)
    ap.add_argument("--pickup-q", type=float, default=1.4)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--seconds", type=float, default=2.0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"JAX devices: {jax.devices()}", flush=True)
    train_y, train_m, val_y, val_m = load_egfx_split(args.pickup_dir, seconds=args.seconds)
    print(f"Loaded {len(train_m)} train notes, {len(val_m)} held-out val notes from {args.pickup_dir}", flush=True)

    # Shift JAX twin output by 240 samples (5 ms pre-roll) to match onset alignment.
    samples = train_y.shape[-1]
    prep_train = b_loss.prepare(jnp.array(train_y), train_m)
    prep_val = b_loss.prepare(jnp.array(val_y), val_m)

    p = twin.initial_parameters(args.pickup_pos, args.pickup_fr, args.pickup_q)
    pos_anchor = float(args.pickup_pos)

    def render_aligned(params, notes_meta):
        raw = twin.render_batch(params, notes_meta, samples)
        return jnp.pad(raw, ((0, 0), (240, 0)))[:, :samples]

    def train_loss(params):
        pred = render_aligned(params, train_m)
        spec, env = b_loss.terms(pred, prep_train)
        q = twin.physical(params)
        # Gentle physical anchor on pickup position (prevents pickup/pluck ambiguity)
        # and mild cross-string smoothness on pick/corner parameters.
        prior = (
            0.05 * ((q["pickup_pos"] - pos_anchor) / 0.04) ** 2
            + 0.005 * jnp.mean(jnp.diff(params["pick_ms"]) ** 2)
            + 0.005 * jnp.mean(jnp.diff(params["corner"]) ** 2)
            + 0.002 * jnp.mean(params["stages"] ** 2)
        )
        return spec + 0.30 * env + prior, (spec, env)

    @jax.jit
    def eval_val(params):
        pred = render_aligned(params, val_m)
        spec, env = b_loss.terms(pred, prep_val)
        return spec + 0.30 * env, spec, env

    schedule = optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))
    state = opt.init(p)

    @jax.jit
    def step(params, opt_state):
        (val, aux), grads = jax.value_and_grad(train_loss, has_aux=True)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, val, aux

    t0 = time.perf_counter()
    init_val, init_vspec, init_venv = eval_val(p)
    print(f"Initial held-out val: total={float(init_val):.4f} (spec={float(init_vspec):.4f}, env={float(init_venv):.4f})", flush=True)

    history = []
    best_val = float(init_val)
    best_p = p
    for k in range(1, args.steps + 1):
        p, state, tr_tot, (tr_spec, tr_env) = step(p, state)
        if k == 1 or k % 25 == 0 or k == args.steps:
            v_tot, v_spec, v_env = eval_val(p)
            vt = float(v_tot)
            if vt < best_val:
                best_val = vt
                best_p = p
            row = dict(step=k, train_total=float(tr_tot), train_spec=float(tr_spec), train_env=float(tr_env),
                       val_total=vt, val_spec=float(v_spec), val_env=float(v_env), elapsed_s=round(time.perf_counter() - t0, 1))
            history.append(row)
            print(f"  step {k:3d}/{args.steps} ({row['elapsed_s']:5.1f}s)  train={row['train_spec']:.4f}/{row['train_env']:.4f}  val={row['val_spec']:.4f}/{row['val_env']:.4f}", flush=True)

    q_best = {k: np.asarray(v) for k, v in twin.physical(best_p).items()}
    cfg = build_config(q_best, pickup_name=args.pickup_dir.name)

    # Verify exact runtime Numba parity on held-out notes!
    rt_val, rt_val_scores = evaluate_runtime(cfg, val_m, val_y, args.seconds)
    rt_train, rt_train_scores = evaluate_runtime(cfg, train_m, train_y, args.seconds)
    print(f"Runtime parity held-out: spec={rt_val_scores['spectral']:.4f}, env={rt_val_scores['partial_envelope']:.4f}, total={rt_val_scores['total']:.4f}", flush=True)
    print(f"Fitted pickup: pos={float(q_best['pickup_pos']):.4f} ap={float(q_best['pickup_ap']):.4f} fr={float(q_best['pickup_fr']):.0f} Hz Q={float(q_best['pickup_q']):.2f}", flush=True)

    (args.out / "preset_dry.toml").write_text(tomli_w.dumps(cfg))
    metrics = dict(
        pickup_dir=str(args.pickup_dir),
        train_count=len(train_m), val_count=len(val_m),
        initial_val=dict(total=float(init_val), spectral=float(init_vspec), partial_envelope=float(init_venv)),
        best_twin_val=best_val,
        runtime_train=rt_train_scores,
        runtime_val=rt_val_scores,
        physical={k: v.tolist() for k, v in q_best.items()},
        train_notes=train_m,
        val_notes=val_m,
        history=history,
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # Save held-out triptych and representative held-out WAV pairs (1 per string: fret 3)
    plot_triptych(val_y[::2], rt_val[::2], val_m[::2], args.out / "triptych_heldout.png",
                  f"Electric guitar dry fit ({args.pickup_dir.name}) — held-out fret 3 across 6 strings")
    for idx in range(0, len(val_m), 2):
        m = val_m[idx]
        sf.write(args.out / f"heldout_s{m['string']}_f{m['fret']}_real.wav", val_y[idx], SR, subtype="FLOAT")
        sf.write(args.out / f"heldout_s{m['string']}_f{m['fret']}_model.wav", rt_val[idx], SR, subtype="FLOAT")
    print(f"Wrote fit outputs to {args.out}", flush=True)


if __name__ == "__main__":
    main()
