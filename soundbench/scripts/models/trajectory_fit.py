"""Expressive multi-second player-trajectory grammar & GPU phrase fitter.

Fits an interpretable, low-dimensional, 100% deterministic, notation-controlled
player-gesture grammar over multi-second (5–10 s) real solo phrases using
`jax.lax.scan` + `jax.vmap` on GPU with multi-resolution STFT + log-RMS
envelope + modulation-spectrum loss.

Two grammars are defined:
- `WIND_GESTURE_DEFAULTS` / `apply_wind_gesture`: tongued pressure overshoot,
  attack curvature, intra-note breath swell arc, slur breath dip, lip glide,
  late-blooming pitch+breath vibrato, and release sag.
- `BOWED_GESTURE_DEFAULTS` / `apply_bowed_gesture`: Guettler bow-bite weight
  overshoot, onset contact-point draw-in, bow-speed phrase arc, bow-turn weight
  easing, slur ease, corridor-climbing `dynamics_force`, vibrato bloom, and
  release weight-lift taper.

When `[gesture]` is omitted from a preset, both grammars are exact no-ops.
During global GPU search, the bowed phrase fitter uses the fast single-string
waveguide approximation with Kaiser anti-aliasing decimation; held-out phrase
validation renders through the full four-string `fiddle.render` CPU engine.
"""
from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from soundbench.scripts.models import jax_fit as jf
from soundbench.scripts.models.jax_fit import run_gpu_global_fit

SR = 48000

WIND_GESTURE_KEYS = [
    "tongue_overshoot",
    "tongue_tau_s",
    "attack_curve",
    "swell_depth",
    "swell_peak",
    "slur_dip",
    "vibrato_delay_s",
    "vibrato_ramp_s",
    "vibrato_cents",
    "vibrato_hz",
    "vibrato_breath",
    "release_sag_cents",
]

WIND_GESTURE_BOUNDS = {
    "tongue_overshoot": (0.0, 0.45),
    "tongue_tau_s": (0.008, 0.06),
    "attack_curve": (0.55, 2.5),
    "swell_depth": (-0.25, 0.45),
    "swell_peak": (0.20, 0.80),
    "slur_dip": (0.0, 0.35),
    "vibrato_delay_s": (0.05, 0.65),
    "vibrato_ramp_s": (0.08, 0.65),
    "vibrato_cents": (0.0, 28.0),
    "vibrato_hz": (4.2, 6.8),
    "vibrato_breath": (0.0, 0.14),
    "release_sag_cents": (0.0, 18.0),
}

BOWED_GESTURE_KEYS = [
    "bite_overshoot",
    "onset_beta_shift",
    "swell_depth",
    "swell_peak",
    "turn_force_lift",
    "slur_ease",
    "dynamics_force",
    "vibrato_delay_s",
    "vibrato_ramp_s",
    "vibrato_cents",
    "vibrato_rate",
    "release_lift_power",
]

BOWED_GESTURE_BOUNDS = {
    "bite_overshoot": (0.0, 0.65),
    "onset_beta_shift": (0.0, 0.35),
    "swell_depth": (-0.25, 0.45),
    "swell_peak": (0.20, 0.80),
    "turn_force_lift": (0.0, 0.60),
    "slur_ease": (0.0, 0.40),
    "dynamics_force": (-0.25, 0.75),
    "vibrato_delay_s": (0.08, 0.70),
    "vibrato_ramp_s": (0.10, 0.70),
    "vibrato_cents": (0.0, 28.0),
    "vibrato_rate": (4.5, 7.0),
    "release_lift_power": (1.2, 4.5),
}


def build_wind_phrase_templates(rows, seconds, base_cfg=None, sr=SR):
    """Precompute per-sample note-local time, normalized progress, slur/release masks for GPU gesture evaluation."""
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    note_age = np.zeros(n, dtype=np.float32)
    note_u = np.zeros(n, dtype=np.float32)
    note_dur = np.ones(n, dtype=np.float32)
    is_active = np.zeros(n, dtype=np.float32)
    is_tongued = np.zeros(n, dtype=np.float32)
    slur_dist = np.full(n, 10.0, dtype=np.float32)
    rel_age = np.zeros(n, dtype=np.float32)
    in_release = np.zeros(n, dtype=np.float32)
    note_hz = np.full(n, 440.0, dtype=np.float32)
    bore_hz = np.full(n, 220.0, dtype=np.float32)
    vel_frac = np.full(n, 72.0 / 127.0, dtype=np.float32)

    from soundbench.scripts.models import chamber_winds as cw

    rows = sorted(rows, key=lambda r: r["time"])
    for k, r in enumerate(rows):
        a = max(0, min(n, round(r["time"] * sr)))
        b = max(0, min(n, round(r["off"] * sr)))
        nxt = min(n, round(rows[k + 1]["time"] * sr)) if k + 1 < len(rows) else n
        f = cw.frequency(r["pitch"], base_cfg) if base_cfg is not None else 440.0 * 2.0 ** ((r["pitch"] - 69.0) / 12.0)
        m, _ = cw.fingering("trumpet", int(round(r["pitch"])))
        note_hz[a:nxt] = f
        bore_hz[a:nxt] = f / m
        vel_frac[a:nxt] = r.get("velocity", 72) / 127.0

        prev = rows[k - 1] if k > 0 else None
        nxt_r = rows[k + 1] if k + 1 < len(rows) else None
        # Match chamber_winds.py: slur only on explicit slur flag or true overlap
        slur_in = bool(r.get("slur", False)) or (prev is not None and prev["off"] > r["time"])
        slur_out = (nxt_r is not None) and (bool(nxt_r.get("slur", False)) or r["off"] > nxt_r["time"])
        dur = max(r["off"] - r["time"], 1e-3)
        end = min(n, nxt) if slur_out else min(n, nxt, b + round(0.12 * sr))
        seg_t = np.arange(end - a, dtype=np.float32) / sr
        note_age[a:end] = seg_t
        note_dur[a:end] = dur
        note_u[a:end] = np.clip(seg_t / dur, 0.0, 1.0)
        is_active[a:end] = 1.0
        if not slur_in:
            is_tongued[a:end] = 1.0
        else:
            slur_dist = np.minimum(slur_dist, np.abs(t - r["time"]).astype(np.float32))
        if not slur_out and end > b:
            rel_age[b:end] = np.arange(end - b, dtype=np.float32) / sr
            in_release[b:end] = 1.0

    return dict(
        n=n,
        t=jnp.asarray(t),
        note_age=jnp.asarray(note_age),
        note_u=jnp.asarray(note_u),
        note_dur=jnp.asarray(note_dur),
        is_active=jnp.asarray(is_active),
        is_tongued=jnp.asarray(is_tongued),
        slur_dist=jnp.asarray(slur_dist),
        rel_age=jnp.asarray(rel_age),
        in_release=jnp.asarray(in_release),
        note_hz=jnp.asarray(note_hz),
        bore_hz=jnp.asarray(bore_hz),
        vel_frac=jnp.asarray(vel_frac),
    )


def wind_gesture_lanes_jax(tpl, g_vec, base_cfg, sr=SR):
    """Synthesize smooth sample-rate breath, tongue, and cents lanes from 12 gesture parameters."""
    tongue_over = g_vec[0]
    tongue_tau = g_vec[1]
    atk_curve = g_vec[2]
    swell_depth = g_vec[3]
    swell_peak = g_vec[4]
    slur_dip = g_vec[5]
    vib_delay = g_vec[6]
    vib_ramp = g_vec[7]
    vib_cents = g_vec[8]
    vib_hz = g_vec[9]
    vib_breath = g_vec[10]
    rel_sag = g_vec[11]

    p0 = jnp.float32(base_cfg["pressure"][0])
    p1 = jnp.float32(base_cfg["pressure"][1])
    p_slope = jnp.float32(base_cfg["pressure_slope"])
    atk_s = jnp.float32(base_cfg["attack_s"])
    rel_s = jnp.float32(base_cfg["release_s"])

    level = p0 * jnp.power(p1 / p0, tpl["vel_frac"]) * jnp.power(tpl["note_hz"] / 440.0, p_slope)

    # Tongued onset shape + pressure overshoot
    atk_raw = 1.0 - jnp.exp(-tpl["note_age"] / jnp.maximum(atk_s, 1e-4))
    atk_shaped = jnp.power(jnp.maximum(atk_raw, 1e-6), atk_curve)
    overshoot = 1.0 + tongue_over * jnp.exp(-tpl["note_age"] / jnp.maximum(tongue_tau, 1e-3))
    onset_mul = jnp.where(tpl["is_tongued"] > 0.5, atk_shaped * overshoot, 1.0)

    # Smooth intra-note messa di voce swell (warped sine peaking at swell_peak)
    # Only engage fully on notes >= 0.25 s
    u = tpl["note_u"]
    u_warp = jnp.where(
        u <= swell_peak,
        0.5 * u / jnp.maximum(swell_peak, 0.05),
        0.5 + 0.5 * (u - swell_peak) / jnp.maximum(1.0 - swell_peak, 0.05),
    )
    dur_gate = jnp.clip((tpl["note_dur"] - 0.15) / 0.35, 0.0, 1.0)
    swell = 1.0 + dur_gate * swell_depth * (jnp.sin(jnp.pi * u_warp) - 0.5)

    # Subtle dip at slur crossings
    slur_mul = 1.0 - slur_dip * jnp.exp(-((tpl["slur_dist"] / 0.020) ** 2))

    # Release decay
    rel_mul = jnp.where(tpl["in_release"] > 0.5, jnp.exp(-tpl["rel_age"] / (rel_s / 4.0)), 1.0)

    # Late-blooming vibrato (pitch + coupled breath)
    vib_env = jnp.clip((tpl["note_age"] - vib_delay) / jnp.maximum(vib_ramp, 0.02), 0.0, 1.0) * (1.0 - tpl["in_release"])
    vib_wave = vib_env * jnp.sin(2.0 * jnp.pi * vib_hz * jnp.maximum(0.0, tpl["note_age"] - vib_delay))
    cents = vib_cents * vib_wave - rel_sag * tpl["in_release"] * jnp.clip(tpl["rel_age"] / rel_s, 0.0, 1.0)
    breath_vib = 1.0 + vib_breath * vib_wave

    breath = jnp.maximum(level * onset_mul * swell * slur_mul * rel_mul * breath_vib * tpl["is_active"], 0.0)
    tongue = jnp.where(tpl["is_tongued"] > 0.5, jnp.exp(-tpl["note_age"] / 0.01) * rel_mul, 0.0) * tpl["is_active"]
    return breath, tongue, cents


def fit_wind_phrase_gesture_gpu(
    real_audio: np.ndarray,
    rows: list[dict],
    base_cfg: dict,
    *,
    double_hp: bool | None = None,
    lip_rest: float | None = None,
    bore_lp_pole: float | None = None,
    sobol_samples: int = 128,
    de_popsize: int = 48,
    de_generations: int = 25,
    cma_popsize: int = 32,
    cma_generations: int = 20,
    batch_size: int = 32,
    seed: int = 11,
):
    """Fit the 12-parameter wind gesture grammar to a multi-second real solo trumpet phrase on GPU."""
    if double_hp is None:
        double_hp = bool(base_cfg.get("bell_highpass", True))
    if lip_rest is None:
        lip_rest = float(base_cfg.get("lip_rest", 0.0))
    if bore_lp_pole is None:
        bore_lp_pole = float(base_cfg.get("bore_lp_pole", 0.0))
    seconds = len(real_audio) / float(SR)
    tpl = build_wind_phrase_templates(rows, seconds, base_cfg, SR)
    n = tpl["n"]
    target = real_audio[:n].astype(np.float32)
    target_n = jnp.asarray(target / (np.sqrt(np.mean(target ** 2)) + 1e-8))

    nfft = 1 << math.ceil(math.log2(n + 4096))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / SR)

    bb, ba = jf.bell_coeffs_jax(jnp.float32(base_cfg["bell_hz"]), jnp.float32(base_cfg["bell_q"]), SR)
    dc_b = jnp.array([1.0, -1.0], dtype=jnp.float32)
    dc_a = jnp.array([1.0, -0.9985], dtype=jnp.float32)
    H_hp = jf.butter1_hp_response(z_fft, jnp.float32(base_cfg["bell_hz"] if double_hp else 25.0), SR)
    H_eq = jf.peaking_eq_response(z_fft, jnp.float32(base_cfg["formant_hz"]), jnp.float32(base_cfg["formant_db"]), 1.2, SR)
    H_lp = jf.butter3_lp_response(z_fft, jnp.float32(base_cfg["lowpass_hz"]), SR)

    # Precompute 1 ms breath smooth & valve/slur glides
    from scipy.signal import butter, lfilter, sosfilt
    from soundbench.scripts.models import chamber_winds as cw
    from soundbench.scripts.models.note_random import wind_noise

    bore_glided = jnp.asarray(cw.glide(np.asarray(tpl["bore_hz"], float), base_cfg["valve_s"], SR), jnp.float32)
    note_glided = jnp.asarray(cw.glide(np.asarray(tpl["note_hz"], float), base_cfg["slur_s"] / 3.0, SR), jnp.float32)
    # Apply tuning table per note
    low_m = base_cfg["compass"][0]
    t_cents = np.asarray(base_cfg["tuning_cents"], float)
    raw_n = wind_noise(rows, n, SR, base_cfg["seed"], 0, 0)
    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 500.0 / SR)
    mouth_noise = jnp.asarray(lfilter([t_alpha], [1.0, t_alpha - 1.0], raw_n) / math.sqrt(t_alpha / (2.0 - t_alpha)), jnp.float32)
    air_sos = butter(2, [1500, 12000], btype="bandpass", fs=SR, output="sos")
    air_noise = jnp.asarray(sosfilt(air_sos, wind_noise(rows, n, SR, base_cfg["seed"], 0, 8171, normal=True)), jnp.float32)
    seed_sin = jnp.sin(2.0 * jnp.pi * jnp.cumsum(note_glided) / SR)

    p_alpha = 1.0 - math.exp(-1.0 / (0.001 * SR))
    H_smooth = p_alpha / (1.0 + (p_alpha - 1.0) * z_fft)

    pd_bell = jf.phase_delay_jax(bb, ba, note_glided, SR)
    pd_dc = jf.phase_delay_jax(dc_b, dc_a, note_glided, SR)
    w0 = 2.0 * jnp.pi * note_glided / SR
    z0 = jnp.exp(-1j * w0)
    pd_wall = jnp.where(
        bore_lp_pole > 1e-6,
        -jnp.angle((1.0 - bore_lp_pole) / (1.0 - bore_lp_pole * z0)) / w0,
        jnp.float32(0.0),
    )

    def render_one(g_vec):
        breath, tongue, cents = wind_gesture_lanes_jax(tpl, g_vec, base_cfg, SR)
        breath = jnp.maximum(jf.apply_freq_response(breath, H_smooth, nfft), 0.0)
        bend = jnp.exp2(cents / 1200.0)
        delay = jnp.maximum(SR / (bore_glided * jnp.power(bend, 0.6)) - pd_bell - pd_dc - pd_wall, 4.0)
        lip_hz = note_glided * jnp.float32(base_cfg["lip_ratio"]) * bend
        mouth = breath * (1.0 + jnp.float32(base_cfg["noise"]) * mouth_noise)
        seed_sig = jnp.float32(base_cfg["tongue"]) * tongue * seed_sin

        raw = jf.brass_scan(
            delay, lip_hz, mouth, seed_sig, SR,
            jnp.float32(base_cfg["lip_q"]), jnp.float32(base_cfg["zeta"]),
            bb, ba, jnp.float32(base_cfg["bell_gain"]), jnp.float32(base_cfg["steepening"]),
            lip_rest=jnp.float32(lip_rest), bore_lp_pole=jnp.float32(bore_lp_pole),
        )
        y = jf.apply_freq_response(raw, H_hp * H_eq, nfft)
        y = y + jnp.float32(base_cfg["breath_noise"]) * air_noise * jnp.sqrt(jnp.maximum(breath, 0.0)) * (1.0 + 3.0 * tongue)
        y = jf.apply_freq_response(y, H_lp, nfft)
        return y

    def eval_one(g_vec):
        y = render_one(g_vec)
        rms = jnp.sqrt(jnp.mean(y * y) + 1e-12)
        ok = jnp.all(jnp.isfinite(y)) & (rms > 1e-5)
        y_n = y / rms
        stft_l = jf.multi_scale_stft_loss(
            y_n, target_n,
            fft_sizes=(256, 512, 1024, 2048, 4096),
            sr=SR, a_weighted=True, fmin=120.0, fmax=10000.0,
        )
        env_l = jf.envelope_and_mod_loss(y_n, target_n, sr=SR, hop=480)
        return jnp.where(ok, stft_l + 0.8 * env_l, jnp.float32(50.0))

    eval_batch_jit = jax.jit(jax.vmap(eval_one))
    render_jit = jax.jit(render_one)

    def eval_batch(X_np):
        return np.asarray(eval_batch_jit(jnp.asarray(X_np, jnp.float32)), dtype=np.float64)

    bounds = [WIND_GESTURE_BOUNDS[k] for k in WIND_GESTURE_KEYS]
    # Neutral baseline point (matches plain chamber_winds with zero extra gesture)
    x0 = np.array([0.0, 0.02, 1.0, 0.0, 0.5, 0.0, 0.25, 0.25, 0.0, 5.2, 0.0, 0.0], dtype=np.float64)
    base_loss = float(eval_batch(x0[None, :])[0])

    res = run_gpu_global_fit(
        eval_batch, bounds, x0=x0,
        sobol_samples=sobol_samples, de_popsize=de_popsize, de_generations=de_generations,
        cma_popsize=cma_popsize, cma_generations=cma_generations,
        batch_size=batch_size, seed=seed, verbose=True,
    )
    fitted_dict = {k: round(float(v), 5) for k, v in zip(WIND_GESTURE_KEYS, res.x)}
    pred_base = np.asarray(render_jit(jnp.asarray(x0, jnp.float32)))
    pred_fit = np.asarray(render_jit(jnp.asarray(res.x, jnp.float32)))
    return dict(
        gesture=fitted_dict,
        baseline_loss=round(base_loss, 4),
        fitted_loss=round(float(res.fun), 4),
        wall_s=res.wall_s,
        nfev=res.nfev,
        stage_stats=res.stage_stats,
    ), pred_base, pred_fit


def build_bowed_phrase_templates(rows, seconds, config, sr=SR):
    """Precompute per-sample bowed-string phrase templates for multi-second GPU gesture fitting."""
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    note_age = np.zeros(n, dtype=np.float32)
    note_u = np.zeros(n, dtype=np.float32)
    note_dur = np.ones(n, dtype=np.float32)
    is_active = np.zeros(n, dtype=np.float32)
    is_slur = np.zeros(n, dtype=np.float32)
    slur_dist = np.full(n, 10.0, dtype=np.float32)
    turn_dist = np.full(n, 10.0, dtype=np.float32)
    rel_u = np.ones(n, dtype=np.float32)
    pitch_lane = np.full(n, float(rows[0]["pitch"]), dtype=np.float32)
    ratio_lane = np.full(n, 4.0, dtype=np.float32)
    dyn_lane = np.full(n, 0.75, dtype=np.float32)
    dir_lane = np.ones(n, dtype=np.float32)

    from soundbench.scripts.models import fiddle, fiddle_player as player

    table = config["player"]["table"]
    rows = sorted(rows, key=lambda r: r["time"])
    bow_dir = 1.0
    for k, r in enumerate(rows):
        a = max(0, min(n, round(r["time"] * sr)))
        b = max(0, min(n, round(r["off"] * sr)))
        nxt = min(n, round(rows[k + 1]["time"] * sr)) if k + 1 < len(rows) else n
        prev = rows[k - 1] if k > 0 else None
        nxt_r = rows[k + 1] if k + 1 < len(rows) else None
        slur_in = bool(r.get("slur", False)) and prev is not None and abs(prev["off"] - r["time"]) <= 0.025
        slur_out = nxt_r is not None and bool(nxt_r.get("slur", False)) and abs(r["off"] - nxt_r["time"]) <= 0.025
        if k > 0 and not slur_in:
            bow_dir = -bow_dir
            turn_dist = np.minimum(turn_dist, np.abs(t - r["time"]).astype(np.float32))
        if slur_in:
            slur_dist = np.minimum(slur_dist, np.abs(t - r["time"]).astype(np.float32))

        dur = max(r["off"] - r["time"], 1e-3)
        p_corr = float(r["pitch"]) + player.intonation(table, float(r["pitch"]))
        rat = float(player.force_ratio(table, float(r["pitch"])))
        dyn = float(r.get("dynamics", 0.75))

        pitch_lane[a:nxt] = p_corr
        ratio_lane[a:nxt] = rat
        dyn_lane[a:nxt] = dyn
        dir_lane[a:nxt] = bow_dir

        seg_t = np.arange(b - a, dtype=np.float32) / sr
        note_age[a:b] = seg_t
        note_dur[a:b] = dur
        note_u[a:b] = np.clip(seg_t / dur, 0.0, 1.0)
        is_active[a:b] = 1.0
        if slur_in:
            is_slur[a:b] = 1.0
        chg = 0.015 if slur_out else max(float(config["bow"]["change_seconds"]), 0.025)
        if not slur_out and b > a:
            rel_u[a:b] = np.clip((dur - seg_t) / chg, 0.0, 1.0)

    # Pick dominant string impedance for single-string phrase simulation
    s_dom = fiddle.assign_string(int(round(np.median([r["pitch"] for r in rows]))), config)
    return dict(
        n=n,
        t=jnp.asarray(t),
        note_age=jnp.asarray(note_age),
        note_u=jnp.asarray(note_u),
        note_dur=jnp.asarray(note_dur),
        is_active=jnp.asarray(is_active),
        is_slur=jnp.asarray(is_slur),
        slur_dist=jnp.asarray(slur_dist),
        turn_dist=jnp.asarray(turn_dist),
        rel_u=jnp.asarray(rel_u),
        pitch=jnp.asarray(pitch_lane),
        ratio=jnp.asarray(ratio_lane),
        dyn=jnp.asarray(dyn_lane),
        direction=jnp.asarray(dir_lane),
        impedance=float(config["strings"]["impedance"][s_dom]),
    )


def fit_bowed_phrase_gesture_gpu(
    real_audio: np.ndarray,
    rows: list[dict],
    config: dict,
    *,
    body_response_H: jnp.ndarray | None = None,
    sobol_samples: int = 96,
    de_popsize: int = 32,
    de_generations: int = 20,
    cma_popsize: int = 24,
    cma_generations: int = 15,
    batch_size: int = 32,
    seed: int = 19,
):
    """Fit the 12-parameter bowed-string gesture grammar to a multi-second solo phrase on GPU."""
    import json
    from scipy.signal import butter, sosfilt
    from soundbench.scripts.models import fiddle

    seconds = len(real_audio) / float(SR)
    tpl = build_bowed_phrase_templates(rows, seconds, config, SR)
    n = tpl["n"]
    target = real_audio[:n].astype(np.float32)
    target_n = jnp.asarray(target / (np.sqrt(np.mean(target ** 2)) + 1e-8))

    bank, phase, low = fiddle._loss(json.dumps(config["strings"], sort_keys=True))
    bank_j = jnp.asarray(bank, jnp.float32)
    phase_j = jnp.asarray(phase, jnp.float32)
    disp = jnp.float32(config["strings"]["dispersion"])
    coup = jnp.float32(config["strings"]["coupling"])
    ms = jnp.float32(config["bow"]["mu_static"])
    md = jnp.float32(config["bow"]["mu_dynamic"])
    vs = jnp.float32(config["bow"]["stribeck_velocity"])
    hyp = config["bow"].get("friction", "gaussian") == "hyperbolic"
    imp = jnp.float32(tpl["impedance"])

    # Precompute deterministic rosin grain & Kaiser decimation FIR
    from scipy.signal import firwin
    decim_h = jnp.asarray(firwin(41, 0.5, window=("kaiser", 5.0)), jnp.float32)
    rng = np.random.default_rng(config["engine"]["seed"])
    sos_g = butter(2, float(config["bow"]["roughness_hz"]), "lowpass", fs=SR, output="sos")
    imp_v = np.zeros(1 << 16); imp_v[0] = 1.0
    g_scale = math.sqrt(float(np.sum(sosfilt(sos_g, imp_v) ** 2)))
    base_rough = jnp.asarray(np.clip(float(config["bow"]["roughness"]) * sosfilt(sos_g, rng.normal(size=n)) / g_scale, -0.5, 0.5), jnp.float32)

    nfft = 1 << math.ceil(math.log2(n + 8192))
    if body_response_H is None:
        # Use shipped body FIR + modes as FFT response
        imp_body = np.zeros(8192, dtype=np.float64); imp_body[0] = 1.0
        body_ir = fiddle.body_filter(imp_body, config)
        H_body = jnp.fft.rfft(jnp.asarray(body_ir, jnp.float32), n=nfft)
    else:
        H_body = body_response_H

    pos0 = jnp.float32(config["bow"]["position"])
    spd0 = jnp.float32(config["bow"]["speed"])
    atk_s = jnp.float32(max(float(config["bow"]["attack_seconds"]), 0.035))
    bite_s = jnp.float32(min(float(config["bow"].get("bite_seconds", atk_s)), float(atk_s)))
    dyn_spd = jnp.float32(config["player"]["dynamics_speed"])
    dyn_pos = jnp.float32(config["player"]["dynamics_position"])

    def render_one(g_vec):
        bite_over = g_vec[0]
        onset_beta = g_vec[1]
        swell_depth = g_vec[2]
        swell_peak = g_vec[3]
        turn_lift = g_vec[4]
        slur_ease = g_vec[5]
        dyn_force = g_vec[6]
        vib_delay = g_vec[7]
        vib_ramp = g_vec[8]
        vib_cents = g_vec[9]
        vib_rate = g_vec[10]
        rel_pow = g_vec[11]

        u = tpl["note_u"]
        u_warp = jnp.where(
            u <= swell_peak,
            0.5 * u / jnp.maximum(swell_peak, 0.05),
            0.5 + 0.5 * (u - swell_peak) / jnp.maximum(1.0 - swell_peak, 0.05),
        )
        dur_gate = jnp.clip((tpl["note_dur"] - 0.15) / 0.35, 0.0, 1.0)
        swell = 1.0 + dur_gate * swell_depth * (jnp.sin(jnp.pi * u_warp) - 0.5)

        spd_base = jnp.clip(spd0 * jnp.exp(dyn_spd * (tpl["dyn"] - 0.75)), 0.01, 0.5)
        beta_base = jnp.clip(pos0 * jnp.exp(-dyn_pos * (tpl["dyn"] - 0.75)), 0.04, 0.3)
        beta = jnp.clip(beta_base * (1.0 + onset_beta * jnp.exp(-tpl["note_age"] / 0.12)), 0.04, 0.3)

        # Bow turn deceleration + simultaneous bow-weight easing
        turn_dip = 1.0 - 0.75 * jnp.exp(-((tpl["turn_dist"] / 0.022) ** 2))
        turn_f_mul = 1.0 - turn_lift * jnp.exp(-((tpl["turn_dist"] / 0.025) ** 2))
        slur_f_mul = 1.0 - slur_ease * jnp.exp(-((tpl["slur_dist"] / 0.022) ** 2))

        atk_env = jnp.where(tpl["is_slur"] > 0.5, 1.0, jnp.minimum(1.0, tpl["note_age"] / atk_s))
        bite_env = jnp.where(tpl["is_slur"] > 0.5, 1.0, jnp.minimum(1.0, tpl["note_age"] / bite_s))
        bite_surge = 1.0 + bite_over * jnp.exp(-tpl["note_age"] / 0.025) * (1.0 - tpl["is_slur"])
        rel_env = tpl["rel_u"]

        speed = tpl["direction"] * spd_base * swell * turn_dip * atk_env * rel_env * tpl["is_active"]
        ratio_eff = tpl["ratio"] * jnp.exp(dyn_force * (tpl["dyn"] - 0.75))
        force_nom = jnp.clip(2.0 * imp * jnp.abs(spd_base * swell) * ratio_eff * 0.12 / beta, 0.002, 1.0)
        force = jnp.clip(
            force_nom * bite_env * bite_surge * turn_f_mul * slur_f_mul * jnp.power(jnp.maximum(rel_env, 0.0), rel_pow) * tpl["is_active"],
            0.0, 1.0,
        )

        vib_env = jnp.clip((tpl["note_age"] - vib_delay) / jnp.maximum(vib_ramp, 0.02), 0.0, 1.0) * tpl["is_active"]
        pitch = tpl["pitch"] + (vib_cents / 100.0) * vib_env * jnp.sin(2.0 * jnp.pi * vib_rate * jnp.maximum(0.0, tpl["note_age"] - vib_delay))
        rough = base_rough * ((force > 1e-5) & (jnp.abs(speed) > 1e-4)).astype(jnp.float32)

        # Upsample x2 on device -> 96 kHz scan -> Kaiser anti-alias decimate x2 -> apply body
        bridge96, _ = jf.fiddle_single_scan(
            jnp.repeat(pitch, 2), jnp.repeat(force, 2), jnp.repeat(speed, 2),
            jnp.repeat(beta, 2), jnp.ones(2 * n, dtype=jnp.float32),
            jnp.repeat(rough, 2), jnp.zeros(2 * n, dtype=jnp.float32),
            bank_j, phase_j, low, imp, disp, coup, ms, md, vs,
            hyperbolic=hyp, rate=96000.0,
        )
        bridge48 = jnp.convolve(bridge96, decim_h, mode="same")[::2]
        return jf.apply_freq_response(bridge48, H_body, nfft)

    def eval_one(g_vec):
        y = render_one(g_vec)
        rms = jnp.sqrt(jnp.mean(y * y) + 1e-12)
        ok = jnp.all(jnp.isfinite(y)) & (rms > 1e-5)
        y_n = y / rms
        stft_l = jf.multi_scale_stft_loss(
            y_n, target_n, fft_sizes=(256, 512, 1024, 2048, 4096),
            sr=SR, a_weighted=True, fmin=80.0, fmax=10000.0,
        )
        env_l = jf.envelope_and_mod_loss(y_n, target_n, sr=SR, hop=480)
        return jnp.where(ok, stft_l + 0.8 * env_l, jnp.float32(50.0))

    eval_batch_jit = jax.jit(jax.vmap(eval_one))
    render_jit = jax.jit(render_one)

    def eval_batch(X_np):
        return np.asarray(eval_batch_jit(jnp.asarray(X_np, jnp.float32)), dtype=np.float64)

    bounds = [BOWED_GESTURE_BOUNDS[k] for k in BOWED_GESTURE_KEYS]
    x0 = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.4, 0.55, 12.0, 5.5, 3.0], dtype=np.float64)
    base_loss = float(eval_batch(x0[None, :])[0])

    res = run_gpu_global_fit(
        eval_batch, bounds, x0=x0,
        sobol_samples=sobol_samples, de_popsize=de_popsize, de_generations=de_generations,
        cma_popsize=cma_popsize, cma_generations=cma_generations,
        batch_size=batch_size, seed=seed, verbose=True,
    )
    fitted_dict = {k: round(float(v), 5) for k, v in zip(BOWED_GESTURE_KEYS, res.x)}
    pred_base = np.asarray(render_jit(jnp.asarray(x0, jnp.float32)))
    pred_fit = np.asarray(render_jit(jnp.asarray(res.x, jnp.float32)))
    return dict(
        gesture=fitted_dict,
        baseline_loss=round(base_loss, 4),
        fitted_loss=round(float(res.fun), 4),
        wall_s=res.wall_s,
        nfev=res.nfev,
        stage_stats=res.stage_stats,
    ), pred_base, pred_fit

