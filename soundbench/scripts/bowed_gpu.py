"""GPU-batched JAX tools for bowed strings (`fiddle.py`: viola, cello, fiddle).

1. `calibrate_compass_gpu`: sweeps a full compass x force ratios x vibratos
   at 96 kHz on GPU via the single-string waveguide twin to map Helmholtz
   corridors and intonation offsets.
2. `fit_wooden_body_gpu`: trains a deterministic causal wooden-corpus radiator
   (24 damped modes + minimum-phase envelope matching `fiddle._body`) with
   multi-scale A-weighted STFT and per-partial slow-modulation loss on GPU via
   `optax` Adam.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.signal import butter, firwin, sosfilt

from soundbench.scripts.models import fiddle, fiddle_player as player
from soundbench.scripts.models import jax_fit as jf

SR = 48000
RATE = 96000


def _make_noise_48k(seed, n, band, btype="lowpass"):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    sos = butter(2, band, btype=btype, fs=SR, output="sos")
    imp = np.zeros(1 << 16)
    imp[0] = 1.0
    scale = math.sqrt(float(np.sum(sosfilt(sos, imp) ** 2)))
    return (sosfilt(sos, rng.normal(size=n)) / scale).astype(np.float32)


def _build_calib_controls(
    pitches, ratios, config, duration=2.2, total_s=2.3,
    vibrato_cents_list=(0.0, 15.0),
    dyn_value=0.75,
    dynamics_force=0.0,
    seed=None,
):
    """Build batched 96 kHz control arrays matching `fiddle._Controls` (including wobble & drift)."""
    if seed is None:
        seed = int(config["engine"]["seed"])
    n48 = round(total_s * SR)
    t = np.arange(n48, dtype=np.float64) / SR
    bow = config["bow"]
    P_cfg = config["player"]
    pos0 = float(bow["position"])
    spd0 = float(bow["speed"])
    atk_s = max(float(bow["attack_seconds"]), 0.035)
    bite_s = min(float(bow.get("bite_seconds", atk_s)), atk_s)
    chg_s = max(float(bow["change_seconds"]), 0.025)
    dyn_spd = float(P_cfg["dynamics_speed"])
    dyn_pos = float(P_cfg["dynamics_position"])
    rough_amp = float(bow["roughness"])
    rough_hz = float(bow["roughness_hz"])
    wob_band = tuple(bow["wobble_hz"])
    spd_wob = float(bow["speed_wobble"])
    prs_wob = float(bow["pressure_wobble"])
    drift = float(P_cfg.get("drift", 0.0))
    drift_band = tuple(P_cfg.get("drift_hz", [0.05, 0.6]))

    # Exact fiddle._Controls noise streams per string
    noise_by_str = [_make_noise_48k([seed, 911, s], n48, rough_hz, "lowpass") for s in range(4)]
    arm_by_str = [1.0 + np.clip(spd_wob * _make_noise_48k([seed, 1213, 0, s], n48, wob_band, "bandpass"), -0.5, 0.5) for s in range(4)]
    hand_by_str = [1.0 + np.clip(prs_wob * _make_noise_48k([seed, 1213, 1, s], n48, wob_band, "bandpass"), -0.5, 0.5) for s in range(4)]
    if drift > 0.0:
        drift_b = [np.exp(drift * _make_noise_48k([seed, 1409, 0, s], n48, drift_band, "bandpass")) for s in range(4)]
        drift_f = [np.exp(drift * _make_noise_48k([seed, 1409, 1, s], n48, drift_band, "bandpass")) for s in range(4)]
        drift_s = [np.exp(drift * _make_noise_48k([seed, 1409, 2, s], n48, drift_band, "bandpass")) for s in range(4)]
    else:
        drift_b = drift_f = drift_s = [np.ones(n48, dtype=np.float32)] * 4

    # Envelope curves shared by all trajectories
    b_shape = player.bow_shape(t, duration, phrase_end=False)
    atk_env = np.minimum(1.0, t / atk_s)
    bite_env = np.minimum(1.0, t / bite_s)
    rel_env = np.clip((duration - t) / chg_s, 0.0, 1.0)
    active = (t < duration).astype(np.float64)
    env = atk_env * rel_env * active
    lift = bite_env * (rel_env ** 3) * active

    pole = math.exp(-1.0 / (0.002 * SR))
    from scipy.signal import lfilter

    speed_dyn = float(np.clip(spd0 * math.exp(dyn_spd * (dyn_value - 0.75)), 0.01, 0.5))
    beta_dyn = float(np.clip(pos0 * math.exp(-dyn_pos * (dyn_value - 0.75)), 0.04, 0.3))
    ratio_mult = math.exp(dynamics_force * (dyn_value - 0.75))

    Ps, Fs, Ss, Bs, Rs, Imps, Meta = [], [], [], [], [], [], []
    vib_delay = float(P_cfg["vibrato_delay"])
    vib_ramp = float(P_cfg["vibrato_ramp"])
    vib_rate = float(P_cfg["vibrato_rate"])
    vib_env = np.clip((t - vib_delay) / vib_ramp, 0.0, 1.0)

    for pitch in pitches:
        s = fiddle.assign_string(int(pitch), config)
        imp = float(config["strings"]["impedance"][s])
        noise_s = noise_by_str[s]
        arm_s, hand_s = arm_by_str[s], hand_by_str[s]
        db_s, df_s, ds_s = drift_b[s], drift_f[s], drift_s[s]
        for ratio in ratios:
            spd_arr = speed_dyn * b_shape * env
            frc_arr = player.normal_force(ratio * ratio_mult, np.abs(speed_dyn * b_shape), beta_dyn, imp) * lift
            frc_arr = lfilter([1.0 - pole], [1.0, -pole], frc_arr)
            spd_arr = lfilter([1.0 - pole], [1.0, -pole], spd_arr)
            moving = (frc_arr > 1e-5) & (np.abs(spd_arr) > 1e-4)
            rgh_arr = np.clip(rough_amp * noise_s, -0.5, 0.5) * moving
            frc_arr = frc_arr * arm_s * hand_s * df_s
            spd_arr = spd_arr * arm_s * ds_s
            beta_arr = np.clip(beta_dyn * db_s, 0.04, 0.3).astype(np.float32)

            for vib_c in vibrato_cents_list:
                if vib_c > 0.0 and abs(pitch - config["strings"]["open_midi"][s]) > 0.01:
                    p_arr = pitch + (vib_c / 100.0) * np.sin(2.0 * np.pi * vib_rate * np.maximum(0.0, t - vib_delay)) * vib_env
                else:
                    p_arr = np.full(n48, float(pitch), dtype=np.float64)
                Ps.append(p_arr.astype(np.float32))
                Fs.append(frc_arr.astype(np.float32))
                Ss.append(spd_arr.astype(np.float32))
                Bs.append(beta_arr)
                Rs.append(rgh_arr.astype(np.float32))
                Imps.append(imp)
                Meta.append((int(pitch), s, float(ratio), float(vib_c)))

    return (
        np.stack(Ps), np.stack(Fs), np.stack(Ss), np.stack(Bs), np.stack(Rs),
        np.asarray(Imps, dtype=np.float32), Meta,
    )


def make_fiddle_gpu_batch_runner(config):
    """Build a JITted GPU runner taking 48 kHz control batches `(B, N48)` -> `(bridge_48k, stick_48k)`."""
    bank, phase, low = fiddle._loss(json.dumps(config["strings"], sort_keys=True))
    bank_j = jnp.asarray(bank, jnp.float32)
    phase_j = jnp.asarray(phase, jnp.float32)
    disp = jnp.float32(config["strings"]["dispersion"])
    coup = jnp.float32(config["strings"]["coupling"])
    ms = jnp.float32(config["bow"]["mu_static"])
    md = jnp.float32(config["bow"]["mu_dynamic"])
    vs = jnp.float32(config["bow"]["stribeck_velocity"])
    hyp = config["bow"].get("friction", "gaussian") == "hyperbolic"
    decim_h = jnp.asarray(firwin(41, 0.5, window=("kaiser", 5.0)), jnp.float32)

    def run_one(p48, f48, s48, b48, r48, imp):
        # Repeat x2 on device to avoid 2x host-to-device bandwidth!
        p96 = jnp.repeat(p48, 2)
        f96 = jnp.repeat(f48, 2)
        s96 = jnp.repeat(s48, 2)
        b96 = jnp.repeat(b48, 2)
        r96 = jnp.repeat(r48, 2)
        damp96 = jnp.ones_like(p96)
        exc96 = jnp.zeros_like(p96)
        bridge96, stick96 = jf.fiddle_single_scan(
            p96, f96, s96, b96, damp96, r96, exc96,
            bank_j, phase_j, low, imp, disp, coup, ms, md, vs,
            hyperbolic=hyp, rate=float(RATE),
        )
        # Centered Kaiser anti-aliasing FIR matching `fiddle._Decimator`
        bridge_aa = jnp.convolve(bridge96, decim_h, mode="same")
        return bridge_aa[::2], stick96[::2]

    return jax.jit(jax.vmap(run_one))


def calibrate_compass_gpu(
    config,
    *,
    pitches=None,
    ratios=None,
    batch_size=512,
    verbose=True,
):
    """GPU full-compass Helmholtz corridor calibration (matching `bowed_calibrate.py`)."""
    t0 = time.perf_counter()
    opens = config["strings"]["open_midi"]
    if pitches is None:
        pitches = list(range(min(opens), max(opens) + config["strings"]["max_semitones"] + 1))
    if ratios is None:
        ratios = np.geomspace(1.2, 15.0, 25)
    windows = [(0.4, 0.75), (1.0, 1.35), (1.7, 2.05)]

    Ps, Fs, Ss, Bs, Rs, Imps, Meta = _build_calib_controls(pitches, ratios, config)
    runner = make_fiddle_gpu_batch_runner(config)

    # Evaluate Helmholtz window checks directly on GPU!
    win_slices = [(round(a * SR), round(b * SR)) for a, b in windows]

    @jax.jit
    def check_windows(sticks_b, f0_b):
        slips_list, stuck_list = [], []
        for a, b in win_slices:
            sl, st = jf.helmholtz_metrics_jax(sticks_b[:, a:b], f0_b, SR)
            slips_list.append(sl)
            stuck_list.append(st)
        return jnp.stack(slips_list, axis=1), jnp.stack(stuck_list, axis=1)

    total = len(Meta)
    all_slips = np.empty((total, len(windows)), dtype=np.float32)
    all_stuck = np.empty((total, len(windows)), dtype=np.float32)
    # Also retain steady bridge audio for pitch-flattening cents estimation on winning ratio
    f0_all = np.asarray([440.0 * 2.0 ** ((m[0] - 69) / 12.0) for m in Meta], dtype=np.float32)

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        m = end - start
        if m < batch_size:
            pad = batch_size - m
            def _pad(arr):
                return jnp.asarray(np.concatenate([arr[start:end], np.repeat(arr[end - 1:end], pad, axis=0)], axis=0))
            _, sticks = runner(_pad(Ps), _pad(Fs), _pad(Ss), _pad(Bs), _pad(Rs), _pad(Imps))
            sl, st = check_windows(sticks, _pad(f0_all))
            all_slips[start:end] = np.asarray(sl[:m])
            all_stuck[start:end] = np.asarray(st[:m])
        else:
            _, sticks = runner(
                jnp.asarray(Ps[start:end]), jnp.asarray(Fs[start:end]),
                jnp.asarray(Ss[start:end]), jnp.asarray(Bs[start:end]),
                jnp.asarray(Rs[start:end]), jnp.asarray(Imps[start:end]),
            )
            sl, st = check_windows(sticks, jnp.asarray(f0_all[start:end]))
            all_slips[start:end] = np.asarray(sl)
            all_stuck[start:end] = np.asarray(st)

    # Aggregate per pitch x ratio (across vibrato=0 and vibrato=15)
    n_r = len(ratios)
    notes_out = []
    null_count = 0
    single_count = 0
    widths = []

    win_ratios = []
    for pi, pitch in enumerate(pitches):
        s = fiddle.assign_string(int(pitch), config)
        ok_flags = []
        scores = []
        for ri, r_val in enumerate(ratios):
            i0 = (pi * n_r + ri) * 2
            i1 = i0 + 1
            slips_6 = np.concatenate([all_slips[i0], all_slips[i1]])
            stuck_6 = np.concatenate([all_stuck[i0], all_stuck[i1]])
            dev = np.abs(slips_6 - 1.0)
            ok = bool(np.median(dev) <= 0.1 and np.max(dev) <= 0.5 and np.all(stuck_6 > 0.55) and r_val <= 15.0)
            sc = float(np.min(-4.0 * dev - 4.0 * np.maximum(0.0, 0.55 - stuck_6)))
            ok_flags.append(ok)
            scores.append(sc)
        best_run, run_start = (0, 0), None
        for idx_r, good in enumerate(ok_flags + [False]):
            if good and run_start is None:
                run_start = idx_r
            elif not good and run_start is not None:
                best_run = max(best_run, (idx_r - run_start, run_start))
                run_start = None
        length, first = best_run
        if length > 0:
            ratio_chosen = float(math.sqrt(ratios[first] * ratios[first + length - 1]))
            corridor = [round(float(ratios[first]), 3), round(float(ratios[first + length - 1]), 3)]
            w_mult = ratios[first + length - 1] / ratios[first]
            widths.append(w_mult)
            if length == 1:
                single_count += 1
        else:
            ratio_chosen = float(ratios[int(np.argmax(scores))])
            corridor = None
            null_count += 1
            widths.append(0.0)
        win_ratios.append((pitch, s, ratio_chosen, corridor))

    # Measure pitch flattening (cents) for all 46 winning ratios in ONE GPU batch!
    n48 = round(2.3 * SR)
    Ps_c, Fs_c, Ss_c, Bs_c, Rs_c, Imps_c = [], [], [], [], [], []
    for pitch, s, ratio_chosen, _ in win_ratios:
        p1, f1, s1, b1, r1, i1, _ = _build_calib_controls(
            [pitch], [ratio_chosen], config, vibrato_cents_list=(0.0,),
        )
        Ps_c.append(p1[0]); Fs_c.append(f1[0]); Ss_c.append(s1[0])
        Bs_c.append(b1[0]); Rs_c.append(r1[0]); Imps_c.append(i1[0])
    bridges_c, _ = runner(
        jnp.asarray(np.stack(Ps_c)), jnp.asarray(np.stack(Fs_c)),
        jnp.asarray(np.stack(Ss_c)), jnp.asarray(np.stack(Bs_c)),
        jnp.asarray(np.stack(Rs_c)), jnp.asarray(np.asarray(Imps_c, np.float32)),
    )
    bridges_np = np.asarray(bridges_c)

    from soundbench.scripts.fiddle_check import estimate_pitch
    for idx_p, (pitch, s, ratio_chosen, corridor) in enumerate(win_ratios):
        y = bridges_np[idx_p, round(0.4 * SR):round(2.05 * SR)]
        target = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        cents = float(1200.0 * np.log2(estimate_pitch(y, target) / target))
        cents = cents if abs(cents) <= 20.0 else 0.0
        notes_out.append(dict(
            pitch=int(pitch),
            ratio=round(ratio_chosen, 3),
            cents=round(cents, 2),
            corridor=corridor,
        ))

    wall_s = time.perf_counter() - t0
    summary = dict(
        pitches=len(pitches),
        null_corridors=null_count,
        single_step_corridors=single_count,
        min_width_mult=round(float(min(widths)), 3),
        median_width_mult=round(float(np.median(widths)), 3),
        wall_s=round(wall_s, 2),
    )
    if verbose:
        print(
            f"[calibrate_gpu] {len(pitches)} pitches x {len(ratios)} ratios x 2 vib in {wall_s:.2f}s | "
            f"null={null_count}, single_step={single_count}, med_width={summary['median_width_mult']:.2f}x",
            flush=True,
        )
    compact = dict(
        position=float(config["bow"]["position"]),
        speed=float(config["bow"]["speed"]),
        notes=notes_out,
    )
    return compact, summary


# ---------------------------------------------------------------------------
# Differentiable Wooden-Corpus Body + Fleshy Finger-Pad Pluck GPU Trainer
# ---------------------------------------------------------------------------

wooden_corpus_response_jax = jf.wooden_corpus_response_jax


def extract_wooden_corpus_ir(params, n_taps=4096, sr=48000.0):
    """Export the trained wooden corpus as a finite causal impulse response."""
    return jf.extract_causal_ir(wooden_corpus_response_jax, params, n_taps=n_taps, sr=sr)


def fit_wooden_body_gpu(
    bridge_signals: list[np.ndarray],
    target_signals: list[np.ndarray],
    kinds: list[str],
    pitches: list[int],
    *,
    instrument: str = "viola",
    n_modes: int = 24,
    steps: int = 400,
    lr: float = 0.03,
    slow_mod_weight: float = 0.35,
    init_env_hz: list[float] | np.ndarray | None = None,
    init_env_db: list[float] | np.ndarray | None = None,
    env_anchor_weight: float = 0.004,
    seed: int = 7,
):
    """Train wooden-corpus modes + minimum-phase envelope on GPU.

    Jointly optimizes multi-scale A-weighted STFT loss and per-partial slow
    modulation (0.8–10 Hz beating) loss via `jax_fit.run_gradient_fit`.
    """
    L = min(min(len(b) for b in bridge_signals), min(len(t) for t in target_signals))
    nfft = 1 << math.ceil(math.log2(L + 8192))

    B_arr = np.stack([b[:L] / (np.sqrt(np.mean(b[:L] ** 2)) + 1e-8) for b in bridge_signals]).astype(np.float32)
    T_arr = np.stack([t[:L] / (np.sqrt(np.mean(t[:L] ** 2)) + 1e-8) for t in target_signals]).astype(np.float32)
    is_pizz = np.asarray([1.0 if k == "pizz" else 0.0 for k in kinds], dtype=np.float32)
    f0_arr = np.asarray([440.0 * 2.0 ** ((p - 69) / 12.0) for p in pitches], dtype=np.float32)

    B_fft = jnp.fft.rfft(jnp.asarray(B_arr), n=nfft, axis=-1)
    T_j = jnp.asarray(T_arr)
    is_pizz_j = jnp.asarray(is_pizz)
    f0_j = jnp.asarray(f0_arr)
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)

    # Physical initial mode priors for viola vs cello (A0, B1-, B1+, CBR, bridge hill, HF wood plates)
    if instrument == "cello":
        f_lo = 60.0
        base_modes = np.array([
            96, 122, 165, 198, 240, 295, 355, 425, 510, 610, 730, 870,
            1040, 1220, 1430, 1680, 1980, 2320, 2720, 3200, 3800, 4500, 5400, 6600,
        ], dtype=np.float32)[:n_modes]
    else:
        f_lo = 110.0
        base_modes = np.array([
            220, 275, 355, 430, 515, 620, 740, 880, 1040, 1220, 1420, 1660,
            1920, 2220, 2560, 2940, 3380, 3880, 4450, 5100, 5850, 6700, 7700, 8900,
        ], dtype=np.float32)[:n_modes]

    knots_hz = np.geomspace(f_lo, 12000.0, 28).astype(np.float32)
    knots_j = jnp.asarray(knots_hz)
    base_modes_j = jnp.asarray(base_modes)

    if init_env_hz is not None and init_env_db is not None:
        env_init_np = np.interp(
            np.log(knots_hz), np.log(np.asarray(init_env_hz, dtype=np.float64)),
            np.asarray(init_env_db, dtype=np.float64),
        ).astype(np.float32)
        env_init_np -= float(np.interp(math.log(1000.0), np.log(knots_hz), env_init_np))
    else:
        env_init_np = np.zeros(len(knots_hz), dtype=np.float32)
    env_init_j = jnp.asarray(env_init_np)

    # Initial signed modal couplings alternating polarity so real corpus peaks/notches form
    init_amp = (0.35 * np.where(np.arange(n_modes) % 2 == 0, 1.0, -0.7)).astype(np.float32)
    latents = dict(
        env_db=env_init_j,
        mode_log_shift=jnp.zeros(n_modes, dtype=jnp.float32),
        mode_t60_raw=jnp.full(n_modes, 0.2, dtype=jnp.float32),
        mode_amp=jnp.asarray(init_amp),
    )

    def unpack(lat):
        mode_hz = base_modes_j * jnp.exp(0.22 * jnp.tanh(lat["mode_log_shift"]))
        # Realistic wooden-box decay times: 15..115 ms (higher Q for living partial beating & wood ring!)
        mode_t60 = 0.015 + 0.100 * jax.nn.sigmoid(lat["mode_t60_raw"])
        # Modal contrast (+/- 3.0) so vibrato creates real 1–6 Hz partial beating!
        mode_amp = 3.0 * jnp.tanh(lat["mode_amp"] / 1.5)
        env_db = jnp.clip(lat["env_db"], -35.0, 25.0)
        anchor = jnp.interp(jnp.log(1000.0), jnp.log(knots_j), env_db)
        env_db = env_db - anchor
        return dict(
            knots_hz=knots_j,
            env_db=env_db,
            mode_hz=mode_hz,
            mode_t60=mode_t60,
            mode_amp=mode_amp,
        )

    def loss_fn(lat):
        p = unpack(lat)
        H_body = wooden_corpus_response_jax(freqs, p, SR)
        pred = jnp.fft.irfft(B_fft * H_body[None, :], n=nfft, axis=-1)[:, :L]
        pred = pred / (jnp.sqrt(jnp.mean(pred * pred, axis=-1, keepdims=True)) + 1e-7)

        stft_l = jf.multi_scale_stft_loss(
            pred, T_j,
            fft_sizes=(256, 512, 1024, 2048, 4096),
            sr=SR, a_weighted=True, fmin=f_lo * 0.8, fmax=12000.0,
        )
        # Slow per-partial modulation loss on sustained arco notes
        mod_l = jax.vmap(lambda pr, tg, f0: jf.slow_modulation_loss_jax(pr, tg, f0, sr=SR))(pred, T_j, f0_j)
        arco_mask = 1.0 - is_pizz_j
        note_w = 1.0 + 0.5 * is_pizz_j
        main_loss = jnp.sum(stft_l * note_w) / jnp.sum(note_w)
        mod_term = jnp.sum(mod_l * arco_mask) / jnp.maximum(jnp.sum(arco_mask), 1.0)
        curv = jnp.mean(jnp.diff(p["env_db"], 2) ** 2)
        amp_reg = jnp.mean(p["mode_amp"] ** 2)
        env_reg = jnp.mean((p["env_db"] - env_init_j) ** 2)
        return main_loss + slow_mod_weight * mod_term + 0.008 * curv + 0.008 * amp_reg + env_anchor_weight * env_reg

    fit_res = jf.run_gradient_fit(
        loss_fn, latents, steps=steps, lr=lr, label=f"wooden_body_{instrument}",
    )
    fitted_p = unpack(fit_res.params)
    result = dict(
        instrument=instrument,
        knots_hz=[round(float(x), 1) for x in np.asarray(fitted_p["knots_hz"])],
        env_db=[round(float(x), 3) for x in np.asarray(fitted_p["env_db"])],
        mode_hz=[round(float(x), 2) for x in np.asarray(fitted_p["mode_hz"])],
        mode_t60=[round(float(x), 4) for x in np.asarray(fitted_p["mode_t60"])],
        mode_amp=[round(float(x), 4) for x in np.asarray(fitted_p["mode_amp"])],
        wall_s=fit_res.wall_s,
        history=fit_res.history,
    )
    return result, fitted_p
