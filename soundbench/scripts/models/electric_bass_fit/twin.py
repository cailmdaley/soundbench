"""Differentiable JAX twin of soundbench.scripts.models.electric_bass (flatwound / hollow-body).

Exact frequency-domain parity with the runtime Numba waveguides, 65-tap
minimum-phase FIR loss bank, fractional pluck comb, magnetic pickup spatial comb
+ Gaussian polepiece aperture, passive RLC/tone network, parallel hollow-body
modal resonators, low-body thumb thump, and bass cabinet filter + soft drive.
"""
from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from soundbench.scripts.models.jax_fit.dsp import (
    butter1_lp_response,
    butter2_hp_response,
    butter2_lp_response,
    decay_rate_jax,
    discrete_loop_jax,
    fir_loss_jax,
    inv_sigmoid as _inv_sig,
    modal_bank_response_jax,
    peaking_eq_response,
    rlc_lowpass_response_jax,
)

jax.config.update("jax_enable_x64", True)

SR = 48000
KNOTS = np.array([40.0, 80.0, 160.0, 320.0, 650.0, 1400.0, 3200.0, 8000.0, 24000.0])
MIN_RATE = math.log(1000.0) / 14.0  # up to 14 s T60 on open low flatwound fundamentals
N_BODY_MODES = 5


def fft_size(seconds: float) -> int:
    return max(2 ** 18, 2 ** math.ceil(math.log2(max(seconds + 2.0, 5.0) * SR)))


def decay_rate(frequency, rates):
    return decay_rate_jax(frequency, rates, KNOTS, MIN_RATE)


def fir_loss(rates, f0):
    """Differentiable 65-tap minimum-phase FIR matching string_loss.design_loss."""
    return fir_loss_jax(rates, f0, KNOTS, MIN_RATE, SR)


def discrete_loop(f, pitch, rates, dispersion):
    """Exact FIR + dispersion allpass + fundamental-compensated Thiran waveguide loop."""
    return discrete_loop_jax(f, pitch, rates, dispersion, KNOTS, MIN_RATE, sr=SR)


def rlc_response_jax(z, fc, q):
    return rlc_lowpass_response_jax(z, fc, q, float(SR))


def initial_parameters():
    """Physically grounded flatwound hollow-body bass initialization."""
    # Flatwound strings: long fundamental sustain, steep high-frequency tape damping
    base_t60 = np.array([
        [7.5, 6.8, 4.5, 2.2, 0.90, 0.32, 0.11, 0.04, 0.02],  # G2
        [8.5, 7.6, 5.0, 2.4, 0.95, 0.34, 0.11, 0.04, 0.02],  # D2
        [9.5, 8.2, 5.2, 2.5, 0.95, 0.34, 0.11, 0.04, 0.02],  # A1
        [10.5, 8.8, 5.5, 2.5, 0.95, 0.34, 0.11, 0.04, 0.02],  # E1
    ])
    rates = np.log(1000.0) / base_t60
    loss_lat = []
    for s in range(4):
        inc = np.diff(np.r_[MIN_RATE, rates[s]])
        loss_lat.append(np.log(np.maximum(inc, 0.015)))

    body_hz = np.array([98.0, 165.0, 255.0, 440.0, 740.0])
    body_t60 = np.array([0.095, 0.075, 0.055, 0.040, 0.028])
    body_w = np.array([1.0, 0.75, 0.60, 0.35, 0.20])

    return dict(
        loss=jnp.array(loss_lat, dtype=jnp.float64),
        dispersion=jnp.array(_inv_sig(-0.07, -0.25, -0.01), dtype=jnp.float64),
        finger_ms=jnp.array(_inv_sig(4.2, 1.2, 7.5), dtype=jnp.float64),
        lowpass_hz=jnp.array(_inv_sig(680.0, 220.0, 2600.0), dtype=jnp.float64),
        vel_corner_exp=jnp.array(_inv_sig(0.75, 0.1, 1.8), dtype=jnp.float64),
        pluck_pos=jnp.array(_inv_sig(0.24, 0.10, 0.42), dtype=jnp.float64),
        thump_gain=jnp.array(_inv_sig(0.06, 0.0, 0.25), dtype=jnp.float64),
        thump_hz=jnp.array(_inv_sig(82.0, 50.0, 140.0), dtype=jnp.float64),
        thump_ms=jnp.array(_inv_sig(18.0, 8.0, 45.0), dtype=jnp.float64),
        pickup_pos=jnp.array(_inv_sig(0.37, 0.20, 0.46), dtype=jnp.float64),
        pickup_ap=jnp.array(_inv_sig(0.036, 0.012, 0.085), dtype=jnp.float64),
        pickup_fr=jnp.array(_inv_sig(1650.0, 600.0, 4000.0), dtype=jnp.float64),
        pickup_q=jnp.array(_inv_sig(1.05, 0.55, 2.5), dtype=jnp.float64),
        pickup_tone=jnp.array(_inv_sig(0.62, 0.15, 0.98), dtype=jnp.float64),
        body_mix=jnp.array(_inv_sig(0.28, 0.02, 0.85), dtype=jnp.float64),
        body_hz=jnp.array([_inv_sig(f, lo, hi) for f, (lo, hi) in zip(
            body_hz, [(65.0, 145.0), (130.0, 230.0), (200.0, 360.0), (340.0, 620.0), (580.0, 1100.0)]
        )], dtype=jnp.float64),
        body_t60=jnp.array([_inv_sig(t, 0.012, 0.14) for t in body_t60], dtype=jnp.float64),
        body_w=jnp.array([_inv_sig(w, 0.02, 1.5) for w in body_w], dtype=jnp.float64),
        cab_hz=jnp.array(_inv_sig(1450.0, 550.0, 3600.0), dtype=jnp.float64),
        cab_res_hz=jnp.array(_inv_sig(84.0, 55.0, 130.0), dtype=jnp.float64),
        cab_res_q=jnp.array(_inv_sig(1.1, 0.6, 2.4), dtype=jnp.float64),
        cab_res_db=jnp.array(_inv_sig(3.0, -2.0, 7.5), dtype=jnp.float64),
        drive=jnp.array(_inv_sig(0.95, 0.1, 3.5), dtype=jnp.float64),
    )


def physical(p):
    body_bounds = jnp.array([[65.0, 145.0], [130.0, 230.0], [200.0, 360.0], [340.0, 620.0], [580.0, 1100.0]])
    return dict(
        rates=MIN_RATE + jnp.cumsum(jnp.exp(jnp.clip(p["loss"], -10.0, 6.0)), axis=-1),
        dispersion=-0.25 + 0.24 * jax.nn.sigmoid(p["dispersion"]),
        finger_ms=1.2 + 6.3 * jax.nn.sigmoid(p["finger_ms"]),
        lowpass_hz=220.0 + 2380.0 * jax.nn.sigmoid(p["lowpass_hz"]),
        vel_corner_exp=0.1 + 1.7 * jax.nn.sigmoid(p["vel_corner_exp"]),
        pluck_pos=0.10 + 0.32 * jax.nn.sigmoid(p["pluck_pos"]),
        thump_gain=0.25 * jax.nn.sigmoid(p["thump_gain"]),
        thump_hz=50.0 + 90.0 * jax.nn.sigmoid(p["thump_hz"]),
        thump_ms=8.0 + 37.0 * jax.nn.sigmoid(p["thump_ms"]),
        pickup_pos=0.20 + 0.26 * jax.nn.sigmoid(p["pickup_pos"]),
        pickup_ap=0.012 + 0.073 * jax.nn.sigmoid(p["pickup_ap"]),
        pickup_fr=600.0 + 3400.0 * jax.nn.sigmoid(p["pickup_fr"]),
        pickup_q=0.55 + 1.95 * jax.nn.sigmoid(p["pickup_q"]),
        pickup_tone=0.15 + 0.83 * jax.nn.sigmoid(p["pickup_tone"]),
        body_mix=0.02 + 0.83 * jax.nn.sigmoid(p["body_mix"]),
        body_hz=body_bounds[:, 0] + (body_bounds[:, 1] - body_bounds[:, 0]) * jax.nn.sigmoid(p["body_hz"]),
        body_t60=0.012 + 0.128 * jax.nn.sigmoid(p["body_t60"]),
        body_w=0.02 + 1.48 * jax.nn.sigmoid(p["body_w"]),
        cab_hz=550.0 + 3050.0 * jax.nn.sigmoid(p["cab_hz"]),
        cab_res_hz=55.0 + 75.0 * jax.nn.sigmoid(p["cab_res_hz"]),
        cab_res_q=0.6 + 1.8 * jax.nn.sigmoid(p["cab_res_q"]),
        cab_res_db=-2.0 + 9.5 * jax.nn.sigmoid(p["cab_res_db"]),
        drive=0.1 + 3.4 * jax.nn.sigmoid(p["drive"]),
    )


def render_batch(p, notes, samples, open_midi=(43.0, 38.0, 33.0, 28.0), input_gain=18.0, highpass_hz=26.0, asym=0.12, tone_min_hz=300.0):
    """Render a batch of isolated notes through the exact differentiable flatwound bass twin."""
    q = physical(p)
    nfft = fft_size(samples / SR)
    f = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * f / SR)

    # Passive pickup RLC + tone pot response
    tone = q["pickup_tone"]
    eff_q = 0.65 + (q["pickup_q"] - 0.65) * (tone ** 1.5)
    eff_fr = q["pickup_fr"] * (0.72 + 0.28 * tone)
    H_rlc = rlc_response_jax(z, eff_fr, eff_q)
    f_tone = tone_min_hz * (10000.0 / tone_min_hz) ** (tone / 0.98)
    H_tone = butter1_lp_response(z, jnp.minimum(f_tone, SR * 0.45), float(SR))
    H_pickup_ckt = H_rlc * H_tone

    # Hollow-body parallel modal bank
    w_norm = q["body_w"] / (jnp.sum(jnp.abs(q["body_w"])) + 1e-12)
    H_body = q["body_mix"] * modal_bank_response_jax(z, q["body_hz"], q["body_t60"], w_norm, float(SR))

    # Bass cabinet chain (HP + cabinet resonance + 2nd-order cab LP)
    H_cab = (
        butter2_hp_response(z, highpass_hz, float(SR))
        * peaking_eq_response(z, q["cab_res_hz"], q["cab_res_db"], q["cab_res_q"], float(SR))
        * butter2_lp_response(z, q["cab_hz"], float(SR))
    )

    strings = jnp.array([n["string"] - 1 for n in notes], dtype=jnp.int32)
    freqs = jnp.array([n["frequency"] for n in notes], dtype=jnp.float64)
    vels = jnp.array([n["velocity"] for n in notes], dtype=jnp.float64)
    open_freqs = jnp.array([440.0 * 2.0 ** ((open_midi[n["string"] - 1] - 69.0) / 12.0) for n in notes], dtype=jnp.float64)

    t_grid = jnp.arange(samples, dtype=jnp.float64) / SR
    tau_th = q["thump_ms"] / 1000.0
    th_wave = jnp.sin(2.0 * jnp.pi * q["thump_hz"] * t_grid) * (1.0 - jnp.exp(-t_grid / 0.0025)) * jnp.exp(-t_grid / tau_th)
    th_wave = th_wave / jnp.sqrt(jnp.sum(th_wave ** 2) + 1e-18)

    def one(vals):
        s, f0, vel, f_open = vals
        pitch = 69.0 + 12.0 * jnp.log2(f0 / 440.0)
        rates_s = q["rates"][s]
        loop = discrete_loop(f, pitch, rates_s, q["dispersion"])
        string_tf = 1.0 / (1.0 - loop)

        amp = (vel / 127.0) ** 1.35
        cutoff = jnp.minimum(q["lowpass_hz"] * ((vel / 127.0) ** q["vel_corner_exp"]), 20000.0)
        alpha = 1.0 - jnp.exp(-2.0 * jnp.pi * cutoff / SR)
        pole = jnp.exp(-2.0 / (SR * q["finger_ms"] / 1000.0))
        pulse = amp * (1.0 - pole) / (1.0 - pole * z) * alpha / (1.0 - (1.0 - alpha) * z)

        travel = jnp.maximum(1.0, q["pluck_pos"] * SR / f0)
        comb_i = jnp.floor(travel)
        frac = travel - comb_i
        comb_d = (1.0 - frac) * (z ** comb_i) + frac * (z ** (comb_i + 1.0))

        bridge_spec = pulse * (1.0 - comb_d) * string_tf

        # Magnetic neck pickup spatial comb + Gaussian aperture
        t_open_s = 1.0 / f_open
        delay_samp = q["pickup_pos"] * SR * t_open_s
        d_i = jnp.floor(delay_samp)
        d_f = delay_samp - d_i
        comb_pickup = 1.0 - ((1.0 - d_f) * (z ** d_i) + d_f * (z ** (d_i + 1.0)))
        sigma_s = 0.21233 * q["pickup_ap"] * t_open_s
        ap_resp = jnp.exp(-2.0 * (jnp.pi * f * sigma_s) ** 2)

        pre_amp_spec = bridge_spec * comb_pickup * ap_resp * H_pickup_ckt + bridge_spec * H_body
        pre_amp = jnp.fft.irfft(pre_amp_spec, nfft)[:samples] + th_wave * (q["thump_gain"] * amp)

        # Gentle asymmetric tube preamp saturation + bass cabinet filtering
        u = q["drive"] * (pre_amp * input_gain)
        sat = (jnp.tanh(u + asym) - jnp.tanh(asym)) / (1.0 - jnp.tanh(asym) ** 2) / q["drive"]
        out_spec = jnp.fft.rfft(sat, nfft) * H_cab
        y = jnp.fft.irfft(out_spec, nfft)[:samples]
        return y / jnp.sqrt(jnp.mean(y ** 2) + 1e-18)

    return jax.lax.map(jax.checkpoint(one), (strings, freqs, vels, open_freqs))


def to_preset_dict(p, *, output_gain=1.0, input_gain=18.0, highpass_hz=26.0, asym=0.12, tone_min_hz=300.0):
    """Export fitted JAX parameters to a Soundbench electric-bass preset dictionary."""
    q = {k: np.asarray(v, dtype=float) for k, v in physical(p).items()}
    t60 = np.log(1000.0) / q["rates"]
    return {
        "engine": {
            "sample_rate": SR,
            "seed": 817,
            "output_gain": round(float(output_gain), 4),
            "tail_seconds": 1.0,
        },
        "strings": {
            "open_midi": [43, 38, 33, 28],
            "max_fret": 24,
            "dispersion": round(float(q["dispersion"]), 5),
            "decay_hz": [float(x) for x in KNOTS],
            "decay_t60": [[round(float(v), 4) for v in row] for row in t60],
            "release_t60": 0.095,
            "choke_t60": 0.025,
            "pitch_smoothing_ms": 2.0,
        },
        "excitation": {
            "position": round(float(q["pluck_pos"]), 4),
            "jitter": 0.025,
            "finger_ms": round(float(q["finger_ms"]), 4),
            "pick_ms": 1.35,
            "lowpass_hz": round(float(q["lowpass_hz"]), 2),
            "velocity_exponent": 1.35,
            "velocity_corner_exponent": round(float(q["vel_corner_exp"]), 4),
            "fractional_pluck": True,
            "noise": 0.0035,
            "thump_gain": round(float(q["thump_gain"]), 5),
            "thump_hz": round(float(q["thump_hz"]), 2),
            "thump_ms": round(float(q["thump_ms"]), 2),
        },
        "body": {
            "mix": round(float(q["body_mix"]), 4),
            "frequency_hz": [round(float(x), 2) for x in q["body_hz"]],
            "t60_seconds": [round(float(x), 4) for x in q["body_t60"]],
            "weights": [round(float(x), 4) for x in q["body_w"]],
        },
        "pickup": {
            "position": [round(float(q["pickup_pos"]), 4)],
            "aperture": [round(float(q["pickup_ap"]), 4)],
            "weight": [1.0],
            "aperture_mode": "gaussian",
            "resonant_hz": round(float(q["pickup_fr"]), 2),
            "resonant_q": round(float(q["pickup_q"]), 4),
            "tone": round(float(q["pickup_tone"]), 4),
            "tone_min_hz": float(tone_min_hz),
        },
        "amp": {
            "input_gain": float(input_gain),
            "drive": round(float(q["drive"]), 4),
            "asymmetry": float(asym),
            "highpass_hz": float(highpass_hz),
            "cab_hz": round(float(q["cab_hz"]), 2),
            "cab_resonance_hz": round(float(q["cab_res_hz"]), 2),
            "cab_resonance_q": round(float(q["cab_res_q"]), 4),
            "cab_resonance_db": round(float(q["cab_res_db"]), 3),
            "compressor_threshold_db": -16.0,
            "compressor_ratio": 1.6,
            "attack_ms": 14.0,
            "release_ms": 120.0,
        },
    }
