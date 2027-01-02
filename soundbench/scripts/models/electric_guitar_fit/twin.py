"""Differentiable JAX twin of soundbench.scripts.models.electric_guitar (dry stage).

Exact frequency-domain parity with the runtime Numba waveguides, minimum-phase
FIR loss bank, 3-stage allpass dispersion, paired polarizations, fractional pluck
comb, magnetic pickup spatial comb + Gaussian polepiece aperture, and bilinear
2nd-order RLC pickup circuit.
"""
from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from soundbench.scripts.models.jax_fit.dsp import (
    decay_rate_jax,
    discrete_loop_jax,
    fir_loss_jax,
    inv_sigmoid,
    rlc_lowpass_response_jax,
)

jax.config.update("jax_enable_x64", True)

SR = 48000
KNOTS = np.array([80., 200., 400., 700., 1100., 1800., 3000., 5000., 8000., 24000.])
MIN_RATE = math.log(1000.0) / 10.0  # up to 10 s T60 on open steel electric strings


def fft_size(seconds):
    # 524288 samples = 10.92 s at 48 kHz: suppresses long electric-string tails.
    return max(2 ** 19, 2 ** math.ceil(math.log2(max(seconds + 1.0, 8.0) * SR)))


def decay_rate(frequency, rates, multiplier=1.0):
    return decay_rate_jax(frequency, rates, KNOTS, MIN_RATE, multiplier)


def fir_loss(rates, f0):
    """Differentiable homomorphic minimum-phase 65-tap FIR matching string_loss.design_loss."""
    return fir_loss_jax(rates, f0, KNOTS, MIN_RATE, SR)


def discrete_loop(f, pitch, rates, dispersion, stages):
    """Exact FIR, 3-stage dispersion cascade and fundamental-compensated Thiran loop."""
    return discrete_loop_jax(f, pitch, rates, dispersion, KNOTS, MIN_RATE, stages=stages, sr=SR)


def rlc_response(z, fc, q):
    """Exact bilinear 2nd-order RLC pickup lowpass frequency response."""
    return rlc_lowpass_response_jax(z, fc, q, float(SR))


def initial_parameters(pickup_pos_init=0.078, pickup_fr_init=3200.0, pickup_q_init=1.4):
    """Initialize bounded latent parameters for 6 electric guitar strings + magnetic pickup."""
    # Reasonable electric-guitar decay curve (longer low-freq sustain than acoustic)
    base_t60 = np.array([
        [4.5, 4.2, 3.6, 2.8, 2.0, 1.3, 0.75, 0.35, 0.14, 0.04],
        [4.8, 4.5, 3.8, 2.9, 2.1, 1.3, 0.75, 0.35, 0.14, 0.04],
        [5.2, 4.8, 4.0, 3.0, 2.1, 1.2, 0.65, 0.30, 0.12, 0.04],
        [5.8, 5.2, 4.2, 3.1, 2.0, 1.1, 0.55, 0.25, 0.10, 0.04],
        [6.5, 5.8, 4.5, 3.2, 2.0, 1.0, 0.48, 0.22, 0.09, 0.04],
        [7.2, 6.2, 4.8, 3.3, 1.9, 0.9, 0.42, 0.18, 0.08, 0.04],
    ])
    rates = np.log(1000.0) / base_t60
    loss_lat = []
    for s in range(6):
        inc = np.diff(np.r_[MIN_RATE, rates[s]])
        loss_lat.append(np.log(np.maximum(inc, 0.02)))

    return dict(
        loss=jnp.array(loss_lat),
        stages=jnp.full((6, 3), -2.5),
        second_mix=jnp.full(6, -1.2),
        second_rate=jnp.full(6, 0.0),
        pick_ms=jnp.full(6, inv_sigmoid(0.9, 0.15, 4.0)),
        corner=jnp.full(6, inv_sigmoid(4200.0, 600.0, 16000.0)),
        pluck_pos=jnp.full(6, inv_sigmoid(0.16, 0.04, 0.40)),
        pickup_pos=jnp.array(inv_sigmoid(pickup_pos_init, 0.03, 0.36)),
        pickup_ap=jnp.array(inv_sigmoid(0.014, 0.003, 0.065)),
        pickup_fr=jnp.array(inv_sigmoid(pickup_fr_init, 1000.0, 6500.0)),
        pickup_q=jnp.array(inv_sigmoid(pickup_q_init, 0.5, 3.5)),
    )


def physical(p):
    return dict(
        rates=MIN_RATE + jnp.cumsum(jnp.exp(jnp.clip(p["loss"], -12.0, 8.0)), axis=-1),
        stages=-0.95 * jax.nn.sigmoid(p["stages"]),
        second_mix=0.35 * jax.nn.sigmoid(p["second_mix"]),
        second_rate=0.45 + 0.55 * jax.nn.sigmoid(p["second_rate"]),
        second_detune=jnp.zeros(6, dtype=jnp.float64),
        pick_ms=0.15 + 3.85 * jax.nn.sigmoid(p["pick_ms"]),
        corner=600.0 + 15400.0 * jax.nn.sigmoid(p["corner"]),
        pluck_pos=0.04 + 0.36 * jax.nn.sigmoid(p["pluck_pos"]),
        pickup_pos=0.03 + 0.33 * jax.nn.sigmoid(p["pickup_pos"]),
        pickup_ap=0.003 + 0.062 * jax.nn.sigmoid(p["pickup_ap"]),
        pickup_fr=1000.0 + 5500.0 * jax.nn.sigmoid(p["pickup_fr"]),
        pickup_q=0.5 + 3.0 * jax.nn.sigmoid(p["pickup_q"]),
    )


def render_batch(p, notes, samples, dispersion_base=(-0.03, -0.03, -0.04, -0.05, -0.06, -0.07)):
    """Render a batch of isolated notes through the exact dry electric guitar twin."""
    q = physical(p)
    nfft = fft_size(samples / SR)
    f = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * f / SR)
    rlc = rlc_response(z, q["pickup_fr"], q["pickup_q"])

    strings = jnp.array([n["string"] - 1 for n in notes], dtype=jnp.int32)
    freqs = jnp.array([n["frequency"] for n in notes], dtype=jnp.float64)
    open_freqs = jnp.array([440.0 * 2.0 ** ((n["open_midi"] - 69.0) / 12.0) for n in notes], dtype=jnp.float64)
    disp = jnp.array(dispersion_base, dtype=jnp.float64)

    def one(vals):
        s, f0, f_open = vals
        pitch = 69.0 + 12.0 * jnp.log2(f0 / 440.0)
        rates_s = q["rates"][s]
        stages_s = q["stages"][s]
        d_s = disp[s]
        loop1 = discrete_loop(f, pitch, rates_s, d_s, stages_s)
        str1 = 1.0 / (1.0 - loop1)

        pitch2 = pitch + q["second_detune"][s] / 100.0
        rates2 = jnp.maximum(rates_s * q["second_rate"][s], MIN_RATE)
        loop2 = discrete_loop(f, pitch2, rates2, d_s, stages_s)
        str2 = 1.0 / (1.0 - loop2)

        alpha = 1.0 - jnp.exp(-2.0 * jnp.pi * jnp.minimum(q["corner"][s], 20000.0) / SR)
        pole = jnp.exp(-2.0 / (SR * q["pick_ms"][s] / 1000.0))
        pulse = (1.0 - pole) / (1.0 - pole * z) * alpha / (1.0 - (1.0 - alpha) * z)

        # Fractional pluck comb matching banjo._render(..., fractional_pluck=True)
        travel = jnp.maximum(1.0, q["pluck_pos"][s] * SR / f0)
        comb_i = jnp.floor(travel)
        frac = travel - comb_i
        comb_d = (1.0 - frac) * (z ** comb_i) + frac * (z ** (comb_i + 1.0))

        f0_2 = f0 * 2.0 ** (q["second_detune"][s] / 1200.0)
        travel2 = jnp.maximum(1.0, q["pluck_pos"][s] * SR / f0_2)
        comb2_i = jnp.floor(travel2)
        frac2 = travel2 - comb2_i
        comb2_d = (1.0 - frac2) * (z ** comb2_i) + frac2 * (z ** (comb2_i + 1.0))

        mix2 = q["second_mix"][s]
        string_spec = pulse * ((1.0 - mix2) * (1.0 - comb_d) * str1 + mix2 * (1.0 - comb2_d) * str2)

        # Magnetic pickup spatial comb + Gaussian polepiece aperture
        t_open_s = 1.0 / f_open
        tau_pickup = q["pickup_pos"] * t_open_s
        comb_pickup = 1.0 - jnp.exp(-2j * jnp.pi * f * tau_pickup)
        sigma_s = 0.21233 * q["pickup_ap"] * t_open_s
        ap_resp = jnp.exp(-2.0 * (jnp.pi * f * sigma_s) ** 2)

        spec = string_spec * comb_pickup * ap_resp * rlc
        raw = jnp.fft.irfft(spec, nfft)[:samples]
        return raw * 0.05 / jnp.sqrt(jnp.mean(raw ** 2) + 1e-20)

    return jax.lax.map(jax.checkpoint(one), (strings, freqs, open_freqs))
