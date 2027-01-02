"""Reusable JAX DSP primitives for physical instrument twins and GPU fitting.

Covers both linear waveguide/modal instruments (banjo, electric guitar, bars,
shaken percussion) and self-sustained nonlinear oscillators (chamber winds,
bowed strings):
- Fractional power-of-2 circular delay lines
- Exact bilinear Butterworth (1st/3rd LP/HP), peaking EQ, bell reflection, phase delay
- Differentiable homomorphic minimum-phase FIR design (shared with banjo/electric_guitar)
- Causal wooden-corpus radiator (damped physical A0/B1-/B1+/bridge-hill modal bank
  + minimum-phase radiation envelope)
- Deterministic pitch/velocity-conditioned residual bloom/noise bed
- Interpretable parametric player-gesture splines (winds & bowed strings)
"""
from __future__ import annotations

import math
import jax.numpy as jnp
import numpy as np

SR = 48000


def inv_sigmoid(val, lo, hi):
    """Inverse sigmoid mapping a bounded physical value into unconstrained latent space."""
    frac = np.clip((np.asarray(val, dtype=float) - np.asarray(lo, dtype=float)) / (np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)), 1e-4, 1.0 - 1e-4)
    out = np.log(frac / (1.0 - frac))
    return float(out) if np.ndim(val) == 0 and np.ndim(lo) == 0 and np.ndim(hi) == 0 else out


# ---------------------------------------------------------------------------
# Circular delay-line helpers
# ---------------------------------------------------------------------------

def read_pow2(buf, pos, delay, mask):
    """Fractional linear interpolation from a power-of-2 circular buffer.

    Wraps the integer delay index before float conversion so float32 fractional
    precision never degrades over long renders.
    """
    d_int = jnp.floor(delay).astype(jnp.int32)
    frac = delay - d_int.astype(delay.dtype)
    idx1 = (pos - d_int) & mask
    idx0 = (idx1 - jnp.int32(1)) & mask
    return buf[idx0] * frac + buf[idx1] * (jnp.asarray(1.0, delay.dtype) - frac)


# ---------------------------------------------------------------------------
# Exact bilinear IIR / biquad filter design & frequency-domain application
# ---------------------------------------------------------------------------

def biquad_lowpass_jax(hz, q, sr=48000.0):
    """Audio EQ Cookbook 2nd-order low-pass biquad (b, a) matching `chamber_winds`."""
    dtype = jnp.asarray(hz).dtype
    w = jnp.asarray(2.0 * math.pi, dtype) * hz / jnp.asarray(sr, dtype)
    cw = jnp.cos(w)
    alpha = jnp.sin(w) / (jnp.asarray(2.0, dtype) * q)
    a0 = jnp.asarray(1.0, dtype) + alpha
    b0 = (jnp.asarray(1.0, dtype) - cw) * jnp.asarray(0.5, dtype)
    b = jnp.stack([b0, jnp.asarray(1.0, dtype) - cw, b0], axis=-1) / a0[..., None]
    a = jnp.stack([a0, jnp.asarray(-2.0, dtype) * cw, jnp.asarray(1.0, dtype) - alpha], axis=-1) / a0[..., None]
    return b, a


def bell_coeffs_jax(bell_hz, bell_q, sr=48000.0):
    """Passive bell reflection biquad matching `chamber_winds.bell`."""
    b, a = biquad_lowpass_jax(bell_hz, bell_q, sr)
    dtype = b.dtype
    w = jnp.linspace(jnp.asarray(0.0, dtype), jnp.asarray(math.pi, dtype), 1024, dtype=dtype)
    z = jnp.exp(-1j * w)
    num = b[..., 0:1] + b[..., 1:2] * z + b[..., 2:3] * (z * z)
    den = a[..., 0:1] + a[..., 1:2] * z + a[..., 2:3] * (z * z)
    peak = jnp.max(jnp.abs(num / den), axis=-1, keepdims=True)
    return b / peak, a


def phase_delay_jax(b, a, hz, sr=48000.0):
    """Phase delay in samples of digital filter (b, a) at frequencies `hz`."""
    dtype = jnp.asarray(hz).dtype
    w = jnp.asarray(2.0 * math.pi, dtype) * hz / jnp.asarray(sr, dtype)
    z = jnp.exp(-1j * w)
    num = jnp.zeros_like(z)
    for k in range(b.shape[-1] - 1, -1, -1):
        num = num * z + b[..., k]
    den = jnp.zeros_like(z)
    for k in range(a.shape[-1] - 1, -1, -1):
        den = den * z + a[..., k]
    return -jnp.angle(num / den) / w


def butter1_hp_response(z, fc, sr=48000.0):
    """Exact bilinear 1st-order Butterworth high-pass transfer function H(z)."""
    dtype = jnp.asarray(fc).dtype
    k = jnp.tan(jnp.asarray(math.pi, dtype) * fc / jnp.asarray(sr, dtype))
    c = jnp.asarray(1.0, dtype) / (jnp.asarray(1.0, dtype) + k)
    a1 = (k - jnp.asarray(1.0, dtype)) * c
    return c * (1.0 - z) / (1.0 + a1 * z)


def butter1_lp_response(z, fc, sr=48000.0):
    """Exact bilinear 1st-order Butterworth low-pass transfer function H(z)."""
    dtype = jnp.asarray(fc).dtype
    k = jnp.tan(jnp.asarray(math.pi, dtype) * fc / jnp.asarray(sr, dtype))
    c = k / (jnp.asarray(1.0, dtype) + k)
    a1 = (k - jnp.asarray(1.0, dtype)) / (jnp.asarray(1.0, dtype) + k)
    return c * (1.0 + z) / (1.0 + a1 * z)


def butter2_lp_response(z, fc, sr=48000.0):
    """Exact bilinear 2nd-order Butterworth low-pass transfer function H(z)."""
    k = jnp.tan(jnp.pi * fc / sr)
    k2 = k * k
    sq2 = math.sqrt(2.0)
    a0 = 1.0 + sq2 * k + k2
    a1 = 2.0 * (k2 - 1.0)
    a2 = 1.0 - sq2 * k + k2
    return (k2 * (1.0 + 2.0 * z + z * z)) / (a0 + a1 * z + a2 * z * z)


def butter2_hp_response(z, fc, sr=48000.0):
    """Exact bilinear 2nd-order Butterworth high-pass transfer function H(z)."""
    k = jnp.tan(jnp.pi * fc / sr)
    k2 = k * k
    sq2 = math.sqrt(2.0)
    a0 = 1.0 + sq2 * k + k2
    a1 = 2.0 * (k2 - 1.0)
    a2 = 1.0 - sq2 * k + k2
    return (1.0 - 2.0 * z + z * z) / (a0 + a1 * z + a2 * z * z)


def rlc_lowpass_response_jax(z, fc, q, sr=48000.0):
    """Exact bilinear 2nd-order RLC low-pass frequency response."""
    b, a = biquad_lowpass_jax(fc, q, sr)
    return (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)


def butter3_lp_response(z, fc, sr=48000.0):
    """Exact bilinear 3rd-order Butterworth low-pass transfer function H(z)."""
    dtype = jnp.asarray(fc).dtype
    k = jnp.tan(jnp.asarray(math.pi, dtype) * fc / jnp.asarray(sr, dtype))
    h1 = (k * (1.0 + z)) / ((1.0 + k) + (k - 1.0) * z)
    k2 = k * k
    a0 = 1.0 + k + k2
    a1 = 2.0 * (k2 - 1.0)
    a2 = 1.0 - k + k2
    h2 = (k2 * (1.0 + 2.0 * z + z * z)) / (a0 + a1 * z + a2 * z * z)
    return h1 * h2


def peaking_eq_response(z, hz, db, q=1.2, sr=48000.0):
    """Exact transfer function of `mallorca_winds.reed_formant(hz, db, sr, q)`."""
    dtype = jnp.asarray(hz).dtype
    A = jnp.power(jnp.asarray(10.0, dtype), db / jnp.asarray(40.0, dtype))
    w = jnp.asarray(2.0 * math.pi, dtype) * hz / jnp.asarray(sr, dtype)
    cw = jnp.cos(w)
    alpha = jnp.sin(w) / (jnp.asarray(2.0, dtype) * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    return (b0 + b1 * z + b2 * z * z) / (a0 + a1 * z + a2 * z * z)


def apply_freq_response(x, H, nfft):
    """Apply frequency response H (length nfft//2+1) to signal x via zero-padded FFT."""
    n = x.shape[-1]
    X = jnp.fft.rfft(x, n=nfft, axis=-1)
    return jnp.fft.irfft(X * H, n=nfft, axis=-1)[..., :n]


# ---------------------------------------------------------------------------
# Differentiable minimum-phase FIR & causal modal wooden-corpus radiator
# ---------------------------------------------------------------------------

def minimum_phase_spectrum_jax(mag_rfft):
    """Construct causal minimum-phase complex spectrum H_min(f) from magnitude |H(f)| on rfft grid."""
    log_mag = jnp.log(jnp.maximum(mag_rfft, 1e-6))
    full_log = jnp.concatenate([log_mag, log_mag[-2:0:-1]])
    n_full = full_log.shape[0]
    cep = jnp.fft.ifft(full_log).real
    half = n_full // 2
    win_c = jnp.concatenate([
        jnp.ones(1, dtype=cep.dtype),
        jnp.full(half - 1, 2.0, dtype=cep.dtype),
        jnp.ones(1, dtype=cep.dtype),
        jnp.zeros(half - 1, dtype=cep.dtype),
    ])
    return jnp.exp(jnp.fft.fft(cep * win_c))[:mag_rfft.shape[0]]


def modal_bank_response_jax(z, mode_hz, mode_t60, mode_amp, sr=48000.0):
    """Parallel causal peak-normalized 2nd-order modal resonators (A0/B1/plate modes, head modes, bar modes).

    Each mode k has resonance `mode_hz[k]`, decay `mode_t60[k]` (seconds), and signed
    coupling `mode_amp[k]`. Peak-normalized so `|H_k(f_k)| == |mode_amp[k]|`.
    """
    r = jnp.exp(-jnp.log(1000.0) / (sr * mode_t60))
    w = 2.0 * jnp.pi * mode_hz / sr
    b0 = (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * w))
    den = 1.0 - 2.0 * (r * jnp.cos(w))[:, None] * z[None, :] + (r * r)[:, None] * (z * z)[None, :]
    return jnp.sum((mode_amp * b0)[:, None] / den, axis=0)


def wooden_corpus_response_jax(freqs, params, sr=48000.0):
    """Causal deterministic wooden-corpus radiator H_body(f).

    Combines a smooth minimum-phase log-frequency envelope with explicit high-Q
    damped wooden-box resonances (A0 air cavity, B1-/B1+ wood modes, bridge hill).
    Steep modal slopes create organic 1–6 Hz partial beating under vibrato/bow drift,
    and real 15–100 ms modal ring turns pizzicato into a resonant wooden box.
    """
    z = jnp.exp(-2j * jnp.pi * freqs / sr)
    modes_sum = modal_bank_response_jax(z, params["mode_hz"], params["mode_t60"], params["mode_amp"], sr)
    knots_log = jnp.log(params["knots_hz"])
    f_log = jnp.log(jnp.maximum(freqs, 20.0))
    env_db = jnp.interp(f_log, knots_log, params["env_db"])
    # Match fiddle._body's 12 dB/oct rolloff outside the fitted knot band
    env_db = env_db - 12.0 * (jnp.maximum(0.0, knots_log[0] - f_log) + jnp.maximum(0.0, f_log - knots_log[-1])) / math.log(2.0)
    env_gain = jnp.power(10.0, env_db / 20.0)
    H_env_min = minimum_phase_spectrum_jax(env_gain)
    # Truncate to fiddle._body's 1024-tap causal minimum-phase FIR so optimization matches playback
    nfft = (freqs.shape[0] - 1) * 2
    fir_taps = min(1024, nfft // 2)
    env_ir = jnp.fft.irfft(H_env_min, n=nfft)[:fir_taps]
    H_env_fir = jnp.fft.rfft(env_ir, n=nfft)
    hp = butter1_hp_response(z, jnp.asarray(10.0, freqs.dtype), sr)
    return hp * H_env_fir * (1.0 + modes_sum)


def residual_bloom_noise_jax(white_noise, envelope, freqs, *, center_hz=5500.0, q=0.9, gain=0.0, sr=48000.0):
    """Deterministic velocity/envelope-conditioned filtered air/rosin/bell bloom bed (3–12 kHz)."""
    nfft = (freqs.shape[0] - 1) * 2
    z = jnp.exp(-2j * jnp.pi * freqs / sr)
    # 2nd-order bandpass around center_hz via HP * LP
    lo_hz = jnp.maximum(center_hz / (1.0 + 0.5 / q), 1200.0)
    hi_hz = jnp.minimum(center_hz * (1.0 + 0.5 / q), 16000.0)
    H_bp = (butter1_hp_response(z, lo_hz, sr) ** 2) * (butter1_lp_response(z, hi_hz, sr) ** 2)
    colored = apply_freq_response(white_noise, H_bp, nfft)
    colored = colored / (jnp.sqrt(jnp.mean(colored * colored, axis=-1, keepdims=True)) + 1e-8)
    return gain * colored * envelope


def decay_rate_jax(frequency, rates, knots, min_rate, multiplier=1.0):
    """Log-frequency interpolated waveguide decay rate with a lower tail floor."""
    interp = jnp.interp(jnp.log(jnp.maximum(frequency, 1.0)), jnp.log(jnp.asarray(knots)), rates)
    return jnp.maximum(interp * multiplier, min_rate)


def fir_loss_jax(rates, f0, knots, min_rate, sr=48000.0):
    """Differentiable 65-tap minimum-phase FIR matching string_loss.design_loss."""
    grid = jnp.linspace(0.0, sr / 2.0, 257)
    target = jnp.exp(-2.0 * decay_rate_jax(grid, rates, knots, min_rate) / f0)
    spectrum = target * jnp.exp(-2j * jnp.pi * grid * 64.0 / sr)
    linear = jnp.fft.irfft(spectrum, 512)[:129] * jnp.hamming(129)
    spec = jnp.fft.fft(linear, 32768)
    mag = jnp.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-18)
    log_m = 0.5 * jnp.log(mag + 1e-7 * jnp.min(mag))
    cep = jnp.fft.ifft(log_m).real
    causal = jnp.concatenate((jnp.ones(1), jnp.full(16383, 2.0), jnp.ones(1), jnp.zeros(16383)))
    h = jnp.fft.ifft(jnp.exp(jnp.fft.fft(cep * causal))).real[:65]
    spec_h = jnp.fft.fft(h, 32768)
    resp = jnp.sqrt(spec_h.real ** 2 + spec_h.imag ** 2 + 1e-18)
    bound = jnp.max(resp) + jnp.pi / 32768.0 * jnp.sum(jnp.arange(65) * jnp.abs(h))
    return h * jnp.minimum(1.0, (1.0 - 1e-7) / bound)


def discrete_loop_jax(f, pitch, rates, dispersion, knots, min_rate, stages=None, sr=48000.0):
    """Exact FIR, optional allpass dispersion cascade, and fundamental-compensated Thiran loop."""
    low = jnp.floor(pitch)
    frac = pitch - low
    h = (
        (1.0 - frac) * fir_loss_jax(rates, 440.0 * 2.0 ** ((low - 69.0) / 12.0), knots, min_rate, sr)
        + frac * fir_loss_jax(rates, 440.0 * 2.0 ** ((low + 1.0 - 69.0) / 12.0), knots, min_rate, sr)
    )
    f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
    w0 = 2.0 * jnp.pi * f0 / sr
    phase = -jnp.angle(jnp.sum(h * jnp.exp(-1j * w0 * jnp.arange(65))))
    ds = jnp.array([dispersion]) if stages is None else jnp.concatenate((jnp.array([dispersion]), stages))
    phase = phase + jnp.sum(2.0 * jnp.arctan((1.0 - ds) / (1.0 + ds) * jnp.tan(w0 / 2.0)))
    delay = sr / f0 - phase / w0
    integer = jnp.floor(delay - 0.5)
    t, u = jnp.tan(w0 / 2.0), jnp.tan(w0 * (delay - integer) / 2.0)
    a = (t - u) / (t + u)
    z = jnp.exp(-2j * jnp.pi * f / sr)
    loop = (z ** integer) * (a + z) / (1.0 + a * z) * jnp.fft.rfft(h, (len(f) - 1) * 2)
    for d in ds:
        loop = loop * (d + z) / (1.0 + d * z)
    return loop


def extract_causal_ir(response_fn, params, n_taps=4096, sr=48000.0):
    """Evaluate a frequency-domain radiator `response_fn(freqs, params, sr)` into a causal FIR."""
    nfft = 1 << math.ceil(math.log2(max(n_taps * 4, 32768)))
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / sr)
    H = response_fn(freqs, params, sr)
    return np.asarray(jnp.fft.irfft(H, n=nfft)[:n_taps], dtype=np.float64)


# ---------------------------------------------------------------------------
# Parametric Player-Gesture Grammars (deterministic, notation-controlled)
# ---------------------------------------------------------------------------

WIND_GESTURE_KEYS = [
    "tongue_overshoot", "tongue_tau_s", "attack_curve",
    "swell_depth", "swell_peak", "slur_dip",
    "vibrato_delay_s", "vibrato_ramp_s", "vibrato_cents",
    "vibrato_hz", "vibrato_breath", "release_sag_cents",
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
    "bite_overshoot", "onset_beta_shift",
    "swell_depth", "swell_peak",
    "turn_force_lift", "slur_ease", "dynamics_force",
    "vibrato_delay_s", "vibrato_ramp_s", "vibrato_cents",
    "vibrato_rate", "release_lift_power",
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
