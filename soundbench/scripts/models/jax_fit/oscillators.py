"""JAX `lax.scan` + `vmap` nonlinear oscillator twins for Soundbench.

Exact numerical twins of Soundbench's self-sustained Numba CPU kernels:
- `chamber_winds.py`: `brass_scan`, `clarinet_scan`, `flute_scan`
- `fiddle.py`: `fiddle_single_scan`, `fiddle_four_scan` (hyperbolic & Gaussian Stribeck)

All physical extensions (`lip_rest`, `bore_lp_pole`, `ribbon_lp_pole`) default
to `0.0` so baseline calls match shipped Numba kernels to `< 1e-11` RMS in float64.
"""
from __future__ import annotations

import math
import jax
import jax.numpy as jnp

from soundbench.scripts.models.jax_fit.dsp import read_pow2


# ---------------------------------------------------------------------------
# Chamber winds: lip-reed brass, beating-reed clarinet, air-jet flute
# ---------------------------------------------------------------------------

def brass_scan(
    delay,
    lip_hz,
    mouth,
    seed,
    sr,
    lip_q,
    zeta,
    bb,
    ba,
    wall,
    steep,
    *,
    lip_rest=0.0,
    bore_lp_pole=0.0,
    unroll=1,
):
    """JAX twin of `chamber_winds._brass`.

    Optional physical extensions (default 0.0 for exact parity):
    - `lip_rest`: equilibrium lip aperture offset (>0 softens soft-dynamic beating).
    - `bore_lp_pole`: one-pole viscothermal bore wall damping in [0, 0.5) on the
      reflected bore wave.
    """
    dtype = delay.dtype
    size = 8192
    mask = jnp.int32(size - 1)
    two_pi_over_sr = jnp.asarray(2.0 * math.pi / float(sr), dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    half = jnp.asarray(0.5, dtype)
    two = jnp.asarray(2.0, dtype)
    four = jnp.asarray(4.0, dtype)
    eps_lip = jnp.asarray(0.0009, dtype)
    c_dc_b = jnp.asarray(0.99925, dtype)
    c_dc_a = jnp.asarray(0.9985, dtype)

    bb0, bb1, bb2 = bb[0].astype(dtype), bb[1].astype(dtype), bb[2].astype(dtype)
    ba1, ba2 = ba[1].astype(dtype), ba[2].astype(dtype)
    inv_lip_q = one / jnp.asarray(lip_q, dtype)
    zeta_d = jnp.asarray(zeta, dtype)
    wall_d = jnp.asarray(wall, dtype)
    steep_d = jnp.asarray(steep, dtype)
    lip_rest_d = jnp.asarray(lip_rest, dtype)
    bore_lp_d = jnp.asarray(bore_lp_pole, dtype)
    one_minus_lp = one - bore_lp_d

    def step(carry, inputs):
        bore, x, v, P, xa1, xa2, ya1, ya2, prev, dcx, dcy, wlp, i = carry
        d_i, lhz_i, m_i, s_i = inputs
        pos = i & mask

        shift = jnp.clip(steep_d * prev, -four, four)
        a = read_pow2(bore, pos, d_i - shift, mask)
        r = bb0 * a + bb1 * xa1 + bb2 * xa2 - ba1 * ya1 - ba2 * ya2
        out_i = a - r

        r_w = r * wall_d
        wlp_n = one_minus_lp * r_w + bore_lp_d * wlp
        dcy_n = c_dc_b * (wlp_n - dcx) + c_dc_a * dcy
        incoming = dcy_n

        w = two_pi_over_sr * lhz_i
        v_n = v + w * w * (m_i * (one + s_i) - P - x) - w * inv_lip_q * v
        x_n = x + v_n

        h_open = x_n + lip_rest_d
        cflow = zeta_d * half * (h_open + jnp.sqrt(h_open * h_open + eps_lip))
        q = m_i - two * incoming
        s = half * (-cflow + jnp.sqrt(cflow * cflow + four * jnp.abs(q)))
        flow = jnp.where(q >= zero, cflow * s, -cflow * s)
        P_n = two * incoming + flow
        bore_n = bore.at[pos].set(incoming + flow)

        return (bore_n, x_n, v_n, P_n, a, xa1, r, ya1, a, wlp_n, dcy_n, wlp_n, i + jnp.int32(1)), out_i

    init = (
        jnp.zeros(size, dtype=dtype),
        zero, zero, zero,
        zero, zero, zero, zero,
        zero, zero, zero, zero,
        jnp.int32(0),
    )
    _, out = jax.lax.scan(step, init, (delay, lip_hz, mouth, seed), unroll=unroll)
    return out


def clarinet_scan(
    upper,
    lower,
    hole_hz,
    hole_loss,
    mouth,
    noise,
    sr,
    zeta,
    loss_b,
    loss_a,
    *,
    unroll=1,
):
    """JAX twin of `chamber_winds._clarinet`."""
    dtype = mouth.dtype
    size = 4096
    mask = jnp.int32(size - 1)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    half = jnp.asarray(0.5, dtype)
    two = jnp.asarray(2.0, dtype)
    neg_two_pi_over_sr = jnp.asarray(-2.0 * math.pi / float(sr), dtype)

    lb0, lb1 = loss_b[0].astype(dtype), loss_b[1].astype(dtype)
    la1 = loss_a[1].astype(dtype)
    zeta_d = jnp.asarray(zeta, dtype)
    hole_loss_d = jnp.asarray(hole_loss, dtype)

    def _reed_flow(dp):
        adp = jnp.abs(dp)
        root = jnp.where(adp > zero, jnp.sqrt(jnp.where(adp > zero, adp, one)), zero)
        mag = zeta_d * jnp.maximum(zero, one - dp) * root
        return jnp.where(dp >= zero, mag, -mag)

    def step(carry, inputs):
        up_out, up_back, lo_out, lo_back, lx1, ly1, hx, hy, i = carry
        u_i, l_i, hhz_i, m_i, n_i = inputs
        pos = i & mask

        arriving = read_pow2(lo_out, pos, l_i, mask)
        r = lb0 * arriving + lb1 * lx1 - la1 * ly1
        lo_back_n = lo_back.at[pos].set(-r)
        out_i = arriving - r

        a1 = read_pow2(up_out, pos, u_i, mask)
        a2 = read_pow2(lo_back_n, pos, l_i, mask)
        zp = jnp.exp(neg_two_pi_over_sr * hhz_i)
        zz = jnp.exp(neg_two_pi_over_sr * hhz_i * hole_loss_d)
        a_sum = a1 + a2
        hy_n = (one + zp) / (one + zz) * (a_sum - zz * hx) + zp * hy
        pj = jnp.where(hhz_i > zero, hy_n, a_sum)
        lo_out_n = lo_out.at[pos].set(pj - a2)
        up_back_n = up_back.at[pos].set(pj - a1)

        incoming = read_pow2(up_back_n, pos, u_i, mask)
        gamma = m_i * (one + n_i)
        target = gamma - two * incoming
        lo = jnp.asarray(-4.0, dtype)
        hi = jnp.asarray(4.0, dtype)
        for _ in range(22):
            dp = half * (lo + hi)
            gt = (dp + _reed_flow(dp)) > target
            hi = jnp.where(gt, dp, hi)
            lo = jnp.where(gt, lo, dp)
        dp = half * (lo + hi)
        up_out_n = up_out.at[pos].set(gamma - dp - incoming)

        return (up_out_n, up_back_n, lo_out_n, lo_back_n, arriving, r, a_sum, hy_n, i + jnp.int32(1)), out_i

    zbuf = jnp.zeros(size, dtype=dtype)
    init = (zbuf, zbuf, zbuf, zbuf, zero, zero, zero, zero, jnp.int32(0))
    _, out = jax.lax.scan(step, init, (upper, lower, hole_hz, mouth, noise), unroll=unroll)
    return out


def flute_scan(
    delay,
    jet_delay,
    jet_smooth,
    breath,
    noise,
    sr,
    jet_gain,
    offset,
    loss_b,
    loss_a,
    *,
    unroll=1,
):
    """JAX twin of `chamber_winds._flute`."""
    dtype = delay.dtype
    size = 8192
    mask = jnp.int32(size - 1)
    zero = jnp.asarray(0.0, dtype)
    dc_pole = jnp.asarray(0.995, dtype)
    eps_u = jnp.asarray(1e-6, dtype)

    lb0, lb1 = loss_b[0].astype(dtype), loss_b[1].astype(dtype)
    la1 = loss_a[1].astype(dtype)
    jg = jnp.asarray(jet_gain, dtype)
    off = jnp.asarray(offset, dtype)
    bias = jnp.tanh(off)

    def step(carry, inputs):
        bore, jet, lx1, ly1, dcx, dcy, deflect, i = carry
        d_i, jd_i, js_i, b_i, n_i = inputs
        pos = i & mask

        arriving = read_pow2(bore, pos, d_i, mask)
        r = lb0 * arriving + lb1 * lx1 - la1 * ly1
        out_i = arriving - r
        dcy_n = r - dcx + dc_pole * dcy
        incoming = dcy_n

        u = jnp.maximum(b_i, eps_u)
        deflect_n = deflect + js_i * (jg * incoming / jnp.sqrt(u) + n_i - deflect)
        jet_n = jet.at[pos].set(deflect_n)
        eta = read_pow2(jet_n, pos, jd_i, mask)
        bore_n = bore.at[pos].set(incoming - u * (jnp.tanh(eta + off) - bias))

        return (bore_n, jet_n, arriving, r, r, dcy_n, deflect_n, i + jnp.int32(1)), out_i

    zbuf = jnp.zeros(size, dtype=dtype)
    init = (zbuf, zbuf, zero, zero, zero, zero, zero, jnp.int32(0))
    _, out = jax.lax.scan(step, init, (delay, jet_delay, jet_smooth, breath, noise), unroll=unroll)
    return out


# ---------------------------------------------------------------------------
# Bowed strings (`fiddle.py`): hyperbolic & Gaussian Stribeck waveguides
# ---------------------------------------------------------------------------

def _stribeck_friction_step(relative, normal, adhered, y_imp, ms, md, vs, hyperbolic):
    dtype = relative.dtype
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    four = jnp.asarray(4.0, dtype)
    eps_n = jnp.asarray(1e-10, dtype)

    required = y_imp * relative
    r = jnp.abs(relative)
    sgn = jnp.where(relative >= zero, one, -one)
    active = normal > eps_n

    if hyperbolic:
        stick_cond = jnp.abs(required) <= ms * normal
        B = y_imp * (r - vs) - normal * md
        C = vs * (y_imp * r - normal * ms)
        disc = B * B + four * y_imp * C
        v = jnp.where(
            disc >= zero,
            (B + jnp.sqrt(jnp.maximum(disc, zero))) / (two * y_imp),
            zero,
        )
        stuck = jnp.where(adhered & stick_cond, jnp.bool_(True), v <= zero)
        friction_active = jnp.where(stuck, required, sgn * y_imp * (r - v))
    else:
        thresh = jnp.where(adhered, ms, md) * normal
        stuck = jnp.abs(required) <= thresh
        lo = md * normal
        hi = jnp.minimum(ms * normal, jnp.abs(required))
        half = jnp.asarray(0.5, dtype)
        for _ in range(12):
            mid = half * (lo + hi)
            slip = jnp.maximum(zero, r - mid / y_imp)
            mu = md + (ms - md) * jnp.exp(-((slip / vs) ** 2))
            gt = mid > normal * mu
            hi = jnp.where(gt, mid, hi)
            lo = jnp.where(gt, lo, mid)
        friction_active = jnp.where(stuck, required, sgn * half * (lo + hi))

    friction = jnp.where(active, friction_active, zero)
    stick_out = active & stuck
    adhered_n = jnp.where(active, stuck, adhered)
    return friction, stick_out, adhered_n


def fiddle_single_scan(
    pitches,
    force,
    speed,
    beta,
    damping,
    rough,
    excite,
    bank,
    phase,
    low,
    impedance,
    dispersion,
    coupling,
    mu_s,
    mu_d,
    vs,
    *,
    hyperbolic=True,
    rate=96000.0,
    unroll=1,
):
    """Fast single-string JAX twin of `fiddle._kernel` (power-of-2 FIR ring buffer)."""
    dtype = pitches.dtype
    buf_size = 2048
    buf_mask = jnp.int32(buf_size - 1)
    taps = bank.shape[1]
    hist_size = 1 << (taps - 1).bit_length()
    hist_mask = jnp.int32(hist_size - 1)
    tap_idx = jnp.arange(taps, dtype=jnp.int32)

    bank_d = bank.astype(dtype)
    phase_d = phase.astype(dtype)
    low_i = jnp.int32(low)
    max_k = jnp.int32(bank.shape[0] - 2)
    y_imp = jnp.asarray(2.0, dtype) * jnp.asarray(impedance, dtype)
    inv_y_imp = jnp.asarray(1.0, dtype) / y_imp
    disp = jnp.asarray(dispersion, dtype)
    coup = jnp.asarray(coupling, dtype)
    keep_c = jnp.asarray(1.0, dtype) - coup
    self_c = jnp.asarray(0.25, dtype) * coup
    ms0 = jnp.asarray(mu_s, dtype)
    md0 = jnp.asarray(mu_d, dtype)
    vs_d = jnp.asarray(vs, dtype)
    rate_d = jnp.asarray(rate, dtype)

    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    c440 = jnp.asarray(440.0, dtype)
    c69 = jnp.asarray(69.0, dtype)
    inv12 = jnp.asarray(1.0 / 12.0, dtype)
    c015 = jnp.asarray(0.15, dtype)

    def step(carry, inputs):
        left, right, hist, apx, apy, prev_b, adhered, i = carry
        pitch, normal, spd, b_pos, damp, rgh, exc = inputs

        f = c440 * jnp.exp2((pitch - c69) * inv12)
        k = jnp.clip(jnp.floor(pitch).astype(jnp.int32) - low_i, jnp.int32(0), max_k)
        frac = jnp.clip(pitch - (k + low_i).astype(dtype), zero, one)
        comp = phase_d[k] * (one - frac) + phase_d[k + 1] * frac
        period = rate_d / f
        dl = jnp.maximum(two, b_pos * period)
        dr = jnp.maximum(two, (one - b_pos) * period - comp - c015)

        a = -read_pow2(left, i, dl, buf_mask)
        bridge = read_pow2(right, i, dr, buf_mask)

        h_in = keep_c * bridge + self_c * prev_b
        hist_n = hist.at[i & hist_mask].set(h_in)
        h_vals = hist_n[(i - tap_idx) & hist_mask]
        h_coeffs = (one - frac) * bank_d[k] + frac * bank_d[k + 1]
        filtered = jnp.dot(h_coeffs, h_vals)

        dispersed = disp * filtered + apx - disp * apy
        b_wave = -dispersed
        relative = spd - (a + b_wave)

        grain = one + rgh
        friction, stick_out, adhered_n = _stribeck_friction_step(
            relative, normal, adhered, y_imp, ms0 * grain, md0 * grain, vs_d, hyperbolic
        )

        added = (friction + exc) * inv_y_imp
        idx = i & buf_mask
        left_n = left.at[idx].set((b_wave + added) * damp)
        right_n = right.at[idx].set((a + added) * damp)

        return (left_n, right_n, hist_n, filtered, dispersed, bridge, adhered_n, i + jnp.int32(1)), (bridge, stick_out)

    init = (
        jnp.zeros(buf_size, dtype=dtype),
        jnp.zeros(buf_size, dtype=dtype),
        jnp.zeros(hist_size, dtype=dtype),
        zero, zero, zero,
        jnp.bool_(True),
        jnp.int32(0),
    )
    _, (bridge_out, stick_out) = jax.lax.scan(
        step, init, (pitches, force, speed, beta, damping, rough, excite), unroll=unroll
    )
    return bridge_out, stick_out


def fiddle_four_scan(
    pitches,
    force,
    speed,
    beta,
    damping,
    rough,
    excite,
    bank,
    phase,
    low,
    impedance,
    dispersion,
    coupling,
    mu_s,
    mu_d,
    vs,
    *,
    hyperbolic=True,
    rate=96000.0,
    unroll=1,
):
    """Exact 4-string coupled JAX twin of `fiddle._kernel`."""
    dtype = pitches.dtype
    buf_size = 2048
    buf_mask = jnp.int32(buf_size - 1)
    taps = bank.shape[1]
    hist_size = 1 << (taps - 1).bit_length()
    hist_mask = jnp.int32(hist_size - 1)
    tap_idx = jnp.arange(taps, dtype=jnp.int32)

    bank_d = bank.astype(dtype)
    phase_d = phase.astype(dtype)
    low_i = jnp.int32(low)
    max_k = jnp.int32(bank.shape[0] - 2)
    y_imp = jnp.asarray(2.0, dtype) * jnp.asarray(impedance, dtype)
    inv_y_imp = jnp.asarray(1.0, dtype) / y_imp
    disp = jnp.asarray(dispersion, dtype)
    coup = jnp.asarray(coupling, dtype)
    keep_c = jnp.asarray(1.0, dtype) - coup
    ms0 = jnp.asarray(mu_s, dtype)
    md0 = jnp.asarray(mu_d, dtype)
    vs_d = jnp.asarray(vs, dtype)
    rate_d = jnp.asarray(rate, dtype)

    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    c440 = jnp.asarray(440.0, dtype)
    c69 = jnp.asarray(69.0, dtype)
    inv12 = jnp.asarray(1.0 / 12.0, dtype)
    c015 = jnp.asarray(0.15, dtype)
    s_idx = jnp.arange(4, dtype=jnp.int32)

    seq = tuple(jnp.swapaxes(arr, 0, 1) for arr in (pitches, force, speed, beta, damping, rough, excite))

    def step(carry, inputs):
        left, right, hist, apx, apy, previous, adhered, i = carry
        pitch, normal, spd, b_pos, damp, rgh, exc = inputs

        common = jnp.mean(previous)
        f = c440 * jnp.exp2((pitch - c69) * inv12)
        k = jnp.clip(jnp.floor(pitch).astype(jnp.int32) - low_i, jnp.int32(0), max_k)
        frac = jnp.clip(pitch - (k + low_i).astype(dtype), zero, one)
        comp = phase_d[k] * (one - frac) + phase_d[k + 1] * frac
        period = rate_d / f
        dl = jnp.maximum(two, b_pos * period)
        dr = jnp.maximum(two, (one - b_pos) * period - comp - c015)

        dl_i = jnp.floor(dl).astype(jnp.int32)
        fl = dl - dl_i.astype(dtype)
        il_i1 = (i - dl_i) & buf_mask
        il_i0 = (il_i1 - jnp.int32(1)) & buf_mask
        a = -(left[s_idx, il_i0] * fl + left[s_idx, il_i1] * (one - fl))

        dr_i = jnp.floor(dr).astype(jnp.int32)
        fr = dr - dr_i.astype(dtype)
        ir_i1 = (i - dr_i) & buf_mask
        ir_i0 = (ir_i1 - jnp.int32(1)) & buf_mask
        bridge = right[s_idx, ir_i0] * fr + right[s_idx, ir_i1] * (one - fr)

        h_in = keep_c * bridge + coup * common
        hist_n = hist.at[:, i & hist_mask].set(h_in)
        h_pos = (i - tap_idx) & hist_mask
        h_vals = hist_n[:, h_pos]
        h_coeffs = (one - frac)[:, None] * bank_d[k] + frac[:, None] * bank_d[k + 1]
        filtered = jnp.sum(h_coeffs * h_vals, axis=-1)

        dispersed = disp * filtered + apx - disp * apy
        b_wave = -dispersed
        relative = spd - (a + b_wave)

        grain = one + rgh
        friction, stick_out, adhered_n = _stribeck_friction_step(
            relative, normal, adhered, y_imp, ms0 * grain, md0 * grain, vs_d, hyperbolic
        )

        added = (friction + exc) * inv_y_imp
        idx = i & buf_mask
        left_n = left.at[:, idx].set((b_wave + added) * damp)
        right_n = right.at[:, idx].set((a + added) * damp)

        return (left_n, right_n, hist_n, filtered, dispersed, bridge, adhered_n, i + jnp.int32(1)), (bridge, stick_out)

    init = (
        jnp.zeros((4, buf_size), dtype=dtype),
        jnp.zeros((4, buf_size), dtype=dtype),
        jnp.zeros((4, hist_size), dtype=dtype),
        jnp.zeros(4, dtype=dtype),
        jnp.zeros(4, dtype=dtype),
        jnp.zeros(4, dtype=dtype),
        jnp.ones(4, dtype=jnp.bool_),
        jnp.int32(0),
    )
    _, (bridge_out, stick_out) = jax.lax.scan(step, init, seq, unroll=unroll)
    return jnp.swapaxes(bridge_out, 0, 1), jnp.swapaxes(stick_out, 0, 1)
