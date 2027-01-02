"""Coupled membrane drum kit, contact wires, friction brushes and modal plates.

No samples or render normalization. The kick, snare and toms are either solved
from the drum's dimensions or, where a preset has a `measured` table
(`drum_fit.py`), ring with the modes and noise measured from a real drum. Plate power transfers and contact rotations
are passive reduced coupling, not a geometrically nonlinear thin-plate PDE.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from numba import njit
from scipy.fft import irfft as _irfft, rfft as _rfft
from scipy.signal import lfilter

from .mallorca_percussion import bordon_contact, contact, modal_signal, tambori_modes
from soundbench.scripts.paths import preset_path, read_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path("drums")
KEYS = (35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 57, 59, 60, 61, 62, 63)
HATS = (42, 44, 46, 63)
BRUSHES = (60, 61, 62)
BANDS_PER_OCTAVE = 2
PIECES = ("kick", "snare", "toms")
MEASURED_KEYS = {"tune", "bend_cents", "scatter_db", "modes_hz", "modes_t60", "modes_db", "modes_growth", "modes_phase",
                 "bands_db", "bands_growth", "bands_fast_ms", "bands_slow_ms", "bands_slow_share"}


def check_measured(piece, m):
    if set(m) != MEASURED_KEYS:
        raise ValueError(f"{piece}.measured needs exactly {sorted(MEASURED_KEYS)}")
    modes, bands = len(m["modes_hz"]), 16
    for k, v in m.items():
        size = modes if k.startswith("modes_") else bands if k.startswith("bands_") else None
        numbers = v if isinstance(v, list) else [v]
        if (size is None) == isinstance(v, list) or (size is not None and len(v) != size) or not all(type(x) in (int, float) and np.isfinite(x) for x in numbers):
            raise ValueError(f"invalid {piece}.measured.{k}")
    if modes == 0 or min(m["modes_hz"]) < 20 or max(m["modes_hz"]) > 2000 or min(m["modes_t60"]) <= 0 or max(m["modes_t60"]) > 5:
        raise ValueError(f"invalid {piece}.measured modes")
    if min(m["bands_fast_ms"]) <= 0 or min(m["bands_slow_ms"]) <= 0 or not 0 <= min(m["bands_slow_share"]) <= max(m["bands_slow_share"]) <= 1:
        raise ValueError(f"invalid {piece}.measured noise decay")
    if not .5 <= m["tune"] <= 2 or not 0 <= m["bend_cents"] <= 300 or not 0 <= m["scatter_db"] <= 6:
        raise ValueError(f"invalid {piece}.measured tuning or scatter")


def load_config(path=CONFIG):
    c = read_preset(path)
    if c.get("instrument") != "drums":
        raise ValueError("preset instrument must be drums")
    template = read_preset(CONFIG)
    if set(c) != set(template) or any(set(c[s])-({"measured"} if s in PIECES else set()) != set(template[s]) for s in template if s != "instrument"):
        raise ValueError("unexpected drum preset schema")
    for s in PIECES:
        if "measured" in c[s]:
            check_measured(s, c[s]["measured"])
    for s in c:
        if s == "instrument":
            continue
        for k, v in c[s].items():
            if k == "measured":
                continue
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"invalid {s}.{k}")
            if k.endswith("hz") and not 20 <= v <= 12000:
                raise ValueError(f"invalid frequency {s}.{k}")
            if ("t60" in k or k == "t60") and not .01 <= v <= 5:
                raise ValueError(f"invalid decay {s}.{k}")
    e = c["engine"]
    if e["sample_rate"] != 48000 or type(e["seed"]) is not int or not 3 <= e["tail_seconds"] <= 10 or not 0 < e["output_gain"] <= 4:
        raise ValueError("invalid engine controls")
    if type(c["cymbals"]["modes"]) is not int or not 16 <= c["cymbals"]["modes"] <= 128 or c["cymbals"]["coupling"] > .2:
        raise ValueError("invalid modal plate controls")
    if not .01 <= c["kick"]["bottom_ratio"] <= 3 or not .01 <= c["snare"]["bottom_ratio"] <= 3 or c["snare"]["snare_threshold"] <= 0:
        raise ValueError("invalid head/wire controls")
    for k in ("hardness", "felt", "port"):
        if c["kick"][k] > 1:
            raise ValueError(f"kick.{k} must be 0..1")
    if c["mics"]["width"] > 1 or c["mics"]["overhead_ms"] > 20:
        raise ValueError("invalid microphone geometry")
    return c


def drum_modes(b, radius=.15):
    # Feed the shared two-head + shell cavity eigenproblem an exact schema.
    body = {k: b[k] for k in ("fundamental_hz", "bottom_ratio", "air_hz", "t60", "damping_exponent", "max_hz", "shell_body_hz", "shell_body_t60", "shell_volume")}
    return tambori_modes({"body": body}, radius)


@lru_cache(maxsize=16)
def _band_masks_cached(n, sr=48000):
    hz = 88.4*2.0**(np.arange(16)/BANDS_PER_OCTAVE)
    f = np.maximum(np.fft.rfftfreq(n, 1/sr), 1)
    away = np.log2(f[None]/hz[:, None])*BANDS_PER_OCTAVE
    masks = np.where(np.abs(away) < 1, np.cos(np.pi/2*np.clip(away, -1, 1)), 0.0)
    norms = np.sqrt(np.sum(masks**2, axis=1) / masks.shape[1])
    bounds = []
    for b in range(16):
        nz = np.flatnonzero(masks[b])
        bounds.append((int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0))
    return hz, masks, norms, tuple(bounds)


def band_masks(n, sr=48000):
    """Centers and amplitude masks of half-octave bands over an n-point transform."""
    hz, masks, _, _ = _band_masks_cached(int(n), int(sr))
    return hz, masks


@njit(cache=True, nogil=True)
def _measured_modes(y, f, t60, amps, phases, bend, fall, bend_w, use_bend_w, bloom_depth, bloom_ms, atk, sr):
    """Accumulate pitch-bent exponentially decaying modes directly into `y`."""
    n = len(y)
    ln1000 = math.log(1000.0)
    inv_sr = 1.0 / sr
    inv_fall = 1.0 / fall
    nyq_lim = 0.48 * sr
    max_k = 0
    for m in range(len(f)):
        if f[m] >= nyq_lim:
            continue
        k = int(math.ceil(1.6 * t60[m] * sr))
        if k > max_k:
            max_k = k
    if max_k > n:
        max_k = n
    warp_delta = np.empty(max_k, dtype=np.float64)
    fall_step = math.exp(-fall * inv_sr)
    e_fall = 1.0
    for i in range(max_k):
        warp_delta[i] = bend * (1.0 - e_fall) * inv_fall
        e_fall *= fall_step
    has_bloom = bloom_depth > 0.0
    if has_bloom:
        bloom_env = np.empty(max_k, dtype=np.float64)
        bloom_step = math.exp(-1000.0 / (bloom_ms * sr))
        e_bloom = 1.0
        for i in range(max_k):
            bloom_env[i] = 1.0 - bloom_depth * e_bloom
            e_bloom *= bloom_step
    else:
        bloom_env = np.empty(0, dtype=np.float64)
    two_pi = 2.0 * math.pi
    for m in range(len(f)):
        hz = f[m]
        if hz >= nyq_lim:
            continue
        k = int(math.ceil(1.6 * t60[m] * sr))
        if k > n:
            k = n
        a = amps[m]
        ph = phases[m]
        dec_step = math.exp(-ln1000 / (t60[m] * sr))
        env = a
        w_hz = two_pi * hz
        bw = bend_w[m] if use_bend_w else 1.0
        if has_bloom and m > 0:
            for i in range(k):
                phase_t = i * inv_sr + bw * warp_delta[i]
                y[i] += env * bloom_env[i] * math.cos(w_hz * phase_t + ph)
                env *= dec_step
        else:
            for i in range(k):
                phase_t = i * inv_sr + bw * warp_delta[i]
                y[i] += env * math.cos(w_hz * phase_t + ph)
                env *= dec_step
    ramp = atk if n > atk else n
    inv_atk = 1.0 / atk
    for i in range(ramp):
        y[i] *= i * inv_atk


@njit(cache=True, nogil=True)
def _add_noise_band(y, burst, scale, share, fast_ms, slow_ms, sr):
    """Accumulate one half-octave filtered noise burst with two-exponential envelope."""
    n = len(burst)
    r_fast = math.exp(-1000.0 / (fast_ms * sr))
    r_slow = math.exp(-1000.0 / (slow_ms * sr))
    ef = 1.0 - share
    es = share
    for i in range(n):
        s = ef + es
        if s < 1e-28:
            break
        y[i] += burst[i] * math.sqrt(s) * scale
        ef *= r_fast
        es *= r_slow


def measured_stroke(m, strength, n, sr, rng, tune=1.0):
    """A stroke on a drum or cymbal measured by `drum_fit.py` / `hand_percussion_jax_fit.py`.

    `strength` 1 is its hardest recorded stroke. The head's modes start sharp by
    up to `bend_cents` and settle as tension relaxes; optional `modes_bend_w`
    tapers tension pitch-drop across stiff upper or rigid-shell modes (inspired
    by Anomaly `blood-sound`, MIT), `bend_ms` sets an explicit relaxation time,
    `attack_ms` shapes contact onset speed, and `bloom_depth`/`bloom_ms` model
    upper-mode nonlinear swell on curved metal plates or resonant bodies. Noise
    in half-octave bands up to 16 kHz captures contact snap, skin slaps and
    dense high modes. `tune` scales every mode.
    """
    s = 20*math.log10(max(strength, 1e-4))
    f = np.asarray(m["modes_hz"], dtype=np.float64) * tune
    t60 = np.asarray(m["modes_t60"], dtype=np.float64)
    bend_ms = m.get("bend_ms")
    fall = 1e3 / float(bend_ms) if bend_ms is not None else 2 * math.log(1000) / t60[np.argmin(f)]
    bend = (2**(m["bend_cents"]/1200)-1)*min(strength, 1.5)**2
    use_bend_w = "modes_bend_w" in m
    bend_w = np.asarray(m["modes_bend_w"], dtype=np.float64) if use_bend_w else np.empty(0, dtype=np.float64)
    bloom_depth = float(m.get("bloom_depth", 0.0))
    bloom_ms = max(float(m.get("bloom_ms", 18.0)), 0.5)
    atk = max(1, round(float(m.get("attack_ms", 2.0)) * sr / 1000.0))
    db = np.asarray(m["modes_db"], dtype=np.float64)+np.asarray(m["modes_growth"], dtype=np.float64)*s+rng.normal(0, m["scatter_db"], len(f))
    amps = 10.0**(db/20.0)
    phases = np.asarray(m["modes_phase"], dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    _measured_modes(y, f, t60, amps, phases, float(bend), float(fall), bend_w, use_bend_w, bloom_depth, bloom_ms, int(atk), float(sr))
    size = min(n, sr)
    _, masks, norms, bounds = _band_masks_cached(size, sr)
    noise = _rfft(rng.normal(size=size))
    spec_buf = np.zeros(len(noise), dtype=np.complex128)
    prev_lo, prev_hi = 0, 0
    for b_idx, (a, growth, fast, slow, share) in enumerate(zip(
        m["bands_db"], m["bands_growth"], m["bands_fast_ms"], m["bands_slow_ms"], m["bands_slow_share"]
    )):
        lo, hi = bounds[b_idx]
        if prev_hi > prev_lo:
            spec_buf[prev_lo:prev_hi] = 0.0
        if hi <= lo:
            prev_lo, prev_hi = 0, 0
            continue
        spec_buf[lo:hi] = noise[lo:hi] * masks[b_idx, lo:hi]
        prev_lo, prev_hi = lo, hi
        burst = _irfft(spec_buf, n=size)
        scale = (10.0**((a + growth * s) / 20.0)) / norms[b_idx]
        _add_noise_band(y, burst, scale, float(share), float(fast), float(slow), float(sr))
    return y


def rim_click(b, amp, n, sr):
    return modal_signal(contact(n, sr, .18)*amp, [b["shell_hz"], b["shell_hz"]*2.31, b["shell_hz"]*3.78], [.065, .04, .02], [.6, .25, .1], sr)


def _drum(row, c, rng):
    sr = c["engine"]["sample_rate"]
    p, v = row["pitch"], row["velocity"]/127
    brush = p in BRUSHES
    b = copy.deepcopy(c["kick"] if p in (35, 36) else c["snare"])
    if p in (41, 43, 45, 47, 48, 50):
        b.update(fundamental_hz=c["toms"]["low_hz"] if p in (41, 43, 45) else c["toms"]["high_hz"], bottom_ratio=1.1, air_hz=60., t60=c["toms"]["t60"], gain=c["toms"]["gain"])
    piece = "kick" if p in (35, 36) else "toms" if p in (41, 43, 45, 47, 48, 50) else "snare" if p in (38, 40) else None
    if piece and "measured" in c[piece]:
        m = c[piece]["measured"]
        tune = m["tune"]*(c["toms"]["high_hz"]/c["toms"]["low_hz"] if p in (47, 48, 50) else 1)
        y = measured_stroke(m, v**1.4, round(c["engine"]["tail_seconds"]*sr), sr, rng, tune)*c[piece]["gain"]
        return y if p != 40 else .85*y + .65*rim_click(b, v**1.4, len(y), sr)*b["gain"]
    kick = p in (35, 36)
    snare = p in (38, 39, 40, *BRUSHES)
    if kick:
        # Felt damps the heads; a vent weakens the cavity compression spring.
        b["t60"] /= 1+2*b["felt"]
        b["air_hz"] *= 1-.65*b["port"]
        b["stick_ms"] *= 1.5-b["hardness"]
    held = row["off"]-row["time"] if p in (60, 61) else 0
    n = round((held+c["engine"]["tail_seconds"])*sr)
    amp = v**1.4
    force = contact(n, sr, b["stick_ms"]*(1.5-.65*v))
    if p in (60, 61):
        h = max(1, round(held*sr))
        t = np.arange(h)/sr
        # Bristle friction noise follows the hand's periodic sweep pressure.
        motion = (.4+.6*np.sin(np.pi*t/ max(held, 1e-6))**2)
        noise = lfilter([1, -1], [1, -.65], rng.normal(size=h))
        force[:] = 0
        force[:h] = noise*motion*b["brush_gain"]
        fade = min(h//2, round(.02*sr))
        if fade:
            force[:fade] *= np.linspace(0, 1, fade)
            force[h-fade:h] *= np.linspace(1, 0, fade)
    elif p == 62:
        force = lfilter([1], [1, -.8], rng.normal(size=n)*contact(n, sr, 8))*.6
    f, t60, w, lower_w = drum_modes(b, .7 if p in (37, 39, 40, 61) else .15)
    y = modal_signal(force*amp, f, t60, w, sr)
    if snare:
        lower = modal_signal(force*amp, f, t60, lower_w, sr)
        buzz = bordon_contact(lower, b["snare_threshold"], rng)
        y += b["snare_gain"]*modal_signal(buzz, [1900, 3300, 5700, 8100], [b["wire_t60"], b["wire_t60"]*.7, b["wire_t60"]*.5, b["wire_t60"]*.3], [.5, .35, .2, .12], sr)
    rim = rim_click(b, amp, n, sr)
    if p == 37:
        y = rim*.7
    elif p in (39, 40):
        y = .85*y+rim*.65
    # A smooth, velocity-dependent stick/head contact radiation bandwidth.
    corner = 450+6500*v*v if not kick else 500+4000*b["hardness"]*v
    a = math.exp(-2*math.pi*corner/sr)
    y = lfilter([1-a], [1, -a], y)*b["gain"]
    return y


def plate_modes(c, kind):
    b = c["cymbals"]
    count = b["modes"]
    low = b[f"{kind}_low_hz"]
    # Deterministic quasi-random spacing breaks harmonic combs; frequencies
    # stand in for measured plate eigenmodes, not a membrane Bessel series.
    u = np.linspace(0, 1, count)
    f = low+(14500-low)*u**1.25
    f *= 1+.018*np.sin(np.arange(count)*2.399963)
    t60 = b[f"{kind}_t60"]*(f/low)**(-.2)
    w = (f/low)**b["tilt"]
    if kind == "hat":
        # Two slightly different plates, coupled pairwise by pedal contact.
        f = np.r_[f, f*1.037]
        t60 = np.r_[t60, t60*.92]
        w = np.r_[w, w*.85]
    return f, t60, w/np.sqrt(len(w))


@njit(cache=True, inline="always")
def _cascade(z, coupling, is_hat):
    """Phase-preserving upward transfer conserves the sum of modal powers."""
    half = len(z)//2
    for j in range(len(z)-1):
        if is_hat and j == half-1:
            continue
        a, b = z[j], z[j+1]
        ea, eb = abs(a)**2, abs(b)**2
        fraction = coupling*.02*math.tanh(8*math.sqrt(ea))
        transfer = fraction*ea
        z[j] = a*math.sqrt(1-fraction)
        z[j+1] = b*math.sqrt(1+transfer/eb) if eb > 1e-30 else complex(math.sqrt(transfer), 0)


@njit(cache=True, inline="always")
def _cascade_ri(zr, zi, coupling, is_hat):
    """Split real/imag phase-preserving upward transfer for allocation-free plate stepping."""
    m = len(zr)
    half = m // 2
    c_scale = coupling * 0.02
    for j in range(m - 1):
        if is_hat and j == half - 1:
            continue
        ar, ai = zr[j], zi[j]
        ea = ar * ar + ai * ai
        if ea < 1e-26:
            continue
        x = 8.0 * math.sqrt(ea)
        if x < 0.05:
            x2 = x * x
            th = x * (1.0 - x2 * ((1.0 / 3.0) - x2 * ((2.0 / 15.0) - x2 * ((17.0 / 315.0) - x2 * (62.0 / 2835.0)))))
        elif x > 20.0:
            th = 1.0
        else:
            th = math.tanh(x)
        fraction = c_scale * th
        transfer = fraction * ea
        if fraction < 0.005:
            sa = 1.0 - fraction * (0.5 + fraction * (0.125 + fraction * (0.0625 + fraction * 0.0390625)))
        else:
            sa = math.sqrt(1.0 - fraction)
        zr[j] = ar * sa
        zi[j] = ai * sa
        br, bi = zr[j + 1], zi[j + 1]
        eb = br * br + bi * bi
        if eb > 1e-30:
            u = transfer / eb
            if u < 0.02:
                sb = 1.0 + u * (0.5 - u * (0.125 - u * (0.0625 - u * (0.0390625 - u * 0.02734375))))
            else:
                sb = math.sqrt(1.0 + u)
            zr[j + 1] = br * sb
            zi[j + 1] = bi * sb
        else:
            zr[j + 1] = math.sqrt(transfer)
            zi[j + 1] = 0.0


@njit(cache=True, nogil=True)
def _plate(force, poles, weights, coupling, closure, closed_rate, is_hat):
    """Contracting poles and phase-preserving upward power transfer are passive."""
    m = len(poles)
    n = len(force)
    pr = np.empty(m, dtype=np.float64)
    pi = np.empty(m, dtype=np.float64)
    pr_d = np.empty(m, dtype=np.float64)
    pi_d = np.empty(m, dtype=np.float64)
    for j in range(m):
        pr[j] = poles[j].real
        pi[j] = poles[j].imag
        pr_d[j] = pr[j]
        pi_d[j] = pi[j]
    zr = np.zeros(m, dtype=np.float64)
    zi = np.zeros(m, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    half = m // 2
    last_force = -1
    for i in range(n):
        if force[i] != 0.0:
            last_force = i
    stop_after = 2048 if last_force < 2048 else last_force
    has_coupling = coupling > 0.0
    prev_close = -1.0
    damp = 1.0
    co = 1.0
    si = 0.0
    for i in range(n):
        fi = force[i]
        if is_hat:
            close = closure[i]
            if close != prev_close:
                prev_close = close
                damp = math.exp(-closed_rate * close * close)
                angle = 0.08 * close
                co = math.cos(angle)
                si = math.sin(angle)
                for j in range(m):
                    pr_d[j] = pr[j] * damp
                    pi_d[j] = pi[j] * damp
            if fi != 0.0:
                for j in range(m):
                    ar, ai = zr[j], zi[j]
                    zr[j] = ar * pr_d[j] - ai * pi_d[j] + fi * weights[j]
                    zi[j] = ar * pi_d[j] + ai * pr_d[j]
            else:
                for j in range(m):
                    ar, ai = zr[j], zi[j]
                    zr[j] = ar * pr_d[j] - ai * pi_d[j]
                    zi[j] = ar * pi_d[j] + ai * pr_d[j]
        else:
            if fi != 0.0:
                for j in range(m):
                    ar, ai = zr[j], zi[j]
                    zr[j] = ar * pr[j] - ai * pi[j] + fi * weights[j]
                    zi[j] = ar * pi[j] + ai * pr[j]
            else:
                for j in range(m):
                    ar, ai = zr[j], zi[j]
                    zr[j] = ar * pr[j] - ai * pi[j]
                    zi[j] = ar * pi[j] + ai * pr[j]
        # Transfer power upward within each plate, preserving recipient phase.
        # This is an energy-envelope approximation, not von Karman forces.
        if has_coupling:
            _cascade_ri(zr, zi, coupling, is_hat)
        acc = 0.0
        max_e = 0.0
        if is_hat and si != 0.0:
            for j in range(half):
                ar, ai = zr[j], zi[j]
                br, bi = zr[j + half], zi[j + half]
                nar = co * ar - si * br
                nai = co * ai - si * bi
                nbr = si * ar + co * br
                nbi = si * ai + co * bi
                zr[j], zi[j] = nar, nai
                zr[j + half], zi[j + half] = nbr, nbi
                acc += nar * weights[j] + nbr * weights[j + half]
                e1 = nar * nar + nai * nai
                e2 = nbr * nbr + nbi * nbi
                if e1 > max_e:
                    max_e = e1
                if e2 > max_e:
                    max_e = e2
        else:
            for j in range(m):
                ar, ai = zr[j], zi[j]
                acc += ar * weights[j]
                e1 = ar * ar + ai * ai
                if e1 > max_e:
                    max_e = e1
        y[i] = acc
        if i > stop_after and max_e < 1e-22:
            break
    return y


@njit(cache=True, nogil=True)
def _last_nonzero(y):
    """Return index past the last nonzero sample in `y`."""
    for i in range(len(y) - 1, -1, -1):
        if y[i] != 0.0:
            return i + 1
    return 0


@njit(cache=True, nogil=True)
def _mix_drum_hit(out, y, start, pos, overhead_ms, overhead_gain, bleed_gain, sr):
    """Fuse 1-pole overhead lowpass and stereo close/overhead/bleed accumulation over active samples."""
    active = _last_nonzero(y)
    if active == 0:
        return
    n_out = len(out)
    ny = len(y)
    oh_end = active + 128
    if oh_end > ny:
        oh_end = ny
    angle = (pos + 1.0) * (math.pi * 0.25)
    dir_l = math.cos(angle)
    dir_r = math.sin(angle)
    del_l = int(round((overhead_ms - pos * 0.8) * sr / 1000.0))
    del_r = int(round((overhead_ms + pos * 0.8) * sr / 1000.0))
    oh_gl = overhead_gain * (1.0 - pos * 0.3)
    oh_gr = overhead_gain * (1.0 + pos * 0.3)
    bl_l = int(round(6.0 * sr / 1000.0))
    bl_r = int(round(7.3 * sr / 1000.0))
    oh = 0.0
    for i in range(oh_end):
        yi = y[i] if i < active else 0.0
        oh = 0.25 * yi + 0.75 * oh
        if i < active:
            idx = start + i
            if 0 <= idx < n_out:
                out[idx, 0] += yi * dir_l
                out[idx, 1] += yi * dir_r
        i_ol = start + del_l + i
        if 0 <= i_ol < n_out:
            out[i_ol, 0] += oh * oh_gl
        i_or = start + del_r + i
        if 0 <= i_or < n_out:
            out[i_or, 1] += oh * oh_gr
        i_bl = start + bl_l + i
        if 0 <= i_bl < n_out:
            out[i_bl, 0] += oh * bleed_gain
        i_br = start + bl_r + i
        if 0 <= i_br < n_out:
            out[i_br, 1] += oh * bleed_gain


def _cymbal(row, c, rng, pedal):
    sr, b = c["engine"]["sample_rate"], c["cymbals"]
    p = row["pitch"]
    kind = "hat" if p in HATS else "ride" if p in (51, 53, 59) else "crash"
    n = round(c["engine"]["tail_seconds"]*sr)
    f, t, w = plate_modes(c, kind)
    v = row["velocity"]/127
    force = contact(n, sr, .3 if p == 53 else .8)
    if p != 53:
        k = min(n, math.ceil(max(2.0, 1.8 * sr / 1000.0) + 0.5))
        # Hats consume rng again for rattle, so keep the full n-draw offset for hats only.
        noise = rng.normal(size=n if kind == "hat" else k)
        pulse = contact(n, sr, 1.8)
        force[:k] += lfilter([1, -1], [1, -.25], noise[:k]) * pulse[:k] * .5
    if p == 53:
        w *= np.exp(-((f-2300)/1800)**2)
    closure = np.full(n, row.get("pedal", {42: 1., 44: 1., 46: 0., 63: .5}.get(p, 0.)))
    if kind == "hat":
        has_change = False
        base_val = closure[0]
        for time, value in pedal:
            if time >= row["time"]:
                idx = max(0, round((time-row["time"])*sr))
                if idx < n and value != base_val:
                    has_change = True
                closure[idx:] = value
        if has_change:
            # Contact release is smoothed over 2 ms to avoid waveform steps.
            a = math.exp(-1/(.002*sr))
            closure = lfilter([1-a], [1, -a], closure, zi=[closure[0]*a])[0]
    poles = np.exp(-math.log(1000)/(t*sr)+2j*np.pi*f/sr)
    y = _plate(force*v**1.4, poles, w, b["coupling"], closure, math.log(1000)/(b["closed_t60"]*sr), kind == "hat")
    # Intermittent two-plate rattle is tied to contact and plate vibration.
    if kind == "hat":
        active = _last_nonzero(y)
        if active > 0:
            rlen = min(n, active + 64)
            rattle = np.abs(y[:rlen]) * closure[:rlen] * (1.0 - closure[:rlen] * 0.8) * rng.normal(size=rlen)
            y[:rlen] += lfilter([1, -1], [1, -.4], rattle) * .25
    gain = b["gain"] * (b["hat_gain"] if kind == "hat" else 1.0) * (.7 if p == 44 else 1.0)
    active = _last_nonzero(y)
    if active > 0:
        y[:active] *= gain
    return y


def hit(row, c=None, seed=None, pedal=()):
    c = load_config() if c is None else c
    if row["pitch"] not in KEYS or not 1 <= row["velocity"] <= 127 or not np.isfinite([row["time"], row["off"]]).all() or row["time"] < 0 or row["off"] <= row["time"]:
        raise ValueError("invalid drum gesture; pitches select kit pieces, explicit releases required")
    rng = np.random.default_rng(c["engine"]["seed"] if seed is None else seed)
    y = _cymbal(row, c, rng, pedal) if row["pitch"] in (*HATS, 49, 51, 53, 57, 59) else _drum(row, c, rng)
    # Only an inaudible terminal tail is tapered; note-off stops friction,
    # while struck drums/cymbals continue their natural decay.
    fade = min(len(y), round(.04*c["engine"]["sample_rate"]))
    y[-fade:] *= np.linspace(1, 0, fade)
    return y


def _pan(pitch):
    if pitch in HATS:
        return -.65
    if pitch in (41, 43, 45):
        return .45
    if pitch in (47, 48, 50):
        return -.25
    if pitch in (51, 53, 59):
        return .6
    if pitch in (49, 57):
        return -.45
    return -.08 if pitch in (37, 38, 39, 40, *BRUSHES) else 0.


_WARMED = False


def _warm_kernels():
    """Compile or load cached Numba kernels before parallel hit synthesis."""
    global _WARMED
    if _WARMED:
        return
    z = np.zeros(4, dtype=np.float64)
    f = np.array([200.0, 400.0], dtype=np.float64)
    t = np.array([0.1, 0.1], dtype=np.float64)
    w = np.array([1.0, 1.0], dtype=np.float64)
    _measured_modes(z, f, t, w, np.zeros(2, dtype=np.float64), 0.0, 10.0, np.empty(0, dtype=np.float64), False, 0.0, 18.0, 96, 48000.0)
    _add_noise_band(z, z, 1.0, 0.5, 5.0, 50.0, 48000.0)
    _plate(z, np.ones(2, dtype=np.complex128) * 0.9, w, 0.02, z, 0.01, True)
    _plate(z, np.ones(2, dtype=np.complex128) * 0.9, w, 0.02, z, 0.01, False)
    _last_nonzero(z)
    _mix_drum_hit(np.zeros((4, 2), dtype=np.float64), z, 0, 0.0, 4.0, 0.3, 0.1, 48000)
    modal_signal(z, f, t, w, 48000)
    _WARMED = True


def render(rows, seconds, config=None, pedal=(), workers=1):
    """Fixed-gain stereo close/overhead/bleed mix; room belongs to the studio."""
    c = load_config() if config is None else config
    sr, m = c["engine"]["sample_rate"], c["mics"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("duration must be positive")
    if any(not math.isfinite(t) or t < 0 or not 0 <= v <= 1 for t, v in pedal):
        raise ValueError("invalid pedal timeline")
    explicit_pedal = list(pedal)
    pedal = list(pedal)
    # GM hat keys set the shared physical pedal until CC4 takes control.
    # A foot chick explicitly closes the plates, including ringing open hits.
    defaults = {42: 1., 44: 1., 46: 0., 63: .5}
    for row in sorted(rows, key=lambda r: r["time"]):
        if row["pitch"] in HATS and (row["pitch"] == 44 or not any(t <= row["time"] for t, _ in explicit_pedal)):
            pedal.append((row["time"], defaults[row["pitch"]]))
    pedal.sort(key=lambda event: event[0])
    ordered = sorted(rows, key=lambda r: (r["time"], r["pitch"]))
    items = []
    for ordinal, row in enumerate(ordered):
        if row["off"]+c["engine"]["tail_seconds"] > seconds+1/sr:
            raise ValueError("render duration must include final release and tail")
        r = dict(row)
        prior = [v for t, v in pedal if t <= r["time"]]
        if prior and r["pitch"] in HATS:
            r["pedal"] = prior[-1]
        items.append((ordinal, r))
    out = np.zeros((round(seconds*sr), 2))
    oh_ms = float(m["overhead_ms"])
    oh_gain = float(m["overhead_gain"])
    bl_gain = float(m["bleed_gain"])
    def render_one(item):
        ordinal, r = item
        y = hit(r, c, c["engine"]["seed"]+ordinal, pedal)
        return y, round(r["time"]*sr), _pan(r["pitch"])*m["width"]
    def mix_one(res):
        y, start, pos = res
        _mix_drum_hit(out, y, start, pos, oh_ms, oh_gain, bl_gain, sr)
    if workers > 1 and len(items) > 1:
        _warm_kernels()
        in_flight = deque()
        max_flight = workers * 2
        with ThreadPoolExecutor(workers) as pool:
            for item in items:
                in_flight.append(pool.submit(render_one, item))
                if len(in_flight) >= max_flight:
                    mix_one(in_flight.popleft().result())
            while in_flight:
                mix_one(in_flight.popleft().result())
    else:
        for item in items:
            mix_one(render_one(item))
    return out*c["engine"]["output_gain"]
