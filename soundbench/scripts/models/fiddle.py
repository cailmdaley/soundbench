"""Four bowed velocity waveguides, passive bridge mixing and modal radiation.

The bow junction solves static adhesion or a Stribeck sliding branch against
string impedance. No oscillator schedules slip events and no samples synthesize
sound. String numbers are high to low; all event times are seconds.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
from numba import njit
from scipy.fft import rfft as _rfft
from scipy.signal import butter, firwin, firwin2, freqz, lfilter, minimum_phase, oaconvolve, sosfilt
from soundbench.scripts.models.string_loss import cached_arrays, design_loss
import soundbench.scripts.models.fiddle_player as fiddle_player
from soundbench.scripts.models.fiddle_player import normal_force, bow_shape, grit_controls, helmholtz, helmholtz_score
from soundbench.scripts.paths import preset_path, read_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path('fiddle')
# The player's habits, where a preset doesn't set them: the house fiddler's.
PLAYER = dict(calibration='fiddle', vibrato_cents=12., vibrato_after=.7, vibrato_delay=.25, vibrato_ramp=.12,
              vibrato_rate=5.5, stroke_seconds=0., change_dip=.03, drift=0., drift_hz=[.05, .6],
              dynamics_speed=2.2, dynamics_position=.94, dynamics_force=0., pluck_seconds=.004,
              pluck_release_ratio=1./6., pluck_lowpass_hz=0., pluck_position=.2, pluck_force=.3,
              preview=True, dig=0.)
PICKUP = dict(position=.06, resonance_hz=4500., resonance_q=1.5, drive=.4, drive_db=[-12., 18.], dark_hz=1500.)


def _finite(table):
    for value in table.values():
        if isinstance(value, dict):
            _finite(value)
        elif not isinstance(value, str) and not np.all(np.isfinite(np.asarray(value, dtype=float))):
            raise ValueError('parameters must be finite')


BOWED_GESTURE_BOUNDS = {
    "bite_overshoot": (0.0, 1.5),
    "onset_beta_shift": (0.0, 0.8),
    "swell_depth": (-0.6, 0.8),
    "swell_peak": (0.05, 0.95),
    "turn_force_lift": (0.0, 0.9),
    "slur_ease": (0.0, 0.8),
    "dynamics_force": (-1.0, 1.5),
    "vibrato_delay_s": (0.0, 2.0),
    "vibrato_ramp_s": (0.01, 2.0),
    "vibrato_cents": (0.0, 35.0),
    "vibrato_rate": (4.0, 8.0),
    "release_lift_power": (0.5, 8.0),
}


def load_config(path=CONFIG, tuning='standard'):
    """A bowed-string preset, its strings tuned to `tuning`: 'standard' (the
    preset's open strings), a name from its `tunings`, or four MIDI pitches
    high to low."""
    c = read_preset(path)
    if not {'engine', 'strings', 'bow', 'body'} <= set(c) <= {'engine', 'strings', 'bow', 'body', 'player', 'pickup', 'amplifier', 'gesture'}:
        raise ValueError('expected engine, strings, bow, body, and optionally player, pickup, amplifier, gesture')
    _finite({k: v for k, v in c.items() if k != 'amplifier'})
    c['player'] = dict(PLAYER, **c.get('player', {}))
    if 'pickup' in c:
        c['pickup'] = dict(PICKUP, **c['pickup'])
    e, s, b, body, p = (c[k] for k in ('engine', 'strings', 'bow', 'body', 'player'))
    if e['sample_rate'] != 48000 or e['output_gain'] <= 0 or not 0.5 <= e['tail_seconds'] <= 10 or type(e['seed']) is not int or e['seed'] < 0:
        raise ValueError('invalid engine')
    tunings = s.pop('tunings', {})
    if isinstance(tuning, str) and tuning != 'standard' and tuning not in tunings:
        raise ValueError(f"tuning must be standard, {', '.join(tunings)} or four MIDI pitches")
    s['open_midi'] = list(tuning if not isinstance(tuning, str) else s['open_midi'] if tuning == 'standard' else tunings[tuning])
    # The delay lines hold a period down to C2.
    if len(s['open_midi']) != 4 or any(type(m) is not int or not 36 <= m <= 96 for m in s['open_midi']):
        raise ValueError('four open strings, MIDI 36..96')
    if np.shape(s['impedance']) != (4,) or min(s['impedance']) <= 0 or not 0 <= s['coupling'] <= .05 or not -.3 <= s['dispersion'] <= 0 or not .03 <= s['release_seconds'] <= 1 or not 0 <= s['max_semitones'] <= 24:
        raise ValueError('invalid strings')
    if 'loss_taps' in s and (type(s['loss_taps']) is not int or not 33 <= s['loss_taps'] <= 1025):
        raise ValueError('loss_taps: an integer 33..1025')
    if len(s['decay_hz']) != len(s['decay_t60']) or len(s['decay_hz']) < 2 or min(s['decay_hz']+s['decay_t60']) <= 0 or np.any(np.diff(s['decay_hz']) <= 0):
        raise ValueError('invalid loss curve')
    if not 0 < b['mu_dynamic'] < b['mu_static'] <= 2 or not .002 <= b['stribeck_velocity'] <= .5 or b.get('friction', 'gaussian') not in ('gaussian', 'hyperbolic') or not .002 <= b['force'] <= 1 or not .01 <= b['speed'] <= .5 or not .04 <= b['position'] <= .3 or not .001 <= b['attack_seconds'] <= .1 or not .001 <= b['change_seconds'] <= .05:
        raise ValueError('invalid bow')
    if 'bite_seconds' in b and not .001 <= b['bite_seconds'] <= .1:
        raise ValueError('invalid bow bite_seconds')
    if 'ribbon_hz' in b and not 0. <= b['ribbon_hz'] <= 20000.:
        raise ValueError('invalid bow ribbon_hz')
    if 'ribbon_dynamics' in b and not 0. <= b['ribbon_dynamics'] <= 5.:
        raise ValueError('invalid bow ribbon_dynamics')
    if not 0 <= b['roughness'] <= .2 or not 200 <= b['roughness_hz'] <= 12000:
        raise ValueError('invalid bow roughness')
    if not 0 <= b['pressure_wobble'] <= .3 or not 0 <= b['speed_wobble'] <= .2 or not 1 <= b['wobble_hz'][0] < b['wobble_hz'][1] <= 400:
        raise ValueError('invalid bow wobble')
    f, db = np.asarray(body['envelope_hz']), np.asarray(body['envelope_db'])
    if f.ndim != 1 or len(f) < 4 or f.shape != db.shape or np.any(np.diff(f) <= 0) or f[0] < 50 or f[-1] > 20000 or np.any(abs(db) > 60):
        raise ValueError('invalid body envelope')
    if type(body['ripple_modes']) is not int or not 0 <= body['ripple_modes'] <= 200 or not 0 <= body['ripple_gain'] <= 3 or type(body['ripple_seed']) is not int or not -6 <= body['tilt_db_per_octave'] <= 6:
        raise ValueError('invalid body ripple or tilt')
    if not 50 <= body.get('ripple_hz', [250, 7000])[0] < body.get('ripple_hz', [250, 7000])[1] <= 16000:
        raise ValueError('invalid body ripple band')
    if 'corpus_modes' in body:
        for mode in body['corpus_modes']:
            if len(mode) != 3 or not (40 <= mode[0] <= 16000 and .005 <= mode[1] <= .5 and abs(mode[2]) <= 10):
                raise ValueError('invalid body corpus_modes entry [hz, t60, amp]')
    if not (0 <= p['vibrato_cents'] <= 35 and 0 <= p['vibrato_delay'] <= 2 and .01 <= p['vibrato_ramp'] <= 2 and 4 <= p['vibrato_rate'] <= 8
            and p['vibrato_after'] >= 0 and (p['stroke_seconds'] == 0 or .3 <= p['stroke_seconds'] <= 20) and .005 <= p['change_dip'] <= .2
            and 0 <= p['drift'] <= .5 and 0 < p['drift_hz'][0] < p['drift_hz'][1] <= 5 and p['dynamics_speed'] >= 0 and p['dynamics_position'] >= 0
            and -1. <= p['dynamics_force'] <= 1.5
            and .0005 <= p['pluck_seconds'] <= .03 and .05 <= p['pluck_release_ratio'] <= 1.5 and 0 <= p['pluck_lowpass_hz'] <= 20000
            and .04 <= p['pluck_position'] <= .5 and p['pluck_force'] > 0
            and type(p['preview']) is bool and 0 <= p['dig'] <= 3):
        raise ValueError('invalid player')
    if p['dig'] and 'pickup' not in c:
        raise ValueError('a player digs in with a pickup\'s drive: dig needs a pickup')
    p['table'] = fiddle_player.calibration(p['calibration'])
    if 'pickup' in c and not (0 < c['pickup']['position'] < .5 and 500 <= c['pickup']['resonance_hz'] <= 16000 and 0 <= c['pickup']['drive'] <= 1):
        raise ValueError('invalid pickup')
    if 'gesture' in c:
        g = c['gesture']
        if not isinstance(g, dict):
            raise ValueError('gesture must be a table')
        extra = set(g) - set(BOWED_GESTURE_BOUNDS)
        if extra:
            raise ValueError(f'unknown bowed gesture keys: {sorted(extra)}')
        for k, v in g.items():
            lo, hi = BOWED_GESTURE_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f'gesture.{k} must be a finite number in [{lo}, {hi}]')
    return c


def assign_string(pitch, config, explicit=None, occupied=(), slack=0.0):
    if explicit is not None and (type(explicit) is not int or explicit not in range(1, 5)):
        raise ValueError('string must be 1..4, high to low')
    opens = config['strings']['open_midi']
    pool = [explicit-1] if explicit is not None else range(4)
    choices = [s for s in pool if 0 <= pitch-opens[s] <= config['strings']['max_semitones']]
    free = [s for s in choices if s not in occupied]
    if free:
        return min(free, key=lambda s: (pitch-opens[s], s))
    if slack > 0:
        relaxed = [s for s in pool if s not in occupied and -slack <= pitch-opens[s] < 0]
        if relaxed:
            return min(relaxed, key=lambda s: (opens[s]-pitch, s))
    raise ValueError(f'no free playable string for MIDI {pitch}; pin double stops')


def _assign_note_string(pitch_start, pitch_min, pitch_max, config, explicit=None, occupied=(), slack=0.0):
    """Pick a free string covering a note's bend range, falling back to `slack` below open."""
    if pitch_min == pitch_max:
        return assign_string(pitch_start, config, explicit, occupied, slack=slack)
    if explicit is not None and (type(explicit) is not int or explicit not in range(1, 5)):
        raise ValueError('string must be 1..4, high to low')
    opens = config['strings']['open_midi']
    max_st = config['strings']['max_semitones']
    pool = [explicit-1] if explicit is not None else range(4)
    full = [s for s in pool if s not in occupied and opens[s] <= pitch_min and pitch_max <= opens[s]+max_st]
    if full:
        return min(full, key=lambda s: (pitch_start-opens[s], s))
    return assign_string(pitch_start, config, explicit, occupied, slack=slack)


# The bow junction runs at twice the output rate. Slip times fall on the
# kernel's sample grid; at 48 kHz that quantization repeats every few periods
# and leaves sidebands about 20 dB under the harmonics in the 2-5 kHz band.
OVERSAMPLE = 2
RATE = 48000*OVERSAMPLE


@lru_cache(maxsize=8)
def _loss(serialized):
    """Loop filters and their phase delays per semitone, from a semitone below
    the lowest open string to the top of the highest; the lowest is returned too.

    With `loss_taps`, a filter carries the decay exactly at its fundamental
    and only the faster decay of the partials above as its shape, which a
    short filter would otherwise smear across a low string's partials;
    without it, one 65-tap filter carries the whole curve.
    """
    def _build():
        s = json.loads(serialized)
        low = min(s['open_midi'])-2
        rates = np.log(1000)/np.array(s['decay_t60'])
        bank, delay = [], []
        for p in range(low, max(s['open_midi'])+s['max_semitones']+1):
            f = 440*2**((p-69)/12)
            if 'loss_taps' in s:
                at = np.interp(math.log(f), np.log(s['decay_hz']), rates)
                h = design_loss(s['decay_hz'], np.maximum(rates-at, 0), f, taps=s['loss_taps'], fs=RATE)
                _, response = freqz(h, worN=[2*np.pi*f/RATE])
                h *= math.exp(-at/f)/abs(response[0])
                # Still contractive: a filter that rose above unity anywhere comes back under it.
                resp_full = _rfft(h, 32768)
                h *= min(1., (1-1e-6)/np.max(np.abs(resp_full)))
            else:
                h = design_loss(s['decay_hz'], rates, f, fs=RATE)
            _, response = freqz(h, worN=[2*np.pi*f/RATE])
            a = s['dispersion']
            z = np.exp(-2j*np.pi*f/RATE)
            ap = (a+z)/(1+a*z)
            bank.append(h)
            delay.append(-np.angle(response[0]*ap)/(2*np.pi*f/RATE))
        return (np.array(bank), np.array(delay), np.array([low], dtype=np.int64))
    bank_arr, delay_arr, low_arr = cached_arrays("fiddle_loss_v2", serialized, _build)
    return bank_arr, delay_arr, int(low_arr[0])


@njit(cache=True, nogil=True)
def _read(buf, index, delay):
    pos = index-delay
    i = int(math.floor(pos))
    frac = pos-i
    return (1-frac)*buf[i & 2047] + frac*buf[(i+1) & 2047]


@njit(cache=True, nogil=True)
def _kernel(pitches, force, speed, beta, damping, rough, excite, bank, phase, low, impedance, dispersion, coupling, mu_s, mu_d, vs, hyperbolic, rate, state=None):
    n = pitches.shape[1]
    taps = bank.shape[1]
    if state is None:
        left, right = np.zeros((4, 2048)), np.zeros((4, 2048))
        hist = np.zeros((4, taps))
        apx, apy, previous = np.zeros(4), np.zeros(4), np.zeros(4)
        adhered = np.ones(4, dtype=np.uint8)
        start = 0
    else:
        left, right, hist = state[0].copy(), state[1].copy(), state[2].copy()
        apx, apy, previous = state[3].copy(), state[4].copy(), state[5].copy()
        adhered, start = state[6].copy(), state[7]
    # Doubled reversed history ring lets the FIR accumulate forward with unit stride.
    hrev = np.zeros((4, 2 * taps))
    if state is not None:
        prev_i = start - 1
        for s in range(4):
            for m in range(taps):
                idx = (prev_i - m) % taps
                if idx < 0:
                    idx += taps
                val = hist[s, idx]
                hrev[s, m] = val
                hrev[s, m + taps] = val
    hpos = 0
    out = np.zeros((4, n))
    stick = np.zeros((4, n), dtype=np.uint8)
    next_bridge = np.empty(4)
    prev_pitch = np.full(4, -1e9)
    c_k = np.zeros(4, dtype=np.int64)
    c_frac = np.zeros(4)
    c_comp = np.zeros(4)
    c_period = np.zeros(4)
    max_k = len(bank) - 2
    one_minus_coup = 1.0 - coupling
    p0, p1, p2, p3 = previous[0], previous[1], previous[2], previous[3]
    for local in range(n):
        i = start+local
        hpos = hpos - 1 if hpos > 0 else taps - 1
        # Convex bridge scattering is passive, including the unbowed strings.
        common = 0.25 * (p0 + p1 + p2 + p3)
        for s in range(4):
            pitch = pitches[s, local]
            if pitch != prev_pitch[s]:
                prev_pitch[s] = pitch
                f = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
                k = int(math.floor(pitch)) - low
                if k < 0:
                    k = 0
                elif k > max_k:
                    k = max_k
                frac = pitch - (k + low)
                if frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                c_k[s] = k
                c_frac[s] = frac
                c_comp[s] = phase[k]*(1.0-frac)+phase[k+1]*frac
                c_period[s] = rate/f
            k = c_k[s]
            frac = c_frac[s]
            comp = c_comp[s]
            period = c_period[s]
            bs = beta[s, local]
            dl = bs*period
            if dl < 2.0:
                dl = 2.0
            dr = (1.0-bs)*period-comp-0.15
            if dr < 2.0:
                dr = 2.0
            a = -_read(left[s], i, dl)
            bridge = _read(right[s], i, dr)
            h_in = one_minus_coup*bridge + coupling*common
            hrev[s, hpos] = h_in
            hrev[s, hpos + taps] = h_in
            if frac == 0.0:
                s0 = 0.0
                for j in range(taps):
                    s0 += bank[k, j] * hrev[s, hpos + j]
                filtered = s0
            else:
                s0 = 0.0
                s1 = 0.0
                for j in range(taps):
                    hv = hrev[s, hpos + j]
                    s0 += bank[k, j] * hv
                    s1 += bank[k + 1, j] * hv
                filtered = (1.0 - frac) * s0 + frac * s1
            dispersed = dispersion*filtered+apx[s]-dispersion*apy[s]
            apx[s], apy[s] = filtered, dispersed
            b = -dispersed
            free = a+b
            relative = speed[s, local]-free
            normal = force[s, local]
            two_z = 2.0*impedance[s]
            required = two_z*relative
            friction = 0.0
            # Rosin and hair irregularity scale both friction coefficients, so
            # bow noise is born at the contact and jitters each slip.
            if normal > 1e-10:
                grain = 1.0+rough[s, local]
                ms, md = mu_s*grain, mu_d*grain
                if hyperbolic:
                    # mu(v) = md + (ms-md)/(1+v/vs). With F = 2Z(r-v) the sliding
                    # speed v solves 2Z v^2 - B v - C = 0; a slipping string follows
                    # the larger root and is captured where that root vanishes.
                    r = abs(relative)
                    stuck = abs(required) <= ms*normal
                    if not adhered[s] or not stuck:
                        B = two_z*(r-vs)-normal*md
                        C = vs*(two_z*r-normal*ms)
                        disc = B*B+4.0*two_z*C
                        v = (B+math.sqrt(disc))/(2.0*two_z) if disc >= 0.0 else 0.0
                        stuck = v <= 0.0
                    if stuck:
                        friction = required
                        stick[s, local] = 1
                        adhered[s] = 1
                    else:
                        adhered[s] = 0
                        friction = (1.0 if relative >= 0.0 else -1.0)*two_z*(r-v)
                else:
                    if abs(required) <= (ms if adhered[s] else md)*normal:
                        friction = required
                        stick[s, local] = 1
                        adhered[s] = 1
                    else:
                        # On this branch relative speed stays away from zero.
                        # Bisection solves F=N*mu(v_b-v_free-F/(2Z)).
                        adhered[s] = 0
                        sign = 1.0 if relative >= 0.0 else -1.0
                        lo, hi = md*normal, min(ms*normal, abs(required))
                        inv_two_z = 1.0 / two_z
                        inv_vs = 1.0 / vs
                        abs_rel = abs(relative)
                        for _ in range(12):
                            mid = 0.5*(lo+hi)
                            slip = abs_rel-mid*inv_two_z
                            if slip < 0.0:
                                slip = 0.0
                            sv = slip * inv_vs
                            mu = md+(ms-md)*math.exp(-sv*sv)
                            if mid > normal*mu:
                                hi = mid
                            else:
                                lo = mid
                        friction = sign*0.5*(lo+hi)
            # A plucking finger's force enters where the bow's would.
            added = (friction+excite[s, local])/two_z
            gain = damping[s, local]
            idx_w = i & 2047
            left[s, idx_w] = (b+added)*gain
            right[s, idx_w] = (a+added)*gain
            next_bridge[s] = bridge
            out[s, local] = bridge
        p0, p1, p2, p3 = next_bridge[0], next_bridge[1], next_bridge[2], next_bridge[3]
    previous[0], previous[1], previous[2], previous[3] = p0, p1, p2, p3
    if n > 0:
        last_i = start + n - 1
        for s in range(4):
            for j in range(taps):
                hist[s, (last_i - j) % taps] = hrev[s, hpos + j]
    return out, stick, (left, right, hist, apx, apy, previous, adhered, start+n)


@njit(cache=True)
def _ribbon_smooth(raw, pole_arr, state):
    """Amplitude-bounded post-bridge 1-pole bow-ribbon corner-rounding smoother at 48 kHz."""
    out = np.empty_like(raw)
    st = state.copy()
    for s in range(raw.shape[0]):
        y = st[s]
        for i in range(raw.shape[1]):
            p = pole_arr[s, i]
            y = (1.0 - p) * raw[s, i] + p * y
            out[s, i] = y
        st[s] = y
    return out, st


@njit(cache=True)
def _body_modes_numba(sig2d, m_num, m_a1, m_a2, state):
    """Add parallel 2nd-order body resonator responses to `sig2d`, updating `state` in place."""
    rows, n = sig2d.shape
    n_modes = len(m_num)
    out = sig2d.copy()
    for r in range(rows):
        for m in range(n_modes):
            b0 = m_num[m]
            a1 = m_a1[m]
            a2 = m_a2[m]
            z0 = state[r, m, 0]
            z1 = state[r, m, 1]
            for i in range(n):
                x = sig2d[r, i]
                y = b0 * x + z0
                z0 = -a1 * y + z1
                z1 = -a2 * y
                out[r, i] += y
            state[r, m, 0] = z0
            state[r, m, 1] = z1
    return out


@lru_cache(maxsize=8)
def _body(serialized):
    """Minimum-phase radiation envelope and seeded fine-structure modes."""
    b = json.loads(serialized)
    def _build_fir():
        knots, db = np.log(b['envelope_hz']), np.asarray(b['envelope_db'], float)
        grid = np.linspace(0, 24000, 8193)
        x = np.log(np.maximum(grid, 20))
        # Outside the fitted band the envelope falls at 12 dB per octave.
        level = np.interp(x, knots, db)-12*(np.maximum(0, knots[0]-x)+np.maximum(0, x-knots[-1]))/math.log(2)
        level += b['tilt_db_per_octave']*np.maximum(0, x-math.log(1000))/math.log(2)
        level -= np.interp(math.log(1000), knots, db)
        return (minimum_phase(firwin2(2047, grid, 10**(level/10), fs=48000), n_fft=65536),)
    fir_key = json.dumps({k: b[k] for k in ('envelope_hz', 'envelope_db', 'tilt_db_per_octave')}, sort_keys=True)
    fir = cached_arrays("fiddle_body_fir_v1", fir_key, _build_fir)[0]
    rng = np.random.default_rng(b['ripple_seed'])
    count = b['ripple_modes']
    low, high = b.get('ripple_hz', [250, 7000])
    frequency = np.sort(np.exp(rng.uniform(math.log(low), math.log(high), count)))
    q = rng.uniform(12, 30, count)
    gain = b['ripple_gain']*rng.lognormal(0, .5, count)
    modes = []
    if 'corpus_modes' in b:
        for f_hz, t60, g in b['corpus_modes']:
            r = math.exp(-math.log(1000.)/(48000.*t60))
            angle = 2*math.pi*f_hz/48000.
            numerator = (1-r)*abs(1-r*np.exp(-2j*angle))
            modes.append((g*numerator, (1., -2*r*math.cos(angle), r*r)))
    for f, quality, g in zip(frequency, q, gain):
        r = math.exp(-math.pi*f/(quality*48000))
        angle = 2*math.pi*f/48000
        # Peak-normalized resonator: unit gain at its centre frequency.
        numerator = (1-r)*abs(1-r*np.exp(-2j*angle))
        modes.append((g*numerator, (1., -2*r*math.cos(angle), r*r)))
    return fir, modes


class _Body:
    """Bridge-to-air radiation as a stream: fine-structure modes, then the
    fitted envelope (overlap-add), then a 10 Hz high-pass."""

    def __init__(self, config, shape):
        self.fir, self.modes = _body(json.dumps(config['body'], sort_keys=True))
        lead = tuple(shape[:-1])
        self.rows = int(np.prod(lead)) if lead else 1
        self.m_num = np.array([num for num, _ in self.modes], dtype=np.float64)
        self.m_a1 = np.array([den[1] for _, den in self.modes], dtype=np.float64)
        self.m_a2 = np.array([den[2] for _, den in self.modes], dtype=np.float64)
        self.mode_state = np.zeros((self.rows, len(self.modes), 2), dtype=np.float64)
        self.tail = np.zeros(lead+(len(self.fir)-1,))
        self.pole = math.exp(-2*np.pi*10/48000)
        self.highpass_state = np.zeros(lead+(1,))

    def __call__(self, signal):
        arr = np.asarray(signal, dtype=np.float64)
        if len(self.modes):
            sig2d = np.ascontiguousarray(arr.reshape(self.rows, arr.shape[-1]))
            y = _body_modes_numba(sig2d, self.m_num, self.m_a1, self.m_a2, self.mode_state).reshape(arr.shape)
        else:
            y = arr.copy()
        full = oaconvolve(y, self.fir.reshape((1,)*(y.ndim-1)+(-1,)), axes=-1)
        full[..., :self.tail.shape[-1]] += self.tail
        n = y.shape[-1]
        y, self.tail = full[..., :n], full[..., n:].copy()
        y, self.highpass_state = lfilter([1, -1], [1, -self.pole], y, axis=-1, zi=self.highpass_state)
        return y


def body_filter(signal, config):
    """Bridge-to-air radiation of a whole signal."""
    return _Body(config, np.shape(signal))(signal)


@lru_cache(maxsize=8)
def _noise_filter(band, btype):
    sos = butter(2, band, btype=btype, fs=48000, output='sos')
    impulse = np.zeros(1 << 20)
    impulse[0] = 1
    return sos, math.sqrt(np.sum(sosfilt(sos, impulse)**2))


class _Noise:
    """Seeded filtered noise of unit variance, continuous across blocks.

    It is scaled by the filter's noise gain rather than by the sample
    deviation, so the level doesn't depend on block or render length.
    """

    def __init__(self, seed, band, btype):
        self.rng = np.random.default_rng(np.random.SeedSequence(seed))
        self.sos, self.scale = _noise_filter(band, btype)
        self.state = np.zeros((self.sos.shape[0], 2))

    def __call__(self, n):
        y, self.state = sosfilt(self.sos, self.rng.normal(size=n), zi=self.state)
        return y/self.scale


def _strokes(t, changes, width):
    """Bow direction and the speed dip of a bow turning at each of `changes` (seconds)."""
    sign, dip = np.ones_like(t), np.ones_like(t)
    for change in changes:
        sign[t >= change] *= -1
        dip = np.minimum(dip, np.clip(abs(t-change)/width, 0, 1))
    return sign, dip


def _pluck_slice(i, j, on, seconds, release_ratio=1./6., lowpass_hz=0.):
    """Evaluate a fingertip pluck over samples [i, j), invariant to block boundaries."""
    if lowpass_hz <= 0.:
        t = (np.arange(i, j)-on)/48000
        rise = np.sin(np.pi/2*np.clip(t/seconds, 0, 1))**2
        fall = np.cos(np.pi/2*np.clip((t-seconds)/(seconds*release_ratio), 0, 1))**2
        return np.where(t < seconds, rise, fall)*(t >= 0)
    # Precompute the full finite pluck + filter ring from sample `on` so block splits never reset filter state.
    tail_s = max(0.02, 4.0 / max(lowpass_hz, 50.0))
    total_len = max(1, round((seconds * (1.0 + release_ratio) + tail_s) * 48000))
    end_idx = on + total_len
    a, b = max(i, on), min(j, end_idx)
    out = np.zeros(j - i)
    if a >= b:
        return out
    t_full = np.arange(total_len) / 48000
    rise = np.sin(np.pi/2*np.clip(t_full/seconds, 0, 1))**2
    fall = np.cos(np.pi/2*np.clip((t_full-seconds)/(seconds*release_ratio), 0, 1))**2
    pulse = np.where(t_full < seconds, rise, fall)
    sos = butter(2, lowpass_hz, btype='lowpass', fs=48000, output='sos')
    filtered = sosfilt(sos, pulse)
    out[a - i:b - i] = filtered[a - on:b - on]
    return out


def _curves(note, i, j):
    """Pitch, bow force, bow speed, contact point and finger force of one note over samples [i, j)."""
    t = (np.arange(i, j)-note['on'])/48000
    pitch = note['base']+note['slide']*np.maximum(0, 1-t/note['slide_seconds'])
    bend0 = note.get('bend', 0.0)
    bend_events = [(a, value) for a, control, value in note['controls'] if control == 'bend']
    if bend0 != 0.0 or bend_events:
        bend = np.full(j-i, bend0)
        idx = np.arange(i, j)
        ramp = max(1, round(.004*48000))
        prev = bend0
        for pos, (a, value) in enumerate(bend_events):
            if a <= note['on']:
                bend[:] = value
                prev = value
                continue
            next_a = bend_events[pos+1][0] if pos+1 < len(bend_events) else a+ramp
            span = max(1, min(ramp, next_a-a))
            u = np.clip((idx-a)/span, 0., 1.)
            bend = np.where(idx >= a, prev+(value-prev)*u, bend)
            prev = value
        pitch = pitch + bend
    vibrato_env = np.clip((t-note['vibrato_delay'])/note['vibrato_ramp'], 0, 1)
    pitch += note['vibrato']/100*np.sin(2*np.pi*note['vibrato_rate']*np.maximum(0, t-note['vibrato_delay'])+note['phase'])*vibrato_env
    if note['pizz']:
        zero = np.zeros(j-i)
        return pitch, zero, zero, np.full(j-i, note['position']), note['pluck_force']*_pluck_slice(
            i, j, note['on'], note['pluck_seconds'], note.get('pluck_release_ratio', 1./6.), note.get('pluck_lowpass_hz', 0.)), np.full(j-i, -1.)
    force = np.full(j-i, note['force'])
    speed = np.full(j-i, note['direction']*note['speed'])
    beta = np.full(j-i, note['position'])
    dynamics = None if note['dynamics'] is None else np.full(j-i, note['dynamics'])
    for a, control, value in note['controls']:
        k = max(a, i)-i
        if control == 'force':
            force[k:] = value
        elif control == 'speed':
            speed[k:] = note['direction']*value
        elif control == 'dynamics':
            if dynamics is None:
                dynamics = np.full(j-i, .75)
            dynamics[k:] = value
        elif control == 'position':
            beta[k:] = value
    if dynamics is not None:
        # Louder is a faster bow nearer the bridge, as a player plays it.
        speed = np.clip(speed*np.exp(note['dynamics_speed']*(dynamics-.75)), -.5, .5)
        beta = np.clip(beta*np.exp(-note['dynamics_position']*(dynamics-.75)), .04, .3)
    gesture = note.get('gesture')
    if gesture and gesture.get('onset_beta_shift', 0.) > 0.:
        beta = np.clip(beta*(1.+gesture['onset_beta_shift']*np.exp(-np.maximum(t, 0.)/.12)), .04, .3)
    if note['played']:
        speed *= bow_shape(t, note['duration'], note['phrase_end'])
        if gesture and gesture.get('swell_depth', 0.) != 0.:
            u = np.clip(t/max(note['duration'], 1e-3), 0., 1.)
            pk = float(np.clip(gesture.get('swell_peak', .5), .05, .95))
            u_w = np.where(u <= pk, .5*u/pk, .5+.5*(u-pk)/(1.-pk))
            dur_g = float(np.clip((note['duration']-.15)/.35, 0., 1.))
            speed *= 1.+dur_g*gesture['swell_depth']*(np.sin(np.pi*u_w)-.5)
        turn_f_mul = 1.
        if note['strokes']:
            sign, dip = _strokes(t, note['strokes'], note['change_dip'])
            speed *= sign*dip
            if gesture and gesture.get('turn_force_lift', 0.) > 0.:
                turn_f_mul = 1.-gesture['turn_force_lift']*(1.-dip)
        if not note['manual_force'] and not note['chop']:
            ratio_eff = note['ratio']
            if dynamics is not None and note.get('dynamics_force', 0.) != 0.:
                ratio_eff = ratio_eff*np.exp(note['dynamics_force']*(dynamics-.75))
            force = normal_force(ratio_eff, abs(speed), beta, note['impedance'])*turn_f_mul
            if note['style'] == 'surface':
                force *= .12
            elif note['style'] == 'crunch':
                force = np.minimum(1., force*3)
    attack_env = np.ones(j-i) if note['slur'] else np.minimum(1., t/note['attack'])
    bite_env = attack_env if note['bite'] is None else (np.ones(j-i) if note['slur'] else np.minimum(1., t/note['bite']))
    if gesture:
        if not note['slur'] and gesture.get('bite_overshoot', 0.) > 0.:
            bite_env = bite_env*(1.+gesture['bite_overshoot']*np.exp(-np.maximum(t, 0.)/.025))
        if note['slur'] and gesture.get('slur_ease', 0.) > 0.:
            bite_env = bite_env*(1.-gesture['slur_ease']*np.exp(-((np.maximum(t, 0.)/.022)**2)))
    release_env = np.ones(j-i) if note['continued'] else np.minimum(1., (note['duration']-t)/note['change'])
    env = attack_env*release_env
    # The bow leaves the string while still moving: weight comes off ahead
    # of speed, so a slowing bow doesn't grip and stop the string.
    rel_pow = float(gesture.get('release_lift_power', 3.)) if gesture else 3.
    lift = bite_env*release_env**rel_pow
    if note['chop']:
        env *= np.exp(-t/.018)
        lift = env
    return pitch, force*lift, speed*env, beta, np.zeros(j-i), (np.full(j-i, .75) if dynamics is None else dynamics)


def plan(rows, seconds, config, owners, player=True):
    """Check every note and settle its string, stroke and envelope, before any sample exists."""
    c = config
    P, table = config['player'], config['player']['table']
    n = round(seconds*48000)
    opens = c['strings']['open_midi']
    end = np.zeros(4)
    directions = np.ones(4)
    # One fiddle, one bow: strokes that start together share its direction.
    bow, stroke_start = 1., -1.
    assignment, notes = [], []
    rng = np.random.default_rng(c['engine']['seed'])
    ordered = sorted(rows, key=lambda r: r['time'])
    planned_end = np.zeros(4)
    planned_strings = []
    for row in ordered:
        b0 = float(row.get('bend', 0.0))
        if not math.isfinite(b0) or not -24.0 <= b0 <= 24.0:
            raise ValueError('bend must be finite and in -24..24 semitones')
        b_vals = [b0]
        b_init = b0
        for dt, control, value in row.get('controls', []):
            if control == 'bend':
                if not np.isfinite(dt+value) or not -24.0 <= value <= 24.0:
                    raise ValueError('invalid bend control')
                if dt == 0:
                    b_init = float(value)
                b_vals.append(float(value))
        p_start = row['pitch'] + b_init
        p_min = row['pitch'] + min(b_vals)
        p_max = row['pitch'] + max(b_vals)
        micro_or_bent = abs(row['pitch']-round(row['pitch'])) > 1e-6 or any(v != 0.0 for v in b_vals)
        slack = min(2.0, max(0.75, -min(b_vals))) if micro_or_bent else 0.0
        s = _assign_note_string(p_start, p_min, p_max, c, row.get('string'),
                                np.where(planned_end > row['time']+1e-6)[0], slack=slack)
        planned_strings.append(s)
        planned_end[s] = row['off']
    # Resolve actual slur/crossing membership and bow-change segments on one
    # shared bow timeline before planning individual notes.
    seg_end = np.zeros(4)
    meta = []
    for row, s in zip(ordered, planned_strings):
        style = row.get('bow_style', 'normal')
        played = bool(row.get('player', player)) and style != 'raw'
        pizz = bool(row.get('pizz', False))
        slur = not pizz and bool(row.get('slur', False)) and seg_end[s] > 0 and abs(seg_end[s]-row['time']) <= .015
        crossing = not pizz and bool(row.get('slur', False)) and not slur and any(
            k != s and seg_end[k] > 0 and abs(seg_end[k]-row['time']) <= .015 for k in range(4))
        stroke = float(row.get('stroke_seconds', P['stroke_seconds']))
        if stroke and not .3 <= stroke <= 20 or not 0 <= row.get('drive', 0) <= 1:
            raise ValueError('stroke_seconds 0 or .3..20; drive 0..1')
        if not pizz:
            seg_end[s] = row['off']
        meta.append((played and not pizz, slur, crossing, stroke))
    use_bow_timeline = any(bowed and stroke > 0 for bowed, _, _, stroke in meta)
    explicit_turns, global_turns = [], []
    if use_bow_timeline:
        onsets = []
        for row, (bowed, slur, crossing, _) in zip(ordered, meta):
            if bowed and not slur and not crossing:
                if not onsets or row['time']-onsets[-1] > .015:
                    onsets.append(row['time'])
        for idx_o, t0 in enumerate(onsets):
            if idx_o > 0:
                explicit_turns.append(t0)
                global_turns.append(t0)
            t_next = onsets[idx_o+1] if idx_o+1 < len(onsets) else None
            turning_rows = [(r, st) for r, (bowed, _, _, st) in zip(ordered, meta)
                            if bowed and st > 0 and r['off'] > t0+1e-6 and (t_next is None or r['time'] < t_next-1e-6)]
            if not turning_rows:
                continue
            max_off = max(r['off'] for r, _ in turning_rows)
            span_end = min(max_off, t_next) if t_next is not None else max_off
            stroke_len = next((st for r, st in turning_rows if abs(r['time']-t0) <= .015), turning_rows[0][1])
            if stroke_len > 0 and span_end-t0 > stroke_len*.3:
                count = max(64, int(2*max(1., span_end-t0)/stroke_len)+16)
                lengths = np.random.default_rng([c['engine']['seed'], 7919, round(t0*48000)]).lognormal(0, .15, count)*stroke_len
                global_turns.extend(float(t0+x) for x in np.cumsum(lengths) if t0+x < span_end-.3*stroke_len)
        global_turns.sort()
    def bow_dir_at(t):
        return -1. if sum(turn <= t+1e-6 for turn in global_turns) % 2 == 0 else 1.
    slur_starts = [(row['time'], s) for row, s in zip(ordered, planned_strings) if row.get('slur', False)]
    following = [None]*len(ordered)
    next_on_string = {}
    for j in range(len(ordered)-1, -1, -1):
        s = planned_strings[j]
        following[j] = next_on_string.get(s)
        next_on_string[s] = ordered[j]
    for row_index, row in enumerate(ordered):
        allowed = {'time', 'off', 'pitch', 'velocity', 'owner', 'string', 'slur', 'force', 'speed', 'position', 'vibrato', 'vibrato_delay', 'vibrato_rate', 'slide', 'slide_seconds', 'chop', 'controls', 'player', 'bow_style', 'phrase_end', 'grit',
                   'pizz', 'dynamics', 'stroke_seconds', 'drive', 'bend'}
        if set(row)-allowed:
            raise ValueError(f'unknown fiddle note keys: {set(row)-allowed}')
        if any(not np.isfinite(row[k]) for k in ('time', 'off', 'pitch', 'velocity')) or not 0 <= row['time'] < row['off'] <= seconds or not 1 <= row['velocity'] <= 127:
            raise ValueError('invalid note duration/pitch/velocity')
        owner = row.get('owner', 0)
        if type(owner) is not int or not 0 <= owner < owners:
            raise ValueError('invalid owner')
        s = planned_strings[row_index]
        on, off = round(row['time']*48000), round(row['off']*48000)
        if off-on < 1:
            raise ValueError('note shorter than one sample')
        pizz = bool(row.get('pizz', False))
        slur = not pizz and bool(row.get('slur', False)) and end[s] > 0 and abs(end[s]-row['time']) <= .015
        # A slur onto another string: the same stroke rolls across, no bow change.
        crossing = not pizz and bool(row.get('slur', False)) and not slur and any(
            k != s and end[k] > 0 and abs(end[k]-row['time']) <= .015 for k in range(4))
        # A connected bow change: the previous stroke on this string ends as this begins.
        joined = not pizz and not slur and not crossing and end[s] > 0 and abs(end[s]-row['time']) <= .015
        if use_bow_timeline:
            directions[s] = bow_dir_at(row['time'])
        elif crossing:
            directions[s] = bow
        elif not slur:
            if abs(stroke_start-row['time']) > .015:
                bow, stroke_start = -bow, row['time']
            directions[s] = bow
        if not pizz:
            end[s] = row['off']
        bend0 = float(row.get('bend', 0.0))
        if not math.isfinite(bend0) or not -24.0 <= bend0 <= 24.0:
            raise ValueError('bend must be finite and in -24..24 semitones')
        bend_init = bend0
        bend_vals = [bend0]
        for dt, control, value in row.get('controls', []):
            if control == 'bend':
                if dt == 0:
                    bend_init = float(value)
                bend_vals.append(float(value))
        pitch_start = row['pitch'] + bend_init
        has_bend = any(v != 0.0 for v in bend_vals)
        slack = min(2.0, max(0.75, -min(bend_vals))) if (abs(row['pitch']-round(row['pitch'])) > 1e-6 or has_bend) else 0.0
        assignment.append({'time': row['time'], 'pitch': pitch_start, 'string': s+1, 'owner': owner, 'slur': slur, 'crossing': crossing})
        style = row.get('bow_style', 'normal')
        if style not in ('normal', 'surface', 'crunch', 'raw'):
            raise ValueError('bow_style must be normal, surface, crunch or raw')
        played = bool(row.get('player', player)) and style != 'raw'
        gest = c.get('gesture') or {}
        g_vib_cents = float(gest.get('vibrato_cents', P['vibrato_cents']))
        g_vib_delay = float(gest.get('vibrato_delay_s', P['vibrato_delay']))
        g_vib_ramp = float(gest.get('vibrato_ramp_s', P['vibrato_ramp']))
        g_vib_rate = float(gest.get('vibrato_rate', P['vibrato_rate']))
        g_dyn_force = float(gest.get('dynamics_force', P['dynamics_force']))
        vibrato = float(row.get('vibrato', g_vib_cents if played and not pizz and (off-on > round(P['vibrato_after']*48000) or 'vibrato_cents' in gest) else 0))
        vibrato_delay = float(row.get('vibrato_delay', g_vib_delay))
        vibrato_rate = float(row.get('vibrato_rate', g_vib_rate))
        if not 0 <= vibrato_delay <= 2 or not 4 <= vibrato_rate <= 8:
            raise ValueError('vibrato delay 0..2 seconds and rate 4..8 Hz')
        slide = float(row.get('slide', 0))
        slide_s = float(row.get('slide_seconds', .12))
        if not 0 <= vibrato <= 35 or not -3 <= slide <= 3 or not .01 <= slide_s <= 1:
            raise ValueError('vibrato 0..35 cents; slide -3..3 semitones, 0.01..1 seconds')
        if pitch_start+slide < opens[s]-slack:
            raise ValueError('slide starts below open string')
        if abs(pitch_start-opens[s]) < .01 and not has_bend:
            vibrato = 0.
        # The player hears the bow's flattening and places the finger (or
        # tunes the peg) to correct it.
        base = row['pitch']+(fiddle_player.intonation(table, pitch_start) if played and not pizz else 0.)
        f = row.get('force', c['bow']['force']*max(.12, c['strings']['impedance'][s])/.12)
        v = row.get('speed', c['bow']['speed'])
        grit = float(row.get('grit', .25))
        if not 0 <= grit <= 1:
            raise ValueError('grit 0..1')
        noise_scale, position_scale = grit_controls(grit)
        pos = row.get('position', P['pluck_position'] if pizz else c['bow']['position']*(position_scale if played else 1.))
        if not np.isfinite(f+v+pos) or not .002 <= f <= 1 or not .01 <= v <= .5 or not .04 <= pos <= .3:
            raise ValueError('bow force .002..1 N, speed .01..0.5 m/s, position .04..0.3')
        events = []
        for dt, control, value in row.get('controls', []):
            if not np.isfinite(dt+value) or not 0 <= dt <= row['off']-row['time']:
                raise ValueError('invalid control time')
            if not (control == 'force' and .002 <= value <= 1 or control == 'speed' and .01 <= value <= .5
                    or control == 'position' and .04 <= value <= .3 or control in ('dynamics', 'drive') and 0 <= value <= 1
                    or control == 'bend' and -24 <= value <= 24):
                raise ValueError('invalid continuous bow control')
            events.append((min(off, on+round(dt*48000)), control, value))
        manual_force = 'force' in row or any(control == 'force' for _, control, _ in events)
        chop = bool(row.get('chop', False))
        dynamics = row.get('dynamics')
        if dynamics is not None and not 0 <= dynamics <= 1:
            raise ValueError('dynamics 0..1')
        assignment[-1].update(off=row['off'], adaptive=played and style == 'normal' and not manual_force and not chop and not pizz)
        next_row = following[row_index]
        phrase_end = bool(row.get('phrase_end', next_row is None or next_row['time'] > row['off']+.25))
        continued = bool(next_row and next_row.get('slur', False) and abs(next_row['time']-row['off']) <= .015)
        handed = bool(next_row and not continued and abs(next_row['time']-row['off']) <= .015)
        rolled = not continued and any(k != s and abs(t0-row['off']) <= .015 for t0, k in slur_starts)
        strokes = []
        if use_bow_timeline and played and not pizz:
            source_turns = global_turns if meta[row_index][3] > 0 else explicit_turns
            strokes = [turn-row['time'] for turn in source_turns if row['time']+1e-6 < turn < row['off']-1e-6]
        start_direction = directions[s]
        # The player changes bow quickly between connected strokes, rather
        # than lifting and setting down again as at a phrase start.
        connected_in, connected_out = played and joined, played and handed
        # Rolling across strings within a stroke takes about 8 ms each way.
        attack = .008 if crossing else .015 if connected_in else max(c['bow']['attack_seconds'], .035) if played else c['bow']['attack_seconds']
        bite = c['bow'].get('bite_seconds')
        if bite is not None:
            bite = .008 if crossing else min(bite, attack)
        change = .008 if rolled else .010 if connected_out else max(c['bow']['change_seconds'], .025) if played else c['bow']['change_seconds']
        note = dict(string=s, on=on, off=off, duration=row['off']-row['time'], pitch=row['pitch'], base=base, bend=bend0,
                    slide=slide, slide_seconds=slide_s, vibrato=vibrato, vibrato_delay=vibrato_delay,
                    vibrato_rate=vibrato_rate, phase=rng.uniform(-.1, .1), force=f, speed=v, position=pos,
                    direction=start_direction, controls=events, played=played, style=style,
                    manual_force=manual_force, chop=chop, phrase_end=phrase_end, slur=slur,
                    continued=continued, attack=attack, bite=bite, change=change, impedance=c['strings']['impedance'][s],
                    ratio=fiddle_player.force_ratio(table, pitch_start), vibrato_ramp=g_vib_ramp, pizz=pizz,
                    pluck_seconds=P['pluck_seconds'], pluck_release_ratio=P['pluck_release_ratio'],
                    pluck_lowpass_hz=P['pluck_lowpass_hz'], pluck_force=P['pluck_force'], dynamics=dynamics,
                    dynamics_speed=P['dynamics_speed'], dynamics_position=P['dynamics_position'],
                    dynamics_force=g_dyn_force, gesture=c.get('gesture'),
                    strokes=strokes, change_dip=P['change_dip'], drive=row.get('drive'))
        pitch_end, force_end, speed_end, _, _, _ = _curves(note, off-1, off)
        # Finger release restores the open pitch after a stopped-note tail.
        # Damping is roundtrip-scaled, not a per-sample envelope on the output.
        release = max(.24, c['strings']['release_seconds']) if played else c['strings']['release_seconds']
        ring = .055 if played else 0.
        # The scored pitch, not the intonation-corrected one, says whether a finger is down.
        stopped = abs(pitch_start-opens[s]) > .01 or has_bend
        note.update(pitch_end=pitch_end[0], force_end=force_end[0], speed_end=speed_end[0],
                    gap_end=min(n, round(next_row['time']*48000)) if continued else off,
                    ring_end=off+round(ring*48000), tail=min(n, off+round((ring+release)*48000)),
                    damping=np.exp(-math.log(1000)/(release*(440*2**((pitch_end[0]-69)/12)))) if stopped else 1.,
                    owner=owner, intensity=(row['velocity']/90)**1.2, grain=noise_scale,
                    sway=noise_scale*(fiddle_player.steadiness(table, pitch_start) if played else 1.))
        notes.append(note)
    return notes, assignment


def _fill(notes, a, b, c):
    """Unsmoothed control signals of the four strings over samples [a, b)."""
    m = b-a
    p = np.repeat(np.asarray(c['strings']['open_midi'], float)[:, None], m, axis=1)
    force, speed, excite = np.zeros((4, m)), np.zeros((4, m)), np.zeros((4, m))
    beta = np.full((4, m), c['bow']['position'])
    damping = np.ones((4, m))
    attribution = np.zeros((4, m), dtype=np.int32)
    intensity, grain, sway = np.ones((4, m)), np.ones((4, m)), np.ones((4, m))
    dyn_lane = np.full((4, m), .75)

    def put(x, s, i, j, value):
        i, j = max(i, a), min(j, b)
        if i < j:
            x[s, i-a:j-a] = value
    # Later notes on a string overwrite what earlier ones left behind.
    for note in notes:
        if note['on'] >= b:
            break
        s, on, off = note['string'], note['on'], note['off']
        i, j = max(on, a), min(off, b)
        put(beta, s, on, b, note['position'])
        if i < j:
            p[s, i-a:j-a], force[s, i-a:j-a], speed[s, i-a:j-a], beta[s, i-a:j-a], excite[s, i-a:j-a], dyn_lane[s, i-a:j-a] = _curves(note, i, j)
        put(p, s, off, b, note['pitch_end'])
        # A slur onto the next note holds the bow through the gap.
        put(force, s, off, note['gap_end'], note['force_end'])
        put(speed, s, off, note['gap_end'], note['speed_end'])
        put(damping, s, on, note['ring_end'], 1.)
        put(damping, s, note['ring_end'], note['tail'], note['damping'])
        put(p, s, note['tail'], b, c['strings']['open_midi'][s])
        put(attribution, s, on, b, note['owner'])
        put(intensity, s, on, b, note['intensity'])
        put(grain, s, on, b, note['grain'])
        put(sway, s, on, b, note['sway'])
        if note['pizz']:
            put(dyn_lane, s, on, b, -1.)
    return p, force, speed, beta, damping, attribution, intensity, grain, sway, excite, dyn_lane


def _drive(notes, a, b, default):
    """The pickup's volume knob over samples [a, b): a note's `drive` from its
    onset, its drive controls from theirs, the latest anywhere winning."""
    events = sorted([(note['on'], note['drive']) for note in notes if note['drive'] is not None]
                    + [(t, value) for note in notes for t, control, value in note['controls'] if control == 'drive'])
    drive = np.full(b-a, float(default))
    for t, value in events:
        drive[max(0, min(t, b)-a):] = value
    return drive


class _Controls:
    """The strings' control signals block by block, carrying every filter and
    noise state across block edges.

    The rosin grain (seeded per string, present only while the bow moves)
    jitters the friction. The arm sway is band-limited noise (`wobble_hz`)
    that moves bow speed by a relative deviation `speed_wobble`, with the
    pressure following it as an arm does, so the Helmholtz motion's amplitude
    breathes; `pressure_wobble` adds independent pressure variation. Both
    scale per note by the grit's grain and by how much room the note's
    corridor leaves. A player's `drift` wanders the contact point and the
    pressure and speed slowly (`drift_hz`), so a held tone's level and colour move. A player who
    `dig`s in bows harder and grainier as the pickup's drive goes up.
    """

    def __init__(self, notes, config, noise=True):
        self.notes, self.c, self.noise = notes, config, noise
        self.state = {k: np.zeros((4, 1)) for k in ('intensity', 'force', 'speed')}
        if noise:
            seed, b = config['engine']['seed'], config['bow']
            self.grain = [_Noise([seed, 911, s], float(b['roughness_hz']), 'lowpass') for s in range(4)]
            self.sway = [[_Noise([seed, 1213, k, s], tuple(b['wobble_hz']), 'bandpass') for s in range(4)] for k in (0, 1)]
            if config['player']['drift']:
                self.drift = [[_Noise([seed, 1409, k, s], tuple(config['player']['drift_hz']), 'bandpass') for s in range(4)] for k in (0, 1, 2)]

    def __call__(self, a, b):
        p, force, speed, beta, damping, attribution, intensity, grain, sway, excite, dyn_lane = _fill(self.notes, a, b, self.c)
        smooth = math.exp(-1/240)
        intensity, self.state['intensity'] = lfilter([1-smooth], [1, -smooth], intensity, axis=-1, zi=self.state['intensity'])
        # Slew continuous controls to keep CC boundaries from injecting impulses.
        pole = math.exp(-1/(.002*48000))
        force, self.state['force'] = lfilter([1-pole], [1, -pole], force, axis=-1, zi=self.state['force'])
        speed, self.state['speed'] = lfilter([1-pole], [1, -pole], speed, axis=-1, zi=self.state['speed'])
        rough = np.zeros_like(force)
        if self.noise:
            bow = self.c['bow']
            arm, hand = np.ones_like(force), np.ones_like(force)
            for s in range(4):
                moving = (force[s] > 1e-5) & (abs(speed[s]) > 1e-4)
                rough[s] = np.clip(bow['roughness']*grain[s]*self.grain[s](b-a), -.5, .5)*moving
                arm[s] = 1+np.clip(bow['speed_wobble']*np.sqrt(sway[s])*self.sway[0][s](b-a), -.5, .5)
                hand[s] = 1+np.clip(bow['pressure_wobble']*np.sqrt(sway[s])*self.sway[1][s](b-a), -.5, .5)
            force, speed = force*arm*hand, speed*arm
            dig = self.c['player']['dig']
            if dig:
                drive = _drive(self.notes, a, b, self.c['pickup']['drive'])
                force *= np.exp(dig*(drive-.5))
                rough = np.clip(rough*(1+dig*drive), -.8, .8)
            drift = self.c['player']['drift']
            if drift:
                for s in range(4):
                    beta[s] = np.clip(beta[s]*np.exp(drift*self.drift[0][s](b-a)), .04, .3)
                    force[s] *= np.exp(drift*self.drift[1][s](b-a))
                    speed[s] *= np.exp(drift*self.drift[2][s](b-a))
        return dict(pitch=p, force=force, speed=speed, beta=beta, damping=damping, roughness=rough,
                    attribution=attribution, intensity=intensity, excite=excite, dynamics=dyn_lane)


def controls(rows, seconds, config, owners, player=True):
    """The four strings' smoothed control signals over a whole render, without bow noise."""
    notes, assignment = plan(rows, seconds, config, owners, player)
    k = _Controls(notes, config, noise=False)(0, round(seconds*48000))
    return (*(k[name] for name in ('pitch', 'force', 'speed', 'beta', 'damping', 'attribution', 'intensity')), assignment)


class _Queue:
    """Samples waiting along the last axis."""

    def __init__(self, shape, dtype=float):
        self.data = np.zeros(tuple(shape)+(0,), dtype)

    def put(self, x):
        self.data = np.concatenate([self.data, x], axis=-1)

    def take(self, k):
        x, self.data = self.data[..., :k], self.data[..., k:]
        return x

    def __len__(self):
        return self.data.shape[-1]


class _Decimator:
    """`resample_poly(x, 1, OVERSAMPLE)` as a stream: the same centred Kaiser FIR."""

    def __init__(self, rows):
        self.delay = 10*OVERSAMPLE
        self.h = firwin(2*self.delay+1, 1/OVERSAMPLE, window=('kaiser', 5.))
        self.state = np.zeros((rows, len(self.h)-1))
        self.count = 0

    def __call__(self, x):
        y, self.state = lfilter(self.h, 1, x, axis=-1, zi=self.state)
        # Output k is filter sample OVERSAMPLE*k+delay.
        first = max(0, self.delay-self.count)
        first += (self.delay-self.count-first) % OVERSAMPLE
        self.count += x.shape[-1]
        return y[:, first::OVERSAMPLE]

    def flush(self):
        return self(np.zeros((self.state.shape[0], self.delay)))


class _Pickup:
    """A magnetic pickup under steel strings, as a stream: each string's
    velocity at `position` (a fraction of its open length from the bridge),
    the bridge wave less its reflection, through the coil's resonance."""

    def __init__(self, config):
        k = config['pickup']
        self.delay = np.array([k['position']*48000/(440*2**((m-69)/12)) for m in config['strings']['open_midi']])
        self.history = np.zeros((4, int(self.delay.max())+2))
        w = 2*math.pi*k['resonance_hz']/48000
        alpha = math.sin(w)/(2*k['resonance_q'])
        self.b = np.array([(1-math.cos(w))/2, 1-math.cos(w), (1-math.cos(w))/2])/(1+alpha)
        self.a = np.array([1+alpha, -2*math.cos(w), 1-alpha])/(1+alpha)
        self.state = np.zeros((4, 2))

    def __call__(self, signal):
        x = np.concatenate([self.history, signal], axis=1)
        h, n = self.history.shape[1], signal.shape[1]
        y = np.empty_like(signal)
        for s in range(4):
            where = np.arange(h, h+n)-self.delay[s]
            y[s] = signal[s]-np.interp(where, np.arange(h+n), x[s])
        self.history = x[:, -h:]
        y, self.state = lfilter(self.b, self.a, y, axis=-1, zi=self.state)
        return y


def amplify(mono, notes, config):
    """Each owner's pickup signal through the amplifier and loudspeaker.

    The pickup's volume knob, `drive` 0..1 (a note's `drive` or its drive
    controls, the latest anywhere winning), sets the level into the valves
    across `drive_db`; half of that gain is taken back after the speaker, so
    turning it up mostly adds grit. Turned down, it also darkens the pickup
    towards `dark_hz`.
    """
    from soundbench.scripts.models.amplifier import amplify as valve_amp
    k = config['pickup']
    pole = math.exp(-1/(.03*48000))
    drive = _drive(notes, 0, mono.shape[-1], k['drive'])
    drive = lfilter([1-pole], [1, -pole], drive, zi=[drive[0]*pole])[0]
    # A passive volume knob turned down also loses treble to the cable.
    dark = math.exp(-2*math.pi*k['dark_hz']/48000)
    mono = drive*mono+(1-drive)*lfilter([1-dark], [1, -dark], mono, axis=-1)
    gain = 10**((k['drive_db'][0]+(k['drive_db'][1]-k['drive_db'][0])*drive)/20)
    return valve_amp(mono, config['amplifier'], input_gain=gain)/np.sqrt(gain)


HELMHOLTZ_FACTORS = (.6, .75, .88, 1., 1.15, 1.33, 1.6)
BLOCK_SECONDS = 2.


PREVIEW_SECONDS = 2.


def _spans(assignment, total, adaptive, piece):
    """Kernel pieces at the junction rate.

    Note boundaries cut the timeline into spans. Where the span holds
    adaptive notes, its first piece is the player's preview window, the
    first PREVIEW_SECONDS (or the whole span when shorter), so a held drone
    costs no more memory than a short note; every other piece is at most
    `piece` long. Each piece carries the span's adaptive notes, whether it
    is the preview, and the span's end.
    """
    boundaries = sorted({0, total, *(min(total, round(r[k]*RATE)) for r in assignment for k in ('time', 'off'))})
    rows = [(round(r['time']*RATE), round(r['off']*RATE), r) for r in assignment if r['adaptive']] if adaptive else []
    for on, off in zip(boundaries[:-1], boundaries[1:]):
        active = [r for a, b, r in rows if a <= on < b] if off-on >= .1*RATE else []
        start = on
        if active:
            start = min(off, on+round(PREVIEW_SECONDS*RATE))
            yield on, start, active, True, off
        for begin in range(start, off, piece):
            yield begin, min(off, begin+piece), active, False, off


def _choose_force(x, force, active, parameters, state, decisions, on, off, pool=None):
    """Choose force with the actual string history, using deterministic lookahead.

    The preview forks mechanical state, not audio: only the chosen bow force
    enters the committed waveguide evolution. Explicit force controls bypass it.
    It runs over the span's preview window and returns each string's factor
    for the whole span.
    """
    n = force.shape[1]
    factors = []

    def attempt(s, factor):
        trial = force.copy()
        trial[s] = np.clip(trial[s]*factor, 0, 1)
        return trial, _kernel(x[0], trial, x[2], x[3], x[4], x[5], x[6], *parameters, state)[1]

    own_pool = pool is None
    if own_pool:
        pool = ThreadPoolExecutor(os.cpu_count())
    try:
        for row in active:
            s = row['string']-1
            best, candidates = None, []
            attempts = list(pool.map(lambda factor: attempt(s, factor), HELMHOLTZ_FACTORS))
            for factor, (trial, adhered) in zip(HELMHOLTZ_FACTORS, attempts):
                # Check the bow contact mid-note and at its end, after the entry.
                checks = [helmholtz(adhered[s, round(a*n):round(b*n)], x[0][s, round(a*n):round(b*n)], RATE)
                          for a, b in ((.3, .6), (.65, .94))]
                # Prefer the calibrated centre of the Helmholtz corridor.
                score = helmholtz_score(checks)-.5*abs(math.log(factor))
                candidates.append(dict(factor=factor, score=score, checks=checks))
                if best is None or score > best[0]:
                    best = score, trial, factor
            force = best[1]
            factors.append((s, best[2]))
            decisions.append(dict(time=on/RATE, off=off/RATE, string=s+1, pitch=row['pitch'], factor=best[2], candidates=candidates))
    finally:
        if own_pool:
            pool.shutdown(wait=True)
    return factors


def render(rows, seconds, owners=1, config=None, diagnostics=False, player=True, noise=True, feedback=True,
           trace=None, channels=2, block_seconds=BLOCK_SECONDS):
    """Render note rows to per-owner audio, (owners, samples, channels).

    The strings run in blocks of `block_seconds`, carrying every control,
    noise, waveguide and filter state across, so memory stays bounded at any
    length and the audio doesn't depend on the block size. With
    `diagnostics` it also returns the string assignment and the player's
    decisions; `trace` (on with diagnostics unless set) adds the per-sample
    bridge, stick, force, speed, pitch and roughness. `channels=1` returns
    (owners, samples), one channel of the two.
    """
    c = copy.deepcopy(config or load_config())
    if not math.isfinite(seconds) or seconds <= 0 or type(owners) is not int or owners < 1 or channels not in (1, 2):
        raise ValueError('invalid duration, owners or channels')
    trace = diagnostics if trace is None else trace
    notes, assignment = plan(rows, seconds, c, owners, player)
    n = round(seconds*48000)
    block = max(1, round(block_seconds*48000))
    source = _Controls(notes, c, noise)
    bank, phase, low = _loss(json.dumps(c['strings'], sort_keys=True))
    # Friction coefficients are kernel arguments, not synthesis-layer gains.
    parameters = (bank, phase, low, np.array(c['strings']['impedance']), c['strings']['dispersion'], c['strings']['coupling'],
                  c['bow']['mu_static'], c['bow']['mu_dynamic'], c['bow']['stribeck_velocity'], c['bow'].get('friction', 'gaussian') == 'hyperbolic', float(RATE))
    inputs = _Queue((7, 4))
    weights, places, bridge, dyn_q = _Queue((4,)), _Queue((4,), np.int32), _Queue((4,)), _Queue((4,))
    decimate, radiate = _Decimator(4), (_Pickup(c) if 'pickup' in c else _Body(c, (4, 1)))
    ribbon_hz = float(c['bow'].get('ribbon_hz', 0.0))
    ribbon_dyn = float(c['bow'].get('ribbon_dynamics', 0.0))
    ribbon_state = np.zeros(4)
    mono = np.zeros((owners, n))
    traced = {k: [] for k in ('bridge', 'stick', 'force', 'speed', 'pitch', 'roughness')}
    produced = done = 0
    peak = 0.
    state = None
    decisions = []

    def emit(final=False):
        nonlocal done, peak, ribbon_state
        if len(bridge) < block and not (final and len(bridge)):
            return
        raw = bridge.take(len(bridge))
        k = raw.shape[1]
        dyn_k = dyn_q.take(k)
        if ribbon_hz > 0.0:
            # Amplitude-bounded post-bridge bow-ribbon corner rounding; bypassed on pizzicato (dyn < 0).
            fc = np.clip(ribbon_hz * np.exp(ribbon_dyn * (np.maximum(dyn_k, 0.0) - .75)), 350.0, 20000.0)
            poles = np.where(dyn_k >= 0.0, np.exp(-2.0 * math.pi * fc / 48000.0), 0.0)
            raw, ribbon_state = _ribbon_smooth(raw, poles, ribbon_state)
        if trace:
            traced['bridge'].append(raw)
        tones = radiate(raw*weights.take(k))
        attribution = places.take(k)
        for owner in range(owners):
            mono[owner, done:done+k] = np.sum(tones*(attribution == owner), axis=0)*c['engine']['output_gain']
        peak = np.maximum(peak, np.max(np.abs(mono[:, done:done+k]), initial=0))
        done += k

    factors = []
    use_preview = bool(player and feedback and c['player']['preview'])
    preview_pool = ThreadPoolExecutor(os.cpu_count()) if use_preview else None
    try:
        for on, off, active, first, end in _spans(assignment, n*OVERSAMPLE, use_preview, block*OVERSAMPLE):
            while on+len(inputs) < off:
                k = source(produced, min(n, produced+block))
                # Controls are smooth at 48 kHz; hold them for the oversampled junction.
                # Per-sample finger damping is re-rooted to keep its decay per second.
                held = np.repeat(np.stack([k[name] for name in ('pitch', 'force', 'speed', 'beta', 'damping', 'roughness', 'excite')]), OVERSAMPLE, axis=2)
                held[4] **= 1/OVERSAMPLE
                inputs.put(held)
                weights.put(k['intensity'])
                places.put(k['attribution'])
                dyn_q.put(k['dynamics'])
                if trace:
                    for name in ('speed', 'pitch', 'roughness'):
                        traced[name].append(k[name])
                produced = min(n, produced+block)
            x = inputs.take(off-on)
            if active and first:
                factors = _choose_force(x, x[1].copy(), active, parameters, state, decisions, on, end, pool=preview_pool)
            force = x[1]
            if active:
                force = force.copy()
                for s, factor in factors:
                    force[s] = np.clip(force[s]*factor, 0, 1)
            # This is the only committed mechanical state, including all passive
            # strings and the adhesion history at slurred finger changes.
            result, adhered, state = _kernel(x[0], force, x[2], x[3], x[4], x[5], x[6], *parameters, state)
            if trace:
                traced['stick'].append(adhered)
                traced['force'].append(force)
            bridge.put(decimate(result))
            emit()
    finally:
        if preview_pool is not None:
            preview_pool.shutdown(wait=True)
    if n:
        bridge.put(decimate.flush()[:, :n-done-len(bridge)])
        emit(final=True)
    mono /= math.sqrt(2)
    if 'pickup' in c:
        mono = amplify(mono, notes, c)
        peak = np.max(np.abs(mono), initial=0)*math.sqrt(2)
    # The limit is on the written channel. np.maximum carries a NaN through,
    # and a NaN peak fails the comparison.
    if not peak/math.sqrt(2) < .98:
        raise ValueError('nonfinite or clipping output: reduce preset output_gain')
    audio = mono if channels == 1 else np.repeat(mono[:, :, None], 2, axis=2)
    if not diagnostics:
        return audio
    details = {'assignment': assignment, 'player_decisions': decisions}
    if trace:
        joined = {k: np.concatenate(v, axis=1) if v else np.zeros((4, 0)) for k, v in traced.items()}
        joined['stick'] = joined['stick'][:, ::OVERSAMPLE].astype(np.uint8)
        joined['force'] = joined['force'][:, ::OVERSAMPLE]
        details.update(joined)
    return audio, details
