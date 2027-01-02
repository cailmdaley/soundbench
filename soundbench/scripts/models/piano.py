"""Sample-free piano: passive bridge-coupled unisons and fitted body radiation.

A normalized complex bridge admittance couples stiff-string rotating-wave
states reciprocally. Exact eigenmodes carry prompt sound and aftersound.
Filtered stochastic residual radiation and a fitted low body mode reproduce
non-partial energy and key-bottom knock; no sampled waveforms are loaded.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import threading

import numpy as np
from numba import njit
from scipy.fft import irfft as _irfft, next_fast_len as _next_fast_len, rfft as _rfft
from scipy.signal import butter, sosfilt, sosfreqz
from .piano_bridge import coupled_poles, weight_initial_excitation
from soundbench.scripts.paths import data_path, preset_path, read_preset

CONFIG = preset_path('piano')


def load_config(path=CONFIG):
    cfg = read_preset(path)
    e = cfg['engine']
    # Model data: an absolute path, or a file in the piano's data folder.
    data = {k: Path(v) if Path(v).is_absolute() else data_path('piano', v) for k, v in e.items() if k.endswith('_data')}
    cfg['data'] = read_data(str(data['modal_data']))
    cfg['release_data'] = json.loads(data['release_data'].read_text())['profiles']
    for name in ('coupled', 'body'):
        if name+'_data' in e:
            cfg[name] = read_auxiliary(str(data[name+'_data']))
    if e['sample_rate'] != 48000 or not 0 < e['output_gain'] <= 4:
        raise ValueError('piano requires 48 kHz and a positive bounded gain')
    if not 0 < cfg['damper']['release_s'] <= 2 or not 0 < e['max_note_seconds'] <= 60:
        raise ValueError('invalid piano release or maximum note lifetime')
    for key, low, high in [('gain', 0, 2), ('noise_gain', 0, 2), ('decay_scale', .25, 6)]:
        value = cfg.get('body_settings', {}).get(key, 1)
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError('invalid body adjustment')
    validate_adjustments(cfg.get('adjustments', {}))
    return cfg


def validate_adjustments(a):
    """Bound optional recording-fit adjustments without altering source data."""
    bounds = {'tuning_cents': (-50, 50), 'inharmonicity_scale': (.25, 4),
              'detune_scale': (.25, 4), 'brightness_db_octave': (-6, 6),
              'velocity_brightness': (-3, 3), 'attack_gain': (0, 2)}
    allowed = set(bounds) | {'pitch_cents', 'pitch_detune_cents', 'pitch_string_weights', 'frequency_anchor', 'partial_gain_db', 'prompt_rate_scale', 'late_rate_scale'}
    if set(a) - allowed:
        raise ValueError('unknown piano adjustment')
    for key, (low, high) in bounds.items():
        if key in a and (not np.isfinite(a[key]) or not low <= a[key] <= high):
            raise ValueError(f'invalid piano adjustment: {key}')
    for key in ('prompt_rate_scale', 'late_rate_scale'):
        values = np.asarray(a.get(key, [1, 1, 1]), float)
        if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any((values < .25) | (values > 6)):
            raise ValueError(f'invalid piano adjustment: {key}')
    if a.get('frequency_anchor', 'slow') not in ('slow', 'dominant'):
        raise ValueError('invalid coupled frequency anchor')
    gains = np.asarray(a.get('partial_gain_db', [0]), float)
    if gains.ndim != 1 or not 1 <= len(gains) <= 96 or not np.all(np.isfinite(gains)) or np.any(abs(gains)>24):
        raise ValueError('invalid partial excitation gains')
    for pitch, weights in a.get('pitch_string_weights', {}).items():
        count = 1 if int(pitch)<31 else 2 if int(pitch)<43 else 3
        weights = np.asarray(weights, float)
        if not 21 <= int(pitch) <= 108 or weights.shape != (count,) or not np.all(np.isfinite(weights)) or np.any((weights<0) | (weights>4)) or not np.any(weights>0):
            raise ValueError('invalid per-string excitation weights')
    for pitch, cents in a.get('pitch_cents', {}).items():
        if not 21 <= int(pitch) <= 108 or not np.isfinite(cents) or abs(cents) > 50:
            raise ValueError('invalid per-pitch tuning')
    for pitch, cents in a.get('pitch_detune_cents', {}).items():
        if not 21 <= int(pitch) <= 108 or not np.isfinite(cents) or not .05 <= cents <= 12:
            raise ValueError('invalid per-pitch unison spacing')


def rate_adjustment(frequencies, config, kind):
    values = config.get('adjustments', {}).get(kind + '_rate_scale', [1, 1, 1])
    return np.exp(np.interp(np.log(np.maximum(frequencies, 1)), np.log([250, 1500, 6000]), np.log(values)))


def brightness_adjustment(frequencies, velocity, config):
    a = config.get('adjustments', {})
    tilt = a.get('brightness_db_octave', 0) + a.get('velocity_brightness', 0) * (velocity - 64) / 63
    gains = np.asarray(a.get('partial_gain_db', []), float)
    ordinal = np.zeros(len(frequencies)); ordinal[:min(len(gains), len(ordinal))] = gains[:len(ordinal)]
    return 10 ** ((np.clip(np.log2(np.maximum(frequencies, 50) / 1500), -5, 4) * tilt + ordinal) / 20)


@lru_cache(maxsize=8)
def read_data(path):
    d = json.loads(Path(path).read_text())
    if d['schema'] != 1:
        raise ValueError('unknown piano modal schema')
    for p in d['profiles']:
        for k in ('slow_amp', 'fast_amp', 'attack_amp', 'slow_rate', 'fast_rate', 'stereo'):
            p[k] = np.asarray(p[k], dtype=float)
            if not np.all(np.isfinite(p[k])) or np.any(p[k] < 0):
                raise ValueError('invalid modal coefficients')
    d['_pitches'] = np.array([p['pitch'] for p in d['profiles']], dtype=float)
    d['_velocities'] = np.array(d['velocities'], dtype=float)
    return d


@lru_cache(maxsize=8)
def read_auxiliary(path):
    data=json.loads(Path(path).read_text())
    if data['schema']!=1:
        raise ValueError('invalid piano auxiliary schema')
    for p in data['profiles']:
        for k, v in list(p.items()):
            if isinstance(v, list):
                p[k] = np.asarray(v, dtype=float)
    if 'times' in data:
        data['_times'] = np.asarray(data['times'], dtype=float)
    data['_pitches'] = np.array([p['pitch'] for p in data['profiles']], dtype=float)
    data['_velocities'] = np.array(data['velocities'], dtype=float)
    return data


def interpolate(data, key, pitch, velocity, logarithmic=True):
    profiles=data['profiles']
    pitches=data.get('_pitches')
    if pitches is None or len(pitches)!=len(profiles):
        pitches=np.array([p['pitch'] for p in profiles],dtype=float)
    hi=int(np.clip(np.searchsorted(pitches,pitch),1,len(pitches)-1)); lo=hi-1
    u=float(np.clip((pitch-pitches[lo])/(pitches[hi]-pitches[lo]),0,1))
    vs=data.get('_velocities')
    if vs is None:
        vs=np.array(data['velocities'],dtype=float)
    vh=int(np.clip(np.searchsorted(vs,velocity),1,len(vs)-1)); vl=vh-1
    v=float(np.clip((velocity-vs[vl])/(vs[vh]-vs[vl]),0,1))
    a0=np.asarray(profiles[lo][key],float)
    a1=np.asarray(profiles[hi][key],float)
    if logarithmic:
        v0=np.exp((1-v)*np.log(a0[vl]+1e-12)+v*np.log(a0[vh]+1e-12))
        v1=np.exp((1-v)*np.log(a1[vl]+1e-12)+v*np.log(a1[vh]+1e-12))
        return np.exp((1-u)*np.log(v0+1e-12)+u*np.log(v1+1e-12))
    v0=(1-v)*a0[vl]+v*a0[vh]
    v1=(1-v)*a1[vl]+v*a1[vh]
    return (1-u)*v0+u*v1


def coefficients(pitch, velocity, config, with_attack=False):
    if not 21 <= pitch <= 108 or not 1 <= velocity <= 127:
        raise ValueError('piano range is MIDI 21–108; note-on velocity is 1–127')
    d = config['data']; profiles = d['profiles']
    pitches = d.get('_pitches')
    if pitches is None or len(pitches) != len(profiles):
        pitches = np.array([p['pitch'] for p in profiles], dtype=float)
    right = int(np.clip(np.searchsorted(pitches, pitch), 1, len(pitches)-1))
    left = right-1
    weight = np.clip((pitch-pitches[left])/(pitches[right]-pitches[left]), 0, 1)
    vs = d.get('_velocities')
    if vs is None:
        vs = np.array(d['velocities'], dtype=float)
    hi = int(np.clip(np.searchsorted(vs, velocity), 1, len(vs)-1)); lo = hi-1
    blend = np.clip((velocity-vs[lo])/(vs[hi]-vs[lo]), 0, 1)
    p_left, p_right = profiles[left], profiles[right]
    def _interp(key):
        # Log interpolation keeps rates/gains positive and velocity continuous.
        v0 = np.exp((1-blend)*np.log(p_left[key][lo]+1e-12)+blend*np.log(p_left[key][hi]+1e-12))
        v1 = np.exp((1-blend)*np.log(p_right[key][lo]+1e-12)+blend*np.log(p_right[key][hi]+1e-12))
        return np.exp((1-weight)*np.log(v0+1e-12)+weight*np.log(v1+1e-12))
    b = math.exp((1-weight)*math.log(p_left['B']+1e-8)+weight*math.log(p_right['B']+1e-8))
    # The library plays equal temperament at the first partial. The samples'
    # stretch/tuning is measured, but is not silently imposed on scored notes.
    adjustment = config.get('adjustments', {})
    b *= adjustment.get('inharmonicity_scale', 1)
    cents = adjustment.get('tuning_cents', 0) + adjustment.get('pitch_cents', {}).get(str(pitch), 0)
    f0 = 440*2**((pitch-69)/12 + cents/1200)
    k = np.arange(1, d['modes']+1)
    frequencies = f0*k*np.sqrt((1+b*k*k)/(1+b))
    amp_s, amp_f = _interp('slow_amp'), _interp('fast_amp')
    # SFZ uses amp_veltrack=73. Apply that continuous MIDI gain to fitted raw
    # sample gains, without the source map's hard layer transitions.
    gain = (velocity/127)**1.46
    if velocity < vs[0]:
        gain *= velocity/vs[0]
    shape = brightness_adjustment(frequencies, velocity, config)
    result = (frequencies, amp_s*gain*shape, amp_f*gain*shape,
              _interp('slow_rate')*rate_adjustment(frequencies, config, 'late'),
              _interp('fast_rate')*rate_adjustment(frequencies, config, 'prompt'), _interp('stereo'), b)
    return (*result, _interp('attack_amp')*gain*shape*adjustment.get('attack_gain', 1)) if with_attack else result


@njit(cache=True, nogil=True)
def _hammer(velocity, sr, mass, stiffness, exponent, hysteresis):
    """Dissipative power-law contact; force is returned with unit impulse."""
    dt = 1/(sr*4)
    v0 = .15 + 3.5*(velocity/127)**1.5
    x, v = 0.0, v0
    force = np.zeros(2048)
    count = 0
    for i in range(len(force)*4):
        elastic = stiffness*max(x, 0.0)**exponent
        f = elastic*max(0.0, 1+hysteresis*v/v0)
        v -= f/mass*dt
        x += v*dt
        force[i//4] += f/4
        count = i//4+1
        if x <= 0 and i > 4:
            break
    result = force[:count]
    total = result.sum()
    if total > 0:
        result /= total
    return result


def hammer_force(velocity, config):
    h = config['hammer']
    return _hammer(velocity, config['engine']['sample_rate'], h['mass_kg'], h['stiffness'], h['exponent'], h['hysteresis'])


def controller_curve(events, seconds, control, default=0):
    """1-ms controller curve; events are (seconds, CC number, value)."""
    n = int(np.ceil(seconds*1000))+2
    result = np.full(n, default/127, dtype=float)
    for time, cc, value in sorted(events, key=lambda e: e[0]):
        if cc == control:
            if not math.isfinite(time) or time < 0 or not 0 <= value <= 127:
                raise ValueError('invalid piano controller event')
            result[min(round(time*1000), n):] = value/127
    return result


@njit(cache=True, nogil=True)
def _add_modes(out, lo, total, start, force, freq, slow_amp, fast_amp, slow_rate, fast_rate,
               stereo, damp, sr, detune, count_strings, commuted):
    """Add a note's modes to `out`, the samples [lo, lo+len(out)) of a `total`-sample render."""
    n_out = len(out)
    length = min(len(damp)*48, total-start)
    i_end = min(length, lo + n_out - start)
    if i_end <= 0:
        return
    n_force = len(force)
    attack_envelope = np.cumsum(force)
    n_blocks = (i_end + 47) // 48
    for k in range(len(freq)):
        if freq[k] >= sr*.45 or slow_amp[k]+fast_amp[k] < 1e-7:
            continue
        omega = 2.0*math.pi*freq[k]/sr
        if commuted:
            compensation = 1.0
        else:
            # The fitted radiated gain compensates the effective-load hammer's
            # transfer, keeping the pulse causal without double-filtering the fit.
            hr, hi = 0.0, 0.0
            for j in range(n_force):
                hr += force[j]*math.cos(omega*j)
                hi -= force[j]*math.sin(omega*j)
            compensation = 1.0/max(math.sqrt(hr*hr+hi*hi), 0.025)
        sign = 1.0 if math.sin((k+1)*math.pi*0.117) >= 0.0 else -1.0
        st0 = stereo[k, 0]
        st1 = stereo[k, 1]
        # Prompt motion is the strongly radiating eigenmode. Aftersound is
        # split across the unison's weak eigenmodes; their frequencies beat.
        for s in range(count_strings):
            center = count_strings//2
            cents = (s-center)*detune
            weight = 1.0 if count_strings == 1 else (0.8 if s == center else 0.2/(count_strings-1))
            a_s = slow_amp[k]*weight*compensation*sign
            a_f = fast_amp[k]*compensation*sign if s == center else 0.0
            if a_s == 0.0 and a_f == 0.0:
                continue
            w = omega*2.0**(cents/1200.0)
            cs, sn = math.cos(w), math.sin(w)
            if a_s == 0.0:
                rf = math.exp(-fast_rate[k]/sr)
                rf_c, rf_s = rf*cs, rf*sn
                xf, yf = 0.0, 0.0
                for b in range(n_blocks):
                    i0 = b * 48
                    i1 = i0 + 48
                    if i1 > i_end:
                        i1 = i_end
                    d0 = damp[b]
                    d1 = damp[b + 1] if b + 1 < len(damp) else 0.0
                    if b % 10 == 0 and i0 > n_force and (abs(xf)+abs(yf))*d0 < 1e-7:
                        break
                    dd = (d1 - d0) * (1.0 / 48.0)
                    s0, s1 = d0 * st0, d0 * st1
                    ds0, ds1 = dd * st0, dd * st1
                    if commuted and i0 >= n_force:
                        if start + i1 <= lo:
                            for _ in range(i0, i1):
                                nxf = rf_c*xf - rf_s*yf
                                yf = rf_s*xf + rf_c*yf
                                xf = nxf
                        else:
                            for i in range(i0, i1):
                                nxf = rf_c*xf - rf_s*yf
                                yf = rf_s*xf + rf_c*yf
                                xf = nxf
                                j = start + i - lo
                                if j >= 0:
                                    out[j, 0] += yf * s0
                                    out[j, 1] += yf * s1
                                s0 += ds0
                                s1 += ds1
                    else:
                        for i in range(i0, i1):
                            drive = (1.0 if i == 0 else 0.0) if commuted else (force[i] if i < n_force else 0.0)
                            nxf = rf_c*xf - rf_s*yf + a_f*drive
                            yf = rf_s*xf + rf_c*yf
                            xf = nxf
                            j = start + i - lo
                            if j >= 0:
                                onset = attack_envelope[i] if commuted and i < n_force else 1.0
                                val = yf * onset
                                out[j, 0] += val * s0
                                out[j, 1] += val * s1
                            s0 += ds0
                            s1 += ds1
            else:
                rs = math.exp(-slow_rate[k]/sr)
                rf = math.exp(-fast_rate[k]/sr)
                rs_c, rs_s = rs*cs, rs*sn
                rf_c, rf_s = rf*cs, rf*sn
                xs, ys, xf, yf = 0.0, 0.0, 0.0, 0.0
                for b in range(n_blocks):
                    i0 = b * 48
                    i1 = i0 + 48
                    if i1 > i_end:
                        i1 = i_end
                    d0 = damp[b]
                    d1 = damp[b + 1] if b + 1 < len(damp) else 0.0
                    if b % 10 == 0 and i0 > n_force and (abs(xs)+abs(ys)+abs(xf)+abs(yf))*d0 < 1e-7:
                        break
                    dd = (d1 - d0) * (1.0 / 48.0)
                    s0, s1 = d0 * st0, d0 * st1
                    ds0, ds1 = dd * st0, dd * st1
                    if commuted and i0 >= n_force:
                        if start + i1 <= lo:
                            for _ in range(i0, i1):
                                nxs = rs_c*xs - rs_s*ys
                                ys = rs_s*xs + rs_c*ys
                                xs = nxs
                                nxf = rf_c*xf - rf_s*yf
                                yf = rf_s*xf + rf_c*yf
                                xf = nxf
                        else:
                            for i in range(i0, i1):
                                nxs = rs_c*xs - rs_s*ys
                                ys = rs_s*xs + rs_c*ys
                                xs = nxs
                                nxf = rf_c*xf - rf_s*yf
                                yf = rf_s*xf + rf_c*yf
                                xf = nxf
                                j = start + i - lo
                                if j >= 0:
                                    val = ys + yf
                                    out[j, 0] += val * s0
                                    out[j, 1] += val * s1
                                s0 += ds0
                                s1 += ds1
                    else:
                        for i in range(i0, i1):
                            drive = (1.0 if i == 0 else 0.0) if commuted else (force[i] if i < n_force else 0.0)
                            nxs = rs_c*xs - rs_s*ys + a_s*drive
                            ys = rs_s*xs + rs_c*ys
                            xs = nxs
                            nxf = rf_c*xf - rf_s*yf + a_f*drive
                            yf = rf_s*xf + rf_c*yf
                            xf = nxf
                            j = start + i - lo
                            if j >= 0:
                                onset = attack_envelope[i] if commuted and i < n_force else 1.0
                                val = (ys + yf) * onset
                                out[j, 0] += val * s0
                                out[j, 1] += val * s1
                            s0 += ds0
                            s1 += ds1


def coupled_coefficients(pitch,velocity,freq,config):
    data=config['coupled']
    profiles=data['profiles']
    ps=data.get('_pitches')
    if ps is None or len(ps)!=len(profiles):
        ps=np.array([p['pitch'] for p in profiles],dtype=float)
    adjustment = config.get('adjustments', {})
    cents = adjustment.get('pitch_detune_cents', {}).get(str(pitch), float(np.interp(pitch,ps,[p['mistuning_cents'] for p in profiles])) * adjustment.get('detune_scale', 1))
    count=1 if pitch<31 else 2 if pitch<43 else 3
    slow=interpolate(data,'late_rate',pitch,velocity)*rate_adjustment(freq,config,'late')
    prompt=interpolate(data,'prompt_rate',pitch,velocity)*rate_adjustment(freq,config,'prompt')
    a_s=interpolate(data,'slow_amp',pitch,velocity)*brightness_adjustment(freq,velocity,config)
    a_f=interpolate(data,'prompt_amp',pitch,velocity)*brightness_adjustment(freq,velocity,config)
    gain=(velocity/127)**1.46
    if velocity<data['velocities'][0]: gain*=velocity/data['velocities'][0]
    poles=np.zeros((len(freq),3),complex); residues=np.zeros_like(poles)
    for k,hz in enumerate(freq):
        if hz>10500: continue
        vals,info=coupled_poles(hz,count,cents,slow[k],prompt[k])
        n=len(vals)
        sign=1 if math.sin((k+1)*math.pi*.117)>=0 else -1
        excitation = np.zeros(n, complex)
        excitation[info['slow']] = a_s[k]*gain*sign
        excitation[info['fast']] += a_f[k]*gain*sign
        weights = adjustment.get('pitch_string_weights', {}).get(str(pitch))
        if weights is not None and count>1:
            excitation = weight_initial_excitation(info, excitation, weights)
        anchor = int(np.argmax(abs(excitation))) if adjustment.get('frequency_anchor', 'slow') == 'dominant' else info['slow']
        center_shift = vals[anchor].imag
        poles[k,:n]=np.exp((vals+1j*(2*math.pi*hz-center_shift))/48000)
        residues[k,:n] = excitation
    return poles,residues


@njit(cache=True, nogil=True)
def _add_coupled(out,lo,total,start,force,poles,residues,stereo,damp,sr):
    """Exact eigensolution of the passive reciprocal bridge string system, windowed as _add_modes."""
    n_out = len(out)
    length = min(len(damp)*48, total-start)
    i_end = min(length, lo + n_out - start)
    if i_end <= 0:
        return
    onset = np.cumsum(force)
    n_on = len(onset)
    n_blocks = (i_end + 47) // 48
    for k in range(len(poles)):
        st0 = stereo[k, 0]
        st1 = stereo[k, 1]
        for j in range(3):
            res = residues[k, j]
            if abs(res) < 1e-7:
                continue
            pole = poles[k, j]
            pr, pi = pole.real, pole.imag
            # Compute exact 48-step block multiplier so spans stay bit-identical across workers.
            p48 = pole ** 48
            p48r, p48i = p48.real, p48.imag
            br, bi = res.real, res.imag
            for b in range(n_blocks):
                i0 = b * 48
                i1 = i0 + 48
                if i1 > i_end:
                    i1 = i_end
                d0 = damp[b]
                d1 = damp[b + 1] if b + 1 < len(damp) else 0.0
                if b % 10 == 0 and i0 > n_on:
                    if math.hypot(br, bi) * d0 < 1e-7:
                        break
                if start + i1 > lo:
                    zr, zi = br, bi
                    dd = (d1 - d0) * (1.0 / 48.0)
                    s0, s1 = d0 * st0, d0 * st1
                    ds0, ds1 = dd * st0, dd * st1
                    if i0 >= n_on:
                        for i in range(i0, i1):
                            nzr = zr * pr - zi * pi
                            zi = zr * pi + zi * pr
                            zr = nzr
                            at = start + i - lo
                            if at >= 0:
                                out[at, 0] += zi * s0
                                out[at, 1] += zi * s1
                            s0 += ds0
                            s1 += ds1
                    else:
                        for i in range(i0, i1):
                            nzr = zr * pr - zi * pi
                            zi = zr * pi + zi * pr
                            zr = nzr
                            at = start + i - lo
                            if at >= 0:
                                val = zi * (onset[i] if i < n_on else 1.0)
                                out[at, 0] += val * s0
                                out[at, 1] += val * s1
                            s0 += ds0
                            s1 += ds1
                nbr = br * p48r - bi * p48i
                bi = br * p48i + bi * p48r
                br = nbr


@lru_cache(maxsize=8)
def body_filters(edges,sr):
    result=[]
    for low,high in zip(edges[:-1],edges[1:]):
        sos=butter(2,(low,high),fs=sr,btype='bandpass',output='sos')
        _,h=sosfreqz(sos,worN=65536)
        result.append((sos,1/max(np.sqrt(np.mean(abs(h)**2)),1e-12)))
    return result


@njit(cache=True, nogil=True)
def _body_add_band(noise, sos, gain, times, rms_band, decay_scale, noise_gain, warm, work_n, sr, result):
    """Filter one diffuse noise band through its 2nd-order bandpass SOS and accumulate its envelope."""
    n_knots = len(times)
    if noise_gain == 0.0 or work_n <= 0:
        return
    max_rms = 0.0
    for k in range(n_knots):
        if rms_band[k] > max_rms:
            max_rms = rms_band[k]
    if max_rms <= 1e-10:
        return
    b00, b01, b02, a01, a02 = sos[0, 0], sos[0, 1], sos[0, 2], sos[0, 4], sos[0, 5]
    b10, b11, b12, a11, a12 = sos[1, 0], sos[1, 1], sos[1, 2], sos[1, 4], sos[1, 5]
    z00 = z01 = z10 = z11 = 0.0
    for i in range(warm):
        x = noise[i]
        y0 = b00 * x + z00
        z00 = b01 * x - a01 * y0 + z01
        z01 = b02 * x - a02 * y0
        y1 = b10 * y0 + z10
        z10 = b11 * y0 - a11 * y1 + z11
        z11 = b12 * y0 - a12 * y1
    scale = gain * noise_gain
    dt = decay_scale / sr
    t0 = times[0]
    i = 0
    env0 = rms_band[0] * scale
    while i < work_n and i * dt <= t0:
        x = noise[warm + i]
        y0 = b00 * x + z00
        z00 = b01 * x - a01 * y0 + z01
        z01 = b02 * x - a02 * y0
        y1 = b10 * y0 + z10
        z10 = b11 * y0 - a11 * y1 + z11
        z11 = b12 * y0 - a12 * y1
        result[i] += y1 * env0
        i += 1
    for seg in range(n_knots - 1):
        if i >= work_n:
            break
        t_a = times[seg]
        t_b = times[seg + 1]
        if i * dt >= t_b:
            continue
        end_i = int(math.ceil(t_b / dt))
        if end_i > work_n:
            end_i = work_n
        while end_i > i and (end_i - 1) * dt >= t_b:
            end_i -= 1
        while end_i < work_n and end_i * dt < t_b:
            end_i += 1
        slope = (rms_band[seg + 1] - rms_band[seg]) * scale / (t_b - t_a)
        env = rms_band[seg] * scale + (i * dt - t_a) * slope
        d_env = dt * slope
        for k in range(i, end_i):
            x = noise[warm + k]
            y0 = b00 * x + z00
            z00 = b01 * x - a01 * y0 + z01
            z01 = b02 * x - a02 * y0
            y1 = b10 * y0 + z10
            z10 = b11 * y0 - a11 * y1 + z11
            z11 = b12 * y0 - a12 * y1
            result[k] += y1 * env
            env += d_env
        i = end_i
    if i < work_n:
        env_last = rms_band[n_knots - 1] * scale
        for k in range(i, work_n):
            x = noise[warm + k]
            y0 = b00 * x + z00
            z00 = b01 * x - a01 * y0 + z01
            z01 = b02 * x - a02 * y0
            y1 = b10 * y0 + z10
            z10 = b11 * y0 - a11 * y1 + z11
            z11 = b12 * y0 - a12 * y1
            result[k] += y1 * env_last


@njit(cache=True, nogil=True)
def _apply_body_notches(spectrum, frequencies, fft_n, sr):
    """Apply smooth raised-cosine notches around pitched string carriers."""
    n_spec = len(spectrum)
    inv_df = fft_n / sr
    df = sr / fft_n
    for m in range(len(frequencies)):
        hz = frequencies[m]
        if hz > 10500.0:
            break
        width = 3.0 if hz * 0.0025 < 3.0 else hz * 0.0025
        lo = int(math.ceil((hz - 2.0 * width) * inv_df))
        if lo < 0:
            lo = 0
        hi = int(math.floor((hz + 2.0 * width) * inv_df)) + 1
        if hi > n_spec:
            hi = n_spec
        inv_w = 1.0 / width
        for k in range(lo, hi):
            dist = abs(k * df - hz)
            w = (2.0 * width - dist) * inv_w
            if w < 0.0:
                w = 0.0
            elif w > 1.0:
                w = 1.0
            spectrum[k] *= 0.5 + 0.5 * math.cos(math.pi * w)


@njit(cache=True, nogil=True)
def _finish_body_mono(result, work_n, n, times, power_knots, peak_env, decay_scale, noise_gain,
                      hz, tau, sine, cosine, gain, sr):
    """Suppress projection tails, add fitted low-body knock, ramp onset, and scale."""
    n_knots = len(times)
    dt = decay_scale / sr
    t0 = times[0]
    t_last = times[n_knots - 1]
    denom = peak_env * 1e-3
    if denom < 1e-15:
        denom = 1e-15
    inv_denom = 1.0 / denom
    w = 2.0 * math.pi * hz / sr
    cs, sn = math.cos(w), math.sin(w)
    r = math.exp(-1.0 / (tau * sr))
    rc, rs = r * cs, r * sn
    # Knock oscillator starts at (cos=1, sin=0) for i=0.
    kc, ks = 1.0, 0.0
    ramp_n = int(0.003 * sr)
    inv_ramp = 1.0 / (0.003 * sr)
    fade_start = n - min(n, 4800)
    fade_len = n - fade_start
    seg = 0
    for i in range(work_n):
        tx = i * dt
        if tx <= t0:
            pe = power_knots[0]
        elif tx >= t_last:
            pe = power_knots[n_knots - 1]
        else:
            while seg + 1 < n_knots and tx >= times[seg + 1]:
                seg += 1
            pe = power_knots[seg] + (tx - times[seg]) * (power_knots[seg + 1] - power_knots[seg]) / (times[seg + 1] - times[seg])
        gate = pe * noise_gain * inv_denom
        if gate > 1.0:
            gate = 1.0
        elif gate < 0.0:
            gate = 0.0
        val = result[i] * gate + (sine * ks + cosine * kc)
        nkc = kc * rc - ks * rs
        ks = kc * rs + ks * rc
        kc = nkc
        if i < ramp_n:
            val *= i * inv_ramp
        if fade_len > 1 and i >= fade_start:
            val *= (n - 1 - i) / (fade_len - 1)
        result[i] = val * gain


def _body_audio_mono(pitch, velocity, seconds, config, start, frequencies, active_n=None, noise_buf=None):
    data=config['body']; sr=config['engine']['sample_rate']
    rms=interpolate(data,'rms',pitch,velocity)
    settings = config['body_settings']
    noise_gain = float(settings.get('noise_gain', 1))
    decay_scale = float(settings.get('decay_scale', 1))
    n=round(seconds*sr)
    if n<=0: return np.zeros(0)
    work_n = n if active_n is None or active_n + sr // 2 >= n - 4800 else min(n, active_n + sr // 2)
    warm=sr//2
    rng=np.random.default_rng(config['engine']['seed']+start*131+pitch*127)
    times = data.get('_times')
    if times is None:
        times = np.asarray(data['times'], dtype=float)
    result=np.zeros(work_n)
    need = n + warm
    if noise_buf is None or len(noise_buf) < need:
        noise_buf = np.empty(need, dtype=np.float64)
    buf_view = noise_buf[:need]
    # Independent diffuse-radiation bands have fitted power, not fitted phase.
    filts = body_filters(tuple(data['band_edges']), sr)
    last_band = len(filts) - 1
    last_need = work_n + warm
    for band, (sos, gain) in enumerate(filts):
        draw_n = last_need if band == last_band else need
        view = noise_buf[:draw_n]
        rng.standard_normal(size=draw_n, out=view)
        _body_add_band(view, sos, gain, times, rms[band], decay_scale, noise_gain, warm, work_n, sr, result)
    # Preserve the residual's exclusion of narrow sinusoidal carrier bands.
    # Without these notches, broad noise could bias apparent fundamental pitch.
    pad=sr
    fft_n=_next_fast_len(work_n+2*pad, real=True)
    padded = np.zeros(fft_n, dtype=np.float64)
    padded[pad:pad+work_n] = result
    spectrum=_rfft(padded, overwrite_x=True)
    _apply_body_notches(spectrum, frequencies, fft_n, sr)
    result=_irfft(spectrum, n=fft_n, overwrite_x=True)[pad:pad+work_n]
    # Carrier exclusions must not radiate after their fitted diffuse envelope
    # has vanished. Suppress projection tails only below -60 dB of peak RMS.
    power_knots = np.sqrt(np.sum(rms * rms, axis=0))
    t_max = ((n - 1) / sr) * decay_scale
    in_range = power_knots[times <= t_max]
    peak_env = float(np.max(in_range)) if len(in_range) else float(power_knots[0])
    peak_env = max(peak_env, float(np.interp(t_max, times, power_knots))) * noise_gain
    hz,tau,sine,cosine=interpolate(data,'knock',pitch,velocity,logarithmic=False)
    gain=(velocity/127)**1.46*config['body_settings']['gain']
    if velocity<data['velocities'][0]: gain*=velocity/data['velocities'][0]
    _finish_body_mono(result, work_n, n, times, power_knots, peak_env, decay_scale, noise_gain,
                      float(hz), float(tau), float(sine), float(cosine), float(gain), sr)
    return result


def body_audio(pitch,velocity,seconds,config,start,frequencies):
    mono = _body_audio_mono(pitch, velocity, seconds, config, start, frequencies)
    # Radiation is centred; the measured stereo partial gains carry the
    # pitched AB image. This avoids claiming fitted body spatial phase.
    return np.repeat(mono[:, None], 2, axis=1)


@njit(cache=True, nogil=True)
def _body_active_samples(size, t, off, pedal, sr):
    """Sample count until damped body radiation falls below -140 dB."""
    n_ped = len(pedal)
    off_i = int(math.ceil((off - t) * sr))
    if off_i < 0:
        off_i = 0
    if off_i >= size:
        return size
    coeff = (6.9078 / 1.3) / sr
    cum = 0.0
    for i in range(off_i, size):
        bt = t + i / sr
        if bt >= off:
            idx = int(bt * 1000.0)
            if idx >= n_ped:
                idx = n_ped - 1
            one_minus_p = 1.0 - pedal[idx]
            cum += one_minus_p * one_minus_p * coeff
            if cum >= 16.12:
                return i + 1
    return size


@njit(cache=True, nogil=True)
def _add_body_damped(out, lo, start, body_mono, size, t, off, pedal, sr, soft_gain):
    """Add damped mono body radiation into stereo window [lo, lo+len(out))."""
    n_out = len(out)
    n_ped = len(pedal)
    limit = min(size, len(body_mono))
    end_i = min(limit, lo + n_out - start)
    if end_i <= 0:
        return
    coeff = (6.9078 / 1.3) / sr
    cum = 0.0
    damp = 1.0
    prev_cum = 0.0
    for i in range(end_i):
        bt = t + i / sr
        if bt >= off:
            idx = int(bt * 1000.0)
            if idx >= n_ped:
                idx = n_ped - 1
            one_minus_p = 1.0 - pedal[idx]
            if one_minus_p > 0.0:
                cum += one_minus_p * one_minus_p * coeff
                if cum != prev_cum:
                    damp = math.exp(-cum)
                    prev_cum = cum
        at = start + i - lo
        if at >= 0:
            v = body_mono[i] * damp * soft_gain
            out[at, 0] += v
            out[at, 1] += v


@njit(cache=True, nogil=True)
def _sympathetic(audio, pedal, gain, sr):
    """Small causal chromatic resonator bank driven by bridge-output proxy."""
    n = len(audio)
    if n == 0:
        return
    x = np.empty(n, dtype=np.float64)
    for i in range(n):
        x[i] = (audio[i, 0] + audio[i, 1]) * 0.5
    n_blocks = (n + 47) // 48
    n_ped = len(pedal)
    r_blk = np.empty(n_blocks, dtype=np.float64)
    p_sr_blk = np.empty(n_blocks, dtype=np.float64)
    inv_sr = 1.0 / sr
    for b in range(n_blocks):
        p = pedal[b if b < n_ped else n_ped - 1]
        rate = 0.7 + 35.0 * (1.0 - p) * (1.0 - p)
        r_blk[b] = math.exp(-rate * inv_sr)
        p_sr_blk[b] = p * inv_sr
    symp = np.zeros(n, dtype=np.float64)
    for pitch in range(36, 97):
        hz = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
        w = 2.0 * math.pi * hz * inv_sr
        cs, sn = math.cos(w), math.sin(w)
        real, imag = 0.0, 0.0
        for b in range(n_blocks):
            p_sr = p_sr_blk[b]
            if p_sr == 0.0 and abs(real) + abs(imag) < 1e-20:
                real = 0.0
                imag = 0.0
                continue
            r = r_blk[b]
            rc, rs = r * cs, r * sn
            i0 = b * 48
            i1 = i0 + 48
            if i1 > n:
                i1 = n
            for i in range(i0, i1):
                nr = rc * real - rs * imag + x[i] * p_sr
                imag = rs * real + rc * imag
                real = nr
                symp[i] += imag
    scale = gain * 8.0
    for i in range(n):
        v = symp[i] * scale
        audio[i, 0] += v
        audio[i, 1] += v


def render(notes, seconds, config=None, controls=(), workers=1):
    """Render note dictionaries (time, off, pitch, velocity) and plain MIDI CCs.

    Note releases are physical key releases, not MIDI-pedal-extended endpoints.
    All channels passed here form one instrument. Controller conflicts should
    be resolved by the caller, rather than hidden in a note scheduler.

    With several workers, worker threads synthesize notes independently (each
    note's coupled modes, body radiation, and release run once) and the main
    thread sums per-note buffers in canonical note order, so multi-worker output
    is bit-identical to a single worker's.
    """
    if config is None:
        config = load_config()
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('positive finite render duration required')
    rows = sorted(notes, key=lambda n: (n['time'], n['pitch']))
    for row in rows:
        t, off = float(row['time']), float(row['off'])
        pitch, velocity = int(row['pitch']), int(row['velocity'])
        if not all(math.isfinite(v) for v in (t, off)) or t < 0 or off < t or off > seconds:
            raise ValueError('invalid piano note times')
        if not (21 <= pitch <= 108) or not (1 <= velocity <= 127):
            raise ValueError('invalid piano pitch or velocity')
    sr = config['engine']['sample_rate']
    total = round(seconds*sr)
    pedal = controller_curve(controls, seconds, 64)
    soft = controller_curve(controls, seconds, 67)
    out = np.zeros((total, 2), dtype=np.float64)
    if rows:
        has_coupled = 'coupled' in config
        has_body = 'body' in config and bool(config['body_settings']['gain'])
        if has_body:
            body_filters(tuple(config['body']['band_edges']), sr)
        commuted = config['engine']['commuted_excitation']
        max_note_s = config['engine']['max_note_seconds']
        half_exp = config['damper']['half_pedal_exponent']
        release_s = config['damper']['release_s']
        undamped_from = config['damper']['undamped_from']
        soft_gain_cfg = config['soft_pedal']['gain']
        soft_bright_cfg = config['soft_pedal']['brightness']
        seed = config['engine']['seed']
        adj = config.get('adjustments', {})
        detune_by_pitch = adj.get('pitch_detune_cents', {})
        default_detune = config['strings']['detune_cents'] * adj.get('detune_scale', 1)
        coeff_cache = {}
        coupled_cache = {}
        force_cache = {}
        cache_lock = threading.Lock()
        tls = threading.local()

        def render_note(row):
            t, off = float(row['time']), float(row['off'])
            pitch, velocity = int(row['pitch']), int(row['velocity'])
            start = round(t * sr)
            if start >= total:
                return start, None
            length = min(seconds - t, max_note_s)
            n = max(1, round(length * 1000))
            times = t + np.arange(n) / 1000
            p = pedal[np.minimum((times * 1000).astype(int), len(pedal) - 1)]
            rates = np.where(times >= off, (1 - p) ** half_exp * 6.9078 / release_s, 0.0)
            if pitch >= undamped_from:
                rates[:] = 0.0
            damp = np.exp(-np.cumsum(rates) / 1000)
            quiet = np.flatnonzero(damp < 1e-6)
            if len(quiet):
                damp = damp[:min(len(damp), quiet[0] + 100)]
                n = len(damp)
            # End-of-render and bounded voice retirement have a click-free fade.
            fade = min(n, 100)
            damp[-fade:] *= np.linspace(1, 0, fade)
            touch = soft[min(round(t * 1000), len(soft) - 1)]
            modes_end = min(total, start + len(damp) * 48)
            body_len_s = min(length, 8)
            active_n = 0
            body_end = start
            if has_body:
                body_size = min(round(body_len_s * sr), total - start)
                if body_size > 0:
                    active_n = _body_active_samples(body_size, t, off, pedal, sr)
                    body_end = start + active_n
            rel_ns = 0
            rel_idx = 0
            rel_end = start
            if off < seconds:
                profile = config['release_data'][pitch - 21]
                duration = min(seconds - off, profile['peak_time'] + profile['tau'] * 10)
                rel_ns = round(duration * sr)
                rel_idx = round(off * sr)
                if rel_ns > 0 and rel_idx < total:
                    rel_end = min(total, rel_idx + rel_ns)
            note_end = max(modes_end, body_end, rel_end)
            buf_len = note_end - start
            if buf_len <= 0:
                return start, None
            buf = np.zeros((buf_len, 2), dtype=np.float64)
            key = (pitch, velocity)
            with cache_lock:
                cached = coeff_cache.get(key)
            if cached is None:
                cached = coefficients(pitch, velocity, config, with_attack=True)
                with cache_lock:
                    coeff_cache[key] = cached
            freq, a_s, a_f, r_s, r_f, stereo, _, attack = cached
            if modes_end > start:
                with cache_lock:
                    force = force_cache.get(velocity)
                if force is None:
                    force = hammer_force(velocity, config)
                    with cache_lock:
                        force_cache[velocity] = force
                shape = (1 - touch + touch * soft_gain_cfg) * np.exp(-touch * (1 - soft_bright_cfg) * freq / 2500)
                a_s_s = a_s * shape
                a_f_s = a_f * shape
                attack_s = attack * shape
                count_strings = 1 if pitch < 31 else 2 if pitch < 43 else 3
                if has_coupled:
                    with cache_lock:
                        cc = coupled_cache.get(key)
                    if cc is None:
                        cc = coupled_coefficients(pitch, velocity, freq, config)
                        with cache_lock:
                            coupled_cache[key] = cc
                    poles, residues = cc
                    _add_coupled(buf, start, total, start, force, poles, residues * shape[:, None], stereo, damp, sr)
                else:
                    detune = float(detune_by_pitch.get(str(pitch), default_detune))
                    _add_modes(buf, start, total, start, force, freq, a_s_s, a_f_s, r_s, r_f, stereo, damp, int(sr),
                               detune, count_strings, commuted)
                n_modes = len(r_s)
                z_cache = getattr(tls, 'zeros_cache', None)
                if z_cache is None:
                    z_cache = {}
                    tls.zeros_cache = z_cache
                    tls.attack_rates_cache = {}
                z_arr = z_cache.get(n_modes)
                if z_arr is None:
                    z_arr = np.zeros(n_modes, dtype=np.float64)
                    z_cache[n_modes] = z_arr
                    tls.attack_rates_cache[n_modes] = np.full(n_modes, 40.0, dtype=np.float64)
                _add_modes(buf, start, total, start, force, freq, z_arr, attack_s, r_s,
                           tls.attack_rates_cache[n_modes], stereo, damp, int(sr), 0.0, 1, commuted)
            if active_n > 0:
                noise_buf = getattr(tls, 'noise_buf', None)
                if noise_buf is None:
                    noise_buf = np.empty(round(8 * sr) + sr // 2, dtype=np.float64)
                    tls.noise_buf = noise_buf
                body_mono = _body_audio_mono(pitch, velocity, body_len_s, config, start, freq,
                                             active_n=active_n, noise_buf=noise_buf)
                _add_body_damped(buf, start, start, body_mono, active_n, t, off, pedal, sr,
                                 1.0 - touch + touch * soft_gain_cfg)
            if rel_end > start and rel_ns > 0:
                rng = np.random.default_rng(seed + start * 131 + pitch * 127 + velocity)
                noise = rng.standard_normal(rel_ns)
                noise = sosfilt(_release_sos(profile['cutoff_hz'], sr), noise)
                noise /= max(np.std(noise), 1e-12)
                rt = np.arange(rel_ns) / sr
                peak_time = max(profile['peak_time'], .003)
                envelope = np.minimum(rt / peak_time, 1) * np.exp(-np.maximum(rt - peak_time, 0) / profile['tau'])
                gain = profile['rms'] * 10 ** (-37 / 20) * (velocity / 127) ** 1.64 * 10 ** (-2 * (off - t) / 20)
                _add_at(buf, start, rel_idx, (noise[:rel_end - rel_idx] * envelope[:rel_end - rel_idx] * gain)[:, None])
            return start, buf

        if workers <= 1 or len(rows) <= 1:
            for row in rows:
                s_idx, buf = render_note(row)
                if buf is not None:
                    out[s_idx:s_idx + len(buf)] += buf
        else:
            warm_kernels()
            in_flight = deque()
            max_flight = workers * 2
            with ThreadPoolExecutor(workers) as pool:
                for row in rows:
                    in_flight.append(pool.submit(render_note, row))
                    if len(in_flight) >= max_flight:
                        s_idx, buf = in_flight.popleft().result()
                        if buf is not None:
                            out[s_idx:s_idx + len(buf)] += buf
                while in_flight:
                    s_idx, buf = in_flight.popleft().result()
                    if buf is not None:
                        out[s_idx:s_idx + len(buf)] += buf
    if config['resonance']['gain']:
        _sympathetic(out, pedal, float(config['resonance']['gain']), int(sr))
    # Global static gain; no note normalization or hidden limiter.
    out *= config['engine']['output_gain']
    return out


def _add_at(out, lo, at, values):
    """Add `values`, which begin at sample `at`, to the window of samples [lo, lo+len(out))."""
    a, b = max(at, lo), min(at+len(values), lo+len(out))
    if a < b:
        out[a-lo:b-lo] += values[a-at:b-at]


@lru_cache(maxsize=64)
def _release_sos(cutoff_hz, sr):
    return butter(2, cutoff_hz, fs=sr, output='sos')


_WARMED = False


def warm_kernels():
    """Trigger Numba cache load or JIT compilation on minimal arrays before parallel work."""
    global _WARMED
    if _WARMED:
        return
    out = np.zeros((2, 2), dtype=np.float64)
    force = np.ones(1, dtype=np.float64)
    freq = np.array([440.0], dtype=np.float64)
    amp = np.array([0.0], dtype=np.float64)
    rate = np.array([1.0], dtype=np.float64)
    stereo = np.ones((1, 2), dtype=np.float64)
    damp = np.ones(1, dtype=np.float64)
    _hammer(64, 48000, 0.008, 1e9, 2.5, 0.18)
    _add_modes(out, 0, 2, 0, force, freq, amp, amp, rate, rate, stereo, damp, 48000, 0.0, 1, True)
    _add_coupled(out, 0, 2, 0, force, np.ones((1, 3), dtype=np.complex128), np.zeros((1, 3), dtype=np.complex128), stereo, damp, 48000)
    sos = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    times = np.array([0.0, 1.0], dtype=np.float64)
    rms = np.array([1.0, 1.0], dtype=np.float64)
    buf = np.zeros(4, dtype=np.float64)
    res = np.zeros(2, dtype=np.float64)
    _body_add_band(buf, sos, 1.0, times, rms, 1.0, 1.0, 2, 2, 48000, res)
    _apply_body_notches(np.zeros(4, dtype=np.complex128), freq, 6, 48000)
    _finish_body_mono(res, 2, 2, times, rms, 1.0, 1.0, 1.0, 100.0, 0.05, 0.0, 0.0, 1.0, 48000)
    _body_active_samples(2, 0.0, 0.0, damp, 48000)
    _add_body_damped(out, 0, 0, res, 2, 0.0, 0.0, damp, 48000, 1.0)
    _sympathetic(out, damp, 0.01, 48000)
    _WARMED = True
