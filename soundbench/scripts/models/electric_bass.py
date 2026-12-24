"""Four waveguide strings, magnetic spatial taps, and a bass amp/cab.

The string loop and contractive frequency-dependent losses are shared with
models.guitar. Pickup taps are a traveling-wave approximation, not a full
magnetic field or split-coil hum simulation. No recorded samples enter render.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from numba import njit
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, lfilter, resample_poly, sosfilt
from soundbench.scripts.models.banjo import _render, _output_guard
from soundbench.scripts.models.string_loss import design_loss, PITCHES
from soundbench.scripts.paths import preset_path, read_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path('electric-bass')
SR = 48000
_APERTURE_SIGMA = .21233   # of a Gaussian whose half-width is the aperture's


def _aperture_smooth(y, aperture_samples):
    """Causal Gaussian magnetic polepiece spatial integration."""
    sigma = _APERTURE_SIGMA * aperture_samples
    if sigma < 0.25:
        return y
    radius = min(48, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    return lfilter(kernel, [1.0], y)


def _rlc_lowpass_sos(fc, q, sr=SR):
    """Bilinear transform of a passive 2nd-order RLC magnetic pickup circuit."""
    fc = float(np.clip(fc, 150.0, sr * 0.45))
    q = float(np.clip(q, 0.4, 8.0))
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 - cw) / 2.0
    b1 = 1.0 - cw
    b2 = b0
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _peaking_eq_sos(fc, q, gain_db, sr=SR):
    """Audio EQ Cookbook 2nd-order peaking EQ (for bass cabinet porting resonance)."""
    A = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(fc) / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * float(q))
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _hollow_body(signal_2d, body_cfg, sr=SR):
    """Parallel causal modal resonators for semi-hollow/hollow-body bass cavity & top."""
    mix = float(body_cfg.get('mix', 0.0))
    if mix <= 1e-9:
        return np.zeros_like(signal_2d)
    freqs = np.asarray(body_cfg['frequency_hz'], dtype=np.float64)
    t60s = np.asarray(body_cfg['t60_seconds'], dtype=np.float64)
    weights = np.asarray(body_cfg['weights'], dtype=np.float64)
    w_norm = float(np.sum(np.abs(weights)))
    if w_norm <= 1e-12:
        return np.zeros_like(signal_2d)
    weights = weights / w_norm
    out = np.zeros_like(signal_2d)
    for f, t60, w in zip(freqs, t60s, weights):
        if abs(w) <= 1e-12:
            continue
        r = math.exp(-math.log(1000.0) / (sr * t60))
        ang = 2.0 * math.pi * f / sr
        b = (1.0 - r) * abs(1.0 - r * np.exp(-2j * ang))
        out += w * lfilter([b], [1.0, -2.0 * r * math.cos(ang), r * r], signal_2d, axis=-1)
    return mix * out


def _pickup_circuit(y, p, sr=SR):
    """Optional passive magnetic pickup RLC resonance + tone capacitor roll-off."""
    if 'resonant_hz' not in p:
        return y
    tone = float(np.clip(p.get('tone', 1.0), 0.0, 1.0))
    fr = float(p['resonant_hz'])
    qr = float(p.get('resonant_q', 1.2))
    eff_q = 0.65 + (qr - 0.65) * (tone ** 1.5)
    eff_fr = fr * (0.72 + 0.28 * tone)
    sos = _rlc_lowpass_sos(eff_fr, eff_q, sr=sr)
    if tone < 0.98:
        f_min = float(p.get('tone_min_hz', 320.0))
        f_tone = f_min * (10000.0 / f_min) ** (tone / 0.98)
        sos = np.vstack([sos, butter(1, min(f_tone, sr * 0.45), 'lowpass', fs=sr, output='sos')])
    return sosfilt(sos, y, axis=-1)


def load_config(path=CONFIG):
    c = read_preset(path)
    required = {'engine', 'strings', 'excitation', 'pickup', 'amp'}
    allowed = required | {'body'}
    if not required <= set(c) or not set(c) <= allowed:
        raise ValueError('expected engine, strings, excitation, pickup, amp (and optional body)')
    for tname, table in c.items():
        for k, v in table.items():
            if tname == 'excitation' and k == 'fractional_pluck' and isinstance(v, bool):
                continue
            if tname == 'pickup' and k == 'aperture_mode' and isinstance(v, str):
                continue
            if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                raise ValueError('configuration must be finite')
    e, s, x, p, a = (c[k] for k in ('engine','strings','excitation','pickup','amp'))
    if e['sample_rate'] != SR or e['output_gain'] <= 0 or not 0 <= e['tail_seconds'] <= 10 or not isinstance(e['seed'], int) or e['seed'] < 0:
        raise ValueError('invalid engine')
    if np.shape(s['open_midi']) != (4,) or min(s['open_midi']) < 21 or max(s['open_midi'])+s['max_fret'] > 96 or not 0 <= s['max_fret'] <= 24:
        raise ValueError('invalid strings')
    hz, times = np.array(s['decay_hz']), np.array(s['decay_t60'])
    if hz.ndim != 1 or len(hz) < 2 or hz[0] <= 0 or hz[-1] > SR/2 or np.any(np.diff(hz) <= 0) or times.shape != (4,len(hz)) or np.any(times <= 0):
        raise ValueError('invalid decay curve')
    if min(s['release_t60'], s['choke_t60'], s['pitch_smoothing_ms']) <= 0 or not -.5 <= s['dispersion'] <= 0:
        raise ValueError('invalid string damping/dispersion')
    if 'stiffness' in s and (np.shape(s['stiffness']) != (4,) or min(s['stiffness']) < 0 or max(s['stiffness']) > .01):
        raise ValueError('invalid string stiffness')
    if 'dispersion_stages' in s:
        st = np.asarray(s['dispersion_stages'], dtype=float)
        if st.shape != (4, 3) or np.any(st < -0.98) or np.any(st > 0.0):
            raise ValueError('invalid dispersion_stages')
    if not 0 < x['position'] < .5 or not 0 <= x['jitter'] < .2 or not 0 < x['finger_ms'] <= 8 or not 0 < x['pick_ms'] <= 5 or not 20 <= x['lowpass_hz'] < SR/2 or x['velocity_exponent'] <= 0 or not 0 <= x['noise'] <= .1:
        raise ValueError('invalid excitation')
    if x.get('velocity_corner_exponent', 0.0) < 0:
        raise ValueError('invalid velocity_corner_exponent')
    if not 0 <= x.get('pluck_comb', 1.0) <= 1:
        raise ValueError('pluck_comb must be 0..1')
    if not 0 <= x.get('thump_gain', 0.0) <= 1.0 or not 25 <= x.get('thump_hz', 85.0) <= 350 or not 2 <= x.get('thump_ms', 18.0) <= 100:
        raise ValueError('invalid excitation thump')
    if not (len(p['position']) == len(p['weight']) == len(p['aperture'])) or not len(p['position']) or any(not 0 < q < .5 for q in p['position']) or any(not 0 < q < .15 for q in p['aperture']) or min(p['weight']) < 0 or sum(p['weight']) <= 0:
        raise ValueError('invalid pickup')
    if p.get('aperture_mode', 'boxcar') not in ('boxcar', 'gaussian'):
        raise ValueError('invalid pickup aperture_mode')
    if 'resonant_hz' in p:
        if not 150.0 <= p['resonant_hz'] <= 14000.0 or not 0.4 <= p.get('resonant_q', 1.2) <= 6.0 or not 0.0 <= p.get('tone', 1.0) <= 1.0 or not 80.0 <= p.get('tone_min_hz', 320.0) <= 4000.0:
            raise ValueError('invalid pickup RLC/tone')
    if 'body' in c:
        b = c['body']
        if not 0.0 <= b.get('mix', 0.0) <= 2.0:
            raise ValueError('invalid body mix')
        if b.get('mix', 0.0) > 0.0:
            if not (len(b['frequency_hz']) == len(b['t60_seconds']) == len(b['weights'])) or not len(b['weights']):
                raise ValueError('invalid body modes')
            if any(not 20 < f < 12000 for f in b['frequency_hz']) or any(not 0 < t <= 0.5 for t in b['t60_seconds']) or sum(abs(w) for w in b['weights']) <= 0:
                raise ValueError('invalid body mode parameters')
    if a['input_gain'] <= 0 or not 0 <= a['drive'] <= 20 or not 20 <= a['cab_hz'] < 20000 or not 1 <= a['compressor_ratio'] <= 20 or not -80 <= a['compressor_threshold_db'] <= 0 or min(a['attack_ms'],a['release_ms']) <= 0:
        raise ValueError('invalid amp')
    if not -0.5 <= a.get('asymmetry', 0.0) <= 0.5 or not 15 <= a.get('highpass_hz', 28.0) <= 120:
        raise ValueError('invalid amp asymmetry/highpass')
    if abs(a.get('cab_resonance_db', 0.0)) > 0:
        if not 35 <= a.get('cab_resonance_hz', 85.0) <= 350 or not 0.4 <= a.get('cab_resonance_q', 1.1) <= 5.0 or not -12 <= a['cab_resonance_db'] <= 12:
            raise ValueError('invalid amp cab_resonance')
    return c


def assign_string(pitch, config, explicit=None):
    opens = config['strings']['open_midi']
    if explicit is not None and (not isinstance(explicit,int) or explicit not in range(1,5)):
        raise ValueError('strings are 1..4, high to low')
    choices = [explicit-1] if explicit else range(4)
    playable = [s for s in choices if 0 <= pitch-opens[s] <= config['strings']['max_fret']]
    if not playable:
        raise ValueError(f'MIDI {pitch} is outside the four-string bass')
    return min(playable, key=lambda s: pitch-opens[s])


@lru_cache(maxsize=8)
def _bank(serialized):
    s = json.loads(serialized)
    bank = np.empty((4,len(PITCHES),65))
    for lane in range(4):
        for i,pitch in enumerate(PITCHES):
            bank[lane,i] = design_loss(s['decay_hz'], np.log(1000)/np.array(s['decay_t60'][lane]), 440*2**((pitch-69)/12))
    return bank


@njit(cache=True)
def _compress_gains(y, threshold, ratio, attack, release):
    out = np.ones(len(y))
    env = 0.
    for n in range(len(y)):
        level = abs(y[n])
        alpha = attack if level > env else release
        env = alpha*env+(1-alpha)*level
        gain = (env/threshold)**(1/ratio-1) if env > threshold else 1.
        out[n] = gain
    return out


def amp_stage(y, config):
    """One shared amp, with instantaneous gain attribution to source stems.

    Summing the stems equals applying the nonlinear stage to their sum.
    Distortion attribution isn't a unique physical observable.
    """
    a = config['amp']
    mono = y.ndim == 1
    y = np.atleast_2d(y)
    samples = y.shape[1]
    asym = float(a.get('asymmetry', 0.0))
    # Oversampling puts most new saturation harmonics below the output Nyquist.
    if a['drive'] > 0:
        z = resample_poly(y, 4, 1, axis=1)
        drive = a['drive']; total = z.sum(axis=0)
        gain = np.ones_like(total)
        nonzero = abs(total) > 1e-20
        if asym == 0.0:
            gain[nonzero] = np.tanh(drive*total[nonzero])/(drive*total[nonzero])
        else:
            # Gentle even-harmonic tube warmth with exact zero-bias DC offset removal
            # via multiplicative gain attribution (preserves linear stem summation).
            u = drive * total[nonzero]
            shaped = (np.tanh(u + asym) - math.tanh(asym)) / (1.0 - math.tanh(asym) ** 2)
            gain[nonzero] = shaped / u
        y = resample_poly(z*gain, 1, 4, axis=1)[:,:samples]
    hp_hz = float(a.get('highpass_hz', 28.0))
    y = sosfilt(butter(2, hp_hz, 'highpass', fs=SR, output='sos'), y, axis=1)
    if abs(a.get('cab_resonance_db', 0.0)) > 1e-9:
        y = sosfilt(_peaking_eq_sos(a.get('cab_resonance_hz', 85.0), a.get('cab_resonance_q', 1.1), a['cab_resonance_db'], SR), y, axis=1)
    y = sosfilt(butter(2, a['cab_hz'], fs=SR, output='sos'), y, axis=1)
    if a['compressor_ratio'] > 1:
        gain = _compress_gains(y.sum(axis=0), 10**(a['compressor_threshold_db']/20), a['compressor_ratio'],
                      math.exp(-1/(SR*a['attack_ms']/1000)), math.exp(-1/(SR*a['release_ms']/1000)))
        y *= gain
    return y[0] if mono else y


def open_harmonic(f, open_hz, stiffness):
    """Which harmonic of the open string, as a real number, rings at each frequency.

    A stiff string's partials stretch as h*sqrt(1 + stiffness*h*h), so a wave of
    frequency f is longer than on a limp one. Half of the result is the number
    of its wavelengths along the open string, at every fret.
    """
    g = np.asarray(f)/open_hz*math.sqrt(1+stiffness)
    return g*np.sqrt(2/(1+np.sqrt(1+4*stiffness*g*g)))


def _stiff_pluck(pulse, position, comb, open_hz, stiffness, reach):
    """A pluck and its reflection from the bridge, on a string whose high partials travel faster.

    comb is how completely the reflection cancels the partials with a node under
    the finger: 1 for a point that lets go at once, 0 for none of it.
    """
    size = 512+math.ceil(SR/open_hz/2)
    f = np.fft.rfftfreq(4096, 1/SR)
    back = 1-comb*np.exp(-2j*np.pi*open_harmonic(f, open_hz, stiffness)*position)
    return np.pad(np.fft.irfft(np.fft.rfft(pulse, 4096)*back, 4096)[:size], (0, reach-size))


def _stiff_pickup(y, p, open_hz, stiffness):
    """The pickups' sum of a stiff string's standing waves, each read at its own place."""
    n = next_fast_len(len(y)+4096, real=True)
    f = np.fft.rfftfreq(n, 1/SR)
    waves = np.pi*open_harmonic(f, open_hz, stiffness)
    heard = sum(weight*np.sin(waves*position)*np.exp(-.5*(2*np.pi*f*_APERTURE_SIGMA*aperture/open_hz)**2)
                for position, aperture, weight in zip(p['position'], p['aperture'], p['weight']))
    lag = np.exp(-1j*np.pi*f*max(p['position'])/open_hz)
    return irfft(rfft(y, n)*2j*heard*lag, n)[:len(y)]


def _delayed(y, delay):
    integer = int(delay); fraction = delay-integer
    out = np.zeros_like(y)
    if integer < len(y):
        out[integer:] += (1-fraction)*y[:len(y)-integer]
    if integer+1 < len(y):
        out[integer+1:] += fraction*y[:len(y)-integer-1]
    return out


def render(events, seconds, owners=1, config=None):
    """11-column shared-string events; kinds 0 pluck, 1 off, 2 slide,
    3 hammer, 4 pull, 5 hand-damp, 6 ghost, 7 palm-muted pluck.

    Column 9 on attacks: 0 finger / 1 pick; column 8: pluck position override.
    Every note-off damps, including open strings. Tokens protect replacements.
    A slide targets a held token; hammer/pull transfer a held string to a new
    token. Callers must provide held sources for legato and explicit releases.
    """
    c = config or load_config()
    if not math.isfinite(seconds) or seconds < 0 or not isinstance(owners,int) or owners < 1:
        raise ValueError('invalid render dimensions')
    rows = np.asarray(events,float).reshape(-1,11).copy()
    if not np.all(np.isfinite(rows)):
        raise ValueError('events must be finite')
    for r in rows:
        if r[0] < 0 or r[1] not in range(8) or r[2] not in range(4) or r[3] not in range(owners) or not 0 <= r[5] <= 127 or r[6] < 0 or r[7] not in (0,1) or r[10] < 0 or r[10] != round(r[10]):
            raise ValueError('invalid bass event')
        if r[1] in (0,2,3,4,6,7):
            assign_string(r[4],c,int(r[2])+1)
        if r[1] in (0,3,4,6,7) and r[9] not in (0,1):
            raise ValueError('attack hardness is 0 finger / 1 pick')
    rows = rows[np.argsort(rows[:,0],kind='stable')]
    s,x,e = c['strings'], c['excitation'], c['engine']
    v_corner_exp = float(x.get('velocity_corner_exponent', 0.0))
    thump_gain = float(x.get('thump_gain', 0.0))
    thump_hz = float(x.get('thump_hz', 85.0))
    thump_ms = float(x.get('thump_ms', 18.0))
    opens_hz = 440*2**((np.array(s['open_midi'],float)-69)/12)
    stiffness = s.get('stiffness')
    reach = 512 if stiffness is None else 512+math.ceil(SR/min(opens_hz)/2)
    expanded, pulses, noises = [], [], np.zeros((owners*4,round(seconds*SR)))
    thumps = np.zeros((owners, round(seconds*SR))) if thump_gain > 0 else None
    for r in rows:
        r = r.copy()
        lane = int(r[2]); raw_owner = int(r[3]); owner = raw_owner*4+lane
        r[3] = owner
        pulse = np.zeros(reach)
        if r[1] in (0,3,4,6,7):
            kind = int(r[1])
            rng = np.random.default_rng(np.random.SeedSequence([e['seed'],int(r[10]),lane,owner]))
            r[8] = (r[8] or x['position'])*rng.uniform(1-x['jitter'],1+x['jitter'])
            if not 0 < r[8] < .5:
                raise ValueError('pluck position must be 0..0.5 exclusive')
            width = x['pick_ms'] if r[9] else x['finger_ms']
            pole = math.exp(-2/(SR*width/1000))
            amp = (r[5]/127)**x['velocity_exponent']
            amp *= .28 if kind == 3 else .4 if kind == 4 else .16 if kind == 6 else 1.
            cutoff = x['lowpass_hz']*(1.8 if r[9] else 1.)
            if v_corner_exp > 0.0:
                cutoff *= (max(r[5], 1.0)/127.0)**v_corner_exp
            alpha = 1-math.exp(-2*math.pi*min(cutoff,20000)/SR)
            pulse = amp*lfilter([alpha],[1,-(1-alpha)], (1-pole)*pole**np.arange(512))
            if stiffness is not None:
                pulse = _stiff_pluck(pulse, r[8], x.get('pluck_comb', 1.), opens_hz[lane], stiffness[lane], reach)
            length = 960 if kind == 6 else 192
            burst = lfilter([1,-1],[1,-.75],rng.normal(size=length))*np.exp(-np.arange(length)/(160 if kind == 6 else 35))
            burst /= max(np.sqrt(np.sum(burst**2)),1e-12)
            on = int(r[0]); end = min(noises.shape[1],on+length)
            if end > on:
                noises[owner,on:end] += burst[:end-on]*x['noise']*amp*(5 if kind == 6 else 1)
            if thumps is not None and kind in (0, 7):
                tlen = min(round(thump_ms * 6.0 * SR / 1000.0), thumps.shape[1] - on)
                if tlen > 0:
                    tt = np.arange(tlen, dtype=np.float64) / SR
                    tau = thump_ms / 1000.0
                    # Damped thumb/felt-pick low-body knock (starts at 0, blooms in ~2 ms)
                    th = np.sin(2.0 * math.pi * thump_hz * tt) * (1.0 - np.exp(-tt / 0.0025)) * np.exp(-tt / tau)
                    th /= max(np.sqrt(np.sum(th * th)), 1e-12)
                    thumps[raw_owner, on:on+tlen] += th * thump_gain * amp
            if kind in (6,7):
                r[1] = 0
                damp = r.copy(); damp[0] += round((.006 if kind == 6 else .025)*SR)
                damp[1] = 1; damp[9] = .018 if kind == 6 else .13
                expanded.append(damp); pulses.append(np.zeros(reach))
        elif r[1] == 1:
            r[9] = s['release_t60']
        expanded.append(r); pulses.append(pulse)
    rows = np.array(expanded,float).reshape(-1,11)
    pulses = np.array(pulses,float).reshape(-1,reach)
    order = np.argsort(rows[:,0],kind='stable'); rows,pulses = rows[order],pulses[order]
    stages = np.asarray(s['dispersion_stages'], dtype=float) if 'dispersion_stages' in s else np.zeros((4,3))
    frac_pluck = bool(x.get('fractional_pluck', False))
    audio = _render(rows,pulses,round(seconds*SR),owners*4,SR,np.array(s['open_midi'],float),
        np.full(4,4.),np.zeros(4),np.full(4,s['dispersion']),s['release_t60'],s['choke_t60'],
        1-math.exp(-1/(s['pitch_smoothing_ms']*SR/1000)),0.,0.,
        np.zeros(0),np.zeros(0),np.zeros(0),np.zeros(0),0.,1.,1.,1e-18,
        _bank(json.dumps(s,sort_keys=True)),stages,fractional_pluck=frac_pluck,reflected=stiffness is not None)
    audio += noises
    out = np.zeros((owners,audio.shape[1]))
    p = c['pickup']
    ap_mode = p.get('aperture_mode', 'boxcar')
    furthest = max(p['position'])
    for owner in range(owners):
        for lane in range(4):
            y = audio[owner*4+lane]
            period = SR/(440*2**((s['open_midi'][lane]-69)/12))
            if stiffness is not None:
                out[owner] += _stiff_pickup(y, p, opens_hz[lane], stiffness[lane])/sum(p['weight'])
                continue
            pickup = np.zeros_like(y)
            for position, aperture, weight in zip(p['position'],p['aperture'],p['weight']):
                # Fixed bridge distance means a fixed time separation on each
                # string; its comb moves in harmonic number with the fret.
                delay = position*period
                diff = y - _delayed(y, delay)
                # A wave passes a pickup as long before the bridge as after it,
                # so two pickups hear every standing wave at the same moment.
                if position < furthest:
                    diff = _delayed(diff, (furthest*period-delay)/2)
                if ap_mode == 'gaussian':
                    pickup += weight*_aperture_smooth(diff, aperture*period)
                else:
                    width = max(1,round(aperture*period))
                    pickup += weight*lfilter(np.ones(width)/width,[1],diff)
            out[owner] += pickup/sum(p['weight'])
    if 'resonant_hz' in p:
        out = _pickup_circuit(out, p, SR)
    if 'body' in c and c['body'].get('mix', 0.0) > 0.0:
        # Bridge force sum per owner drives parallel hollow-body cavity & wood plate modes.
        bridge_sum = audio.reshape(owners, 4, -1).sum(axis=1)
        out = out + _hollow_body(bridge_sum, c['body'], SR)
    if thumps is not None:
        out = out + thumps
    out = amp_stage(out*c['amp']['input_gain'],c)*e['output_gain']
    return _output_guard(out,.85,.98)


def note(on,off,pitch,velocity,string,token,kind=0,hardness=0,owner=0):
    if not 0 <= on < off or not 1 <= velocity <= 127:
        raise ValueError('note needs positive duration and velocity 1..127')
    return [[round(on*SR),kind,string-1,owner,pitch,velocity,.008*SR,1,0,hardness,token],
            [round(off*SR),1,string-1,owner,0,0,0,0,0,0,token]]
