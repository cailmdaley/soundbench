"""Four plucked strings, magnetic spatial taps, and a bass amp/cab.

A preset with a [frets] table gets strings that swing in two planes and strike
their frets (models.fretted_string). Any other preset gets waveguide strings.

The string loop and contractive frequency-dependent losses are shared with
models.guitar. Pickup taps are a traveling-wave approximation, not a full
magnetic field or split-coil hum simulation. No recorded samples enter render.
"""
import math
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import butter, lfilter, resample_poly, sosfilt
from soundbench.scripts.models.banjo import _render, _output_guard
from soundbench.scripts.models import fretted_string, stiff_string
from soundbench.scripts.models.dsp import (
    aperture_smooth,
    assign_plucked_string,
    hollow_body,
    peaking_sos,
    pickup_circuit,
)
from soundbench.scripts.models.string_loss import loss_bank
from soundbench.scripts.paths import preset_path, read_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path('electric-bass')
SR = 48000
STROKE = {3: .28, 4: .4, 6: .16}      # hammer-ons, pull-offs and ghost notes against a full pluck


def load_config(path=CONFIG):
    c = read_preset(path)
    required = {'engine', 'strings', 'excitation', 'pickup', 'amp'}
    allowed = required | {'body', 'frets', 'pluck'}
    if not required <= set(c) or not set(c) <= allowed:
        raise ValueError('expected engine, strings, excitation, pickup, amp (and optional body, frets and pluck)')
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
    if ('frets' in c) != ('pluck' in c):
        raise ValueError('frets and pluck come together')
    if 'frets' in c:
        fretted_string.check(c)
        if 'body' in c and c['body'].get('mix', 0.) > 0:
            raise ValueError('strings that strike their frets drive no body')
    elif not 0 < x['finger_ms'] <= 8 or not 0 < x['pick_ms'] <= 5 or not 20 <= x['lowpass_hz'] < SR/2:
        raise ValueError('invalid excitation')
    if not 0 < x['position'] < .5 or not 0 <= x['jitter'] < .2 or x['velocity_exponent'] <= 0 or not 0 <= x['noise'] <= .1:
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
    return assign_plucked_string(pitch, config, explicit, label='four-string bass')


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
        y = sosfilt(peaking_sos(a.get('cab_resonance_hz', 85.0), a['cab_resonance_db'], a.get('cab_resonance_q', 1.1), SR), y, axis=1)
    y = sosfilt(butter(2, a['cab_hz'], fs=SR, output='sos'), y, axis=1)
    if a['compressor_ratio'] > 1:
        gain = _compress_gains(y.sum(axis=0), 10**(a['compressor_threshold_db']/20), a['compressor_ratio'],
                      math.exp(-1/(SR*a['attack_ms']/1000)), math.exp(-1/(SR*a['release_ms']/1000)))
        y *= gain
    return y[0] if mono else y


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
    reach = 512 if stiffness is None else stiff_string.pluck_reach(min(opens_hz))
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
            amp = (r[5]/127)**x['velocity_exponent']*STROKE.get(kind, 1.)
            if 'frets' not in c:
                width = x['pick_ms'] if r[9] else x['finger_ms']
                pole = math.exp(-2/(SR*width/1000))
                cutoff = x['lowpass_hz']*(1.8 if r[9] else 1.)
                if v_corner_exp > 0.0:
                    cutoff *= (max(r[5], 1.0)/127.0)**v_corner_exp
                alpha = 1-math.exp(-2*math.pi*min(cutoff,20000)/SR)
                pulse = amp*lfilter([alpha],[1,-(1-alpha)], (1-pole)*pole**np.arange(512))
                if stiffness is not None:
                    pulse = stiff_string.pluck(pulse, r[8], x.get('pluck_comb', 1.), opens_hz[lane], stiffness[lane], reach)
            length = 960 if kind == 6 else 192
            burst = lfilter([1,-1],[1,-.75],rng.normal(size=length))*np.exp(-np.arange(length)/(160 if kind == 6 else 35))
            burst /= max(np.sqrt(np.sum(burst**2)),1e-12)
            on = int(r[0]); end = min(noises.shape[1],on+length)
            if end > on:
                noises[owner,on:end] += burst[:end-on]*x['noise']*amp*(5 if kind == 6 else 'frets' not in c)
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
    p = c['pickup']
    if 'frets' in c:
        out = fretted_string.render(rows, noises.shape[1], owners, c, STROKE)+noises.reshape(owners, 4, -1).sum(1)
    else:
        rows = np.array(expanded,float).reshape(-1,11)
        pulses = np.array(pulses,float).reshape(-1,reach)
        order = np.argsort(rows[:,0],kind='stable'); rows,pulses = rows[order],pulses[order]
        stages = np.asarray(s['dispersion_stages'], dtype=float) if 'dispersion_stages' in s else np.zeros((4,3))
        frac_pluck = bool(x.get('fractional_pluck', False))
        audio = _render(rows,pulses,round(seconds*SR),owners*4,SR,np.array(s['open_midi'],float),
            np.full(4,4.),np.zeros(4),np.full(4,s['dispersion']),s['release_t60'],s['choke_t60'],
            1-math.exp(-1/(s['pitch_smoothing_ms']*SR/1000)),0.,0.,
            np.zeros(0),np.zeros(0),np.zeros(0),np.zeros(0),0.,1.,1.,1e-18,
            loss_bank(s, paired=False, min_t60=None),stages,fractional_pluck=frac_pluck,reflected=stiffness is not None)
        audio += noises
        out = np.zeros((owners,audio.shape[1]))
        ap_mode = p.get('aperture_mode', 'boxcar')
        furthest = max(p['position'])
        for owner in range(owners):
            for lane in range(4):
                y = audio[owner*4+lane]
                period = SR/(440*2**((s['open_midi'][lane]-69)/12))
                if stiffness is not None:
                    out[owner] += stiff_string.pickups(y, p, opens_hz[lane], stiffness[lane])/sum(p['weight'])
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
                        pickup += weight*aperture_smooth(diff, aperture*period, max_radius=48)
                    else:
                        width = max(1,round(aperture*period))
                        pickup += weight*lfilter(np.ones(width)/width,[1],diff)
                out[owner] += pickup/sum(p['weight'])
    if 'resonant_hz' in p:
        out = pickup_circuit(out, p, sr=SR, min_fc=150.0, default_tone_min_hz=320.0, max_tone_hz=10000.0)
    if 'body' in c and c['body'].get('mix', 0.0) > 0.0:
        # Bridge force sum per owner drives parallel hollow-body cavity & wood plate modes.
        bridge_sum = audio.reshape(owners, 4, -1).sum(axis=1)
        out = out + hollow_body(bridge_sum, c['body'], SR)
    if thumps is not None:
        out = out + thumps
    out = amp_stage(out*c['amp']['input_gain'],c)*e['output_gain']
    return _output_guard(out,.85,.98)


def note(on,off,pitch,velocity,string,token,kind=0,hardness=0,owner=0):
    if not 0 <= on < off or not 1 <= velocity <= 127:
        raise ValueError('note needs positive duration and velocity 1..127')
    return [[round(on*SR),kind,string-1,owner,pitch,velocity,.008*SR,1,0,hardness,token],
            [round(off*SR),1,string-1,owner,0,0,0,0,0,0,token]]
