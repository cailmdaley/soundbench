"""Gear-tuned continuous tonewheels, bounced contacts, scanner line and Leslie.

Waveforms are generated, never sampled. The 91-wheel bank spans C1–F#8;
high harmonics fold back by octaves. Wheel phases are shared across keys.
"""
import math
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt, lfilter
from .keys_common import SR, ROOT, load_config as _load, validate, curve, smooth, finish
from soundbench.scripts.paths import preset_path

CONFIG = preset_path('organ')
GEARS = np.array([(85,104),(71,82),(67,73),(35,36),(69,67),(12,11),
                  (37,32),(49,40),(48,37),(11,8),(67,46),(54,35)], float)
OFFSETS = (-12, 7, 0, 12, 19, 24, 28, 31, 36)


def _peaking_sos(fc, q, gain_db, sr=SR):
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


def load_config(path=CONFIG):
    cfg = _load('organ', path)
    registration(cfg['drawbars']['registration'])
    if cfg['percussion']['harmonic'] not in (2,3):
        raise ValueError('percussion harmonic is 2 or 3')
    for k in ('fast_decay_s','slow_decay_s'):
        if not .02 <= cfg['percussion'][k] <= 5:
            raise ValueError('invalid percussion decay')
    for k in ('horn_ramp_s','drum_ramp_s'):
        if not .05 <= cfg['leslie'][k] <= 20:
            raise ValueError('invalid rotary ramp')
    if 'voice' in cfg:
        v = cfg['voice']
        if v.get('kind') not in ('tonewheel', 'combo', 'harmonium'):
            raise ValueError('voice.kind must be tonewheel, combo, or harmonium')
        for k in ('attack_s', 'release_s'):
            if k in v and not 0.001 <= float(v[k]) <= 0.5:
                raise ValueError(f'invalid voice.{k}')
        if 'lowpass_hz' in v and not 300.0 <= float(v['lowpass_hz']) <= 18000.0:
            raise ValueError('invalid voice.lowpass_hz')
        if 'highpass_hz' in v and not 15.0 <= float(v['highpass_hz']) <= 500.0:
            raise ValueError('invalid voice.highpass_hz')
        for k in ('formant_hz', 'formant_q', 'formant_db'):
            if k in v and not isinstance(v[k], list):
                raise ValueError(f'voice.{k} must be a list')
        if 'formant_hz' in v:
            if not (len(v['formant_hz']) == len(v.get('formant_q', [])) == len(v.get('formant_db', []))):
                raise ValueError('voice formant lists must have equal length')
        if 'ranks' in v:
            if not isinstance(v['ranks'], list) or not v['ranks']:
                raise ValueError('voice.ranks must be a nonempty list')
            for r in v['ranks']:
                if not -24 <= float(r['semitones']) <= 36 or not 0.0 <= float(r['gain']) <= 4.0:
                    raise ValueError('invalid voice rank')
    return cfg


def registration(value):
    text = str(value)
    if len(text) != 9 or any(c not in '012345678' for c in text):
        raise ValueError('drawbar registration needs nine digits 0–8')
    return np.array([int(c) for c in text])


def wheel_pitch(pitch):
    while pitch < 24: pitch += 12
    while pitch > 114: pitch -= 12
    return pitch


def wheel_frequency(pitch):
    pitch = wheel_pitch(pitch)
    # 1200 rpm motor, two teeth on the lowest octave, octave tooth doublings.
    return 40*GEARS[pitch%12,0]/GEARS[pitch%12,1]*2**((pitch-24)//12)


def percussion_triggers(notes):
    """A simultaneous chord triggers once; overlap prevents capacitor recharge."""
    groups = {}
    for n in notes:
        groups.setdefault(n['time'], []).append(n)
    active_until = -1
    result = []
    for t, group in sorted(groups.items()):
        if t >= active_until:
            result.append((t, group))
        active_until = max(active_until, max(n['off'] for n in group))
    return result


def scanner(y, modes, cfg):
    """Sixteen dispersive line-box taps scanned in a triangular cycle.

    First-order allpass sections approximate the LC delay-line dispersion;
    scanner contacts crossfade neighboring taps. C mixes wet and dry paths.
    """
    s = cfg['scanner']; n = len(y)
    phase = (np.arange(n)/SR*s['rate_hz']) % 1
    triangle = 1-np.abs(2*phase-1)
    result = y.copy()
    tap = y.copy()
    # Tap delays grow toward low frequencies, as in a dispersive line box.
    a = s['allpass_coefficient']
    for mode in sorted(set(modes)-{0}):
        depth = ((mode-1)%3+1)/3
        position = triangle*15*depth
        lo = position.astype(int); u = position-lo
        wet = np.zeros(n)
        tap = y.copy()
        for j in range(17):
            if j:
                tap = lfilter([a,1], [1,a], tap)
            wet += tap*(np.where(lo == j, 1-u, 0)+np.where(lo+1 == j, u, 0))
        if mode >= 4: wet = .5*(wet+y)
        mask = modes == mode
        result[mask] = wet[mask]
    return result


@njit(cache=True)
def rotor(target, slow, fast, ramp, sr):
    rates = np.empty(len(target)); phase = np.empty(len(target))
    speed = slow; angle = 0.0; a = math.exp(-1/(ramp*sr))
    for i in range(len(target)):
        speed = a*speed+(1-a)*(slow+(fast-slow)*target[i]/127)
        angle += 2*math.pi*speed/sr
        rates[i] = speed; phase[i] = angle
    return rates, phase


def leslie(y, controls, cfg):
    l = cfg['leslie']; n = len(y)
    target = curve(controls, 68, n, l['speed'])
    low = sosfilt(butter(2,l['crossover_hz'],fs=SR,output='sos'),y)
    high = y-low
    out = np.zeros((n,2)); samples = np.arange(n)
    for band, name, direction in ((high,'horn',1),(low,'drum',-1)):
        _, phase = rotor(target,l[name+'_slow_hz'],l[name+'_fast_hz'],l[name+'_ramp_s'],SR)
        phase *= direction
        radius = l[name+'_radius_m']
        for ch, mic in enumerate((-.65,.65)):
            angle = phase-mic
            delay = (l['distance_m']-radius*np.cos(angle))/343*SR
            moved = np.interp(samples-delay,samples,band,left=0,right=0)
            amplitude = 1+l[name+'_am_depth']*np.cos(angle)
            # Rearward radiation and a stationary cabinet path avoid hard nulls.
            out[:,ch] += .78*moved*amplitude+.12*band
    return out


def _reed_harmonics(f0, rolloff, even_scale, cutoff_hz, ripple_db, rng, max_h=24):
    """Band-limited harmonic numbers and unit-RMS amplitudes for a combo/free reed."""
    top = min(SR * 0.44, max(cutoff_hz * 6.0, 6000.0))
    n_h = max(1, min(max_h, int(top / max(f0, 20.0))))
    h = np.arange(1, n_h + 1, dtype=np.float64)
    a = (h ** (-rolloff)) / np.sqrt(1.0 + (h * f0 / cutoff_hz) ** 4)
    a = a * np.where((h % 2) == 0, even_scale, 1.0)
    if ripple_db > 0.0:
        a = a * (10.0 ** (rng.normal(0.0, ripple_db * 0.5, len(h)) / 20.0))
    keep = a > 1e-3 * float(np.max(a))
    h, a = h[keep], a[keep]
    norm = math.sqrt(float(np.sum(a * a)) * 0.5) + 1e-12
    return h, a / norm


def _render_reed_voice(notes, seconds, cfg, controls):
    """Render 1960s transistor combo organ (`combo`) or parlor reed organ (`harmonium`)."""
    validate(notes, seconds, controls, 36, 96)
    n = round(seconds * SR)
    if not notes:
        return np.zeros((n, 2), dtype=np.float64)
    v = cfg['voice']
    kind = v['kind']
    seed = cfg['engine']['seed']
    rng = np.random.default_rng(seed)

    # Pitch-class phases (top-octave divide-down coherence for combo; per-reed seeded for harmonium)
    pc_phases = rng.uniform(0.0, 2.0 * np.pi, 12)
    t_full = np.arange(n, dtype=np.float64) / SR

    # Active-key count trajectory for polyphonic bellows wind-chest sag and gated breath
    key_count = np.zeros(n, dtype=np.float64)
    for note in notes:
        s0 = max(0, min(n, round(note['time'] * SR)))
        s1 = max(s0, min(n, round(note['off'] * SR)))
        key_count[s0:s1] += 1.0

    # Expression / bellows swell curve (CC11)
    expr = smooth(curve(controls, 11, n, 127.0) / 127.0, 0.025)

    # Modulation (CC1): scales vibrato depth on combo or bellows breath on harmonium
    has_cc1 = any(c == 1 for _, c, _ in controls)
    cc1_scale = smooth(curve(controls, 1, n, 64.0) / 64.0, 0.02) if has_cc1 else np.ones(n, dtype=np.float64)

    # Pitch modulation trajectory (cents) and amplitude modulation trajectory
    vib_hz = float(v.get('vibrato_hz', 0.0))
    vib_cents = float(v.get('vibrato_cents', 0.0))
    vib_am = float(v.get('vibrato_am', 0.0))
    bellows_hz = float(v.get('bellows_hz', 0.0))
    bellows_depth = float(v.get('bellows_depth', 0.0))
    chest_sag = float(v.get('chest_sag', 0.0))
    pitch_sag_cents = float(v.get('pitch_sag_cents', 0.0))

    vib_phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    vib_lfo = np.sin(2.0 * np.pi * vib_hz * t_full + vib_phase0) if vib_hz > 0.0 else np.zeros(n)

    # Organic bellows pressure wave (smooth fundamental pump + subtle second-harmonic asymmetry)
    if bellows_hz > 0.0 and bellows_depth > 0.0:
        b_ph = 2.0 * np.pi * bellows_hz * t_full + float(rng.uniform(0.0, 2.0 * np.pi))
        bellows_wave = 0.78 * np.sin(b_ph) + 0.22 * np.sin(2.0 * b_ph + 0.6)
    else:
        bellows_wave = np.zeros(n)

    sag_env = smooth(np.minimum(key_count, 8.0), 0.085) * chest_sag if chest_sag > 0.0 else np.zeros(n)
    pressure = np.clip(expr * (1.0 + bellows_depth * cc1_scale * bellows_wave) - sag_env, 0.0, 1.35)

    # Cumulative phase-time integral: d(tau)/dt = 2^(cents(t)/1200)
    cents_mod = vib_cents * cc1_scale * vib_lfo
    if pitch_sag_cents > 0.0:
        # Free reeds flatten subtly when bellows pressure drops or surges under load
        cents_mod = cents_mod - pitch_sag_cents * (1.0 - np.clip(pressure, 0.2, 1.2))
    freq_mult = np.power(2.0, cents_mod / 1200.0)
    tau_full = np.cumsum(freq_mult) / SR

    am_mod = 1.0 + vib_am * cc1_scale * vib_lfo

    # Drawbar scaling (respects CC12-20 if sent; defaults to 1.0 when untouched)
    bars = registration(cfg['drawbars']['registration'])
    has_drawbar_cc = any(12 <= c <= 20 for _, c, _ in controls)
    if has_drawbar_cc:
        bar_curves = [smooth(curve(controls, 12 + j, n, b * 127.0 / 8.0), 0.005) / 127.0 for j, b in enumerate(bars)]
    else:
        bar_curves = None

    ranks = v['ranks']
    attack_s = float(v.get('attack_s', 0.004 if kind == 'combo' else 0.032))
    release_s = float(v.get('release_s', 0.022 if kind == 'combo' else 0.068))
    tuning_scatter = float(v.get('tuning_scatter_cents', 0.0))
    ripple_db = float(v.get('ripple_db', 0.0))
    stereo_width = float(v.get('stereo_width', 0.24))
    harm_attack_lag = float(v.get('harmonic_attack_lag', 0.0 if kind == 'combo' else 0.35))
    click_gain = float(cfg['contacts']['click_gain'])
    click_decay = float(cfg['contacts']['click_decay_s'])
    click_lo = float(v.get('click_lo_hz', 750.0))
    click_hi = float(v.get('click_hi_hz', 2600.0))
    breath_gain = float(v.get('breath_gain', 0.0))

    out = np.zeros((n, 2), dtype=np.float64)

    for note in sorted(notes, key=lambda x: (x['time'], x['pitch'], x['off'], x['velocity'])):
        pitch = int(note['pitch'])
        start = round(note['time'] * SR)
        off = round(note['off'] * SR)
        end = min(n, off + round(release_s * 10.0 * SR))
        if end <= start:
            continue
        length = end - start
        rel_t = np.arange(length, dtype=np.float64) / SR
        tau_seg = tau_full[start:end]

        f_key = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        # Pitch-dependent speech inertia for free reeds; crisp uniform attack for transistor combo
        key_atk = attack_s * ((261.63 / max(f_key, 45.0)) ** 0.35) if kind == 'harmonium' else attack_s
        rel_env = np.where(rel_t > (off - start) / SR,
                           np.exp(-np.maximum(rel_t - (off - start) / SR, 0.0) / release_s),
                           1.0)

        # Chromatic chest pan
        pan = stereo_width * np.clip((pitch - 60.0) / 24.0, -1.0, 1.0)
        angle = (pan + 1.0) * (math.pi / 4.0)
        g_l, g_r = math.cos(angle), math.sin(angle)

        note_sig = np.zeros(length, dtype=np.float64)
        for ri, rk in enumerate(ranks):
            semi = float(rk['semitones'])
            rk_gain = float(rk['gain'])
            if rk_gain <= 0.0:
                continue
            rk_pitch = pitch + semi
            # Classic organ foldback above C7 (MIDI 96) / below C1 (MIDI 24)
            while rk_pitch > 96:
                rk_pitch -= 12
            while rk_pitch < 24:
                rk_pitch += 12
            rs = np.random.default_rng([seed, 9101, ri, int(round(rk_pitch))])
            detune = float(rk.get('detune_cents', 0.0))
            if tuning_scatter > 0.0:
                detune += float(rs.normal(0.0, tuning_scatter))
            f0 = 440.0 * (2.0 ** ((rk_pitch - 69.0 + detune / 100.0) / 12.0))
            if f0 > SR * 0.42:
                continue

            h_nums, h_amps = _reed_harmonics(
                f0,
                float(rk.get('rolloff', 1.15)),
                float(rk.get('even_scale', 0.85)),
                float(rk.get('cutoff_hz', 2600.0)),
                ripple_db,
                rs,
                max_h=int(rk.get('max_harmonics', 22)),
            )

            # Phase origin: divide-down pitch-class lock for combo; per-reed fixed phase for harmonium
            if kind == 'combo':
                base_phase = pc_phases[int(round(rk_pitch)) % 12]
                h_phases = base_phase * h_nums
            else:
                h_phases = rs.uniform(0.0, 2.0 * np.pi, len(h_nums))

            rank_y = np.zeros(length, dtype=np.float64)
            base_ang = 2.0 * np.pi * f0 * tau_seg
            for h_k, a_k, ph_k in zip(h_nums, h_amps, h_phases):
                if h_k * f0 > SR * 0.44:
                    continue
                s_k = a_k * np.sin(h_k * base_ang + ph_k)
                if harm_attack_lag > 0.0:
                    h_atk = key_atk * (1.0 + harm_attack_lag * math.sqrt(h_k - 1.0))
                    s_k *= (1.0 - np.exp(-rel_t / max(h_atk, 1e-4)))
                rank_y += s_k

            if harm_attack_lag == 0.0:
                rank_y *= (1.0 - np.exp(-rel_t / max(key_atk, 1e-4)))

            if bar_curves is not None and 'drawbar' in rk:
                rank_y *= bar_curves[int(rk['drawbar'])][start:end] * (8.0 / max(bars[int(rk['drawbar'])], 1))
            note_sig += rk_gain * rank_y

        note_sig *= rel_env * 0.11

        # Soft mechanical key-click (combo busbar contact) or pallet air onset (harmonium)
        if click_gain > 0.0:
            rn = np.random.default_rng([seed, 4421, pitch, start])
            bp_sos = butter(2, [click_lo, min(click_hi, SR * 0.44)], 'bandpass', fs=SR, output='sos')
            for when, amt in ((start, 1.0), (off, 0.35)):
                cnt = min(round(max(click_decay * 8.0, 0.015) * SR), n - when)
                if cnt <= 0:
                    continue
                tt = np.arange(cnt, dtype=np.float64) / SR
                burst = sosfilt(bp_sos, rn.standard_normal(cnt))
                burst /= max(float(np.std(burst)), 1e-12)
                c_env = (1.0 - np.exp(-tt / 0.0008)) * np.exp(-tt / click_decay)
                cl = click_gain * amt * burst * c_env
                out[when : when + cnt, 0] += g_l * cl
                out[when : when + cnt, 1] += g_r * cl

        out[start:end, 0] += g_l * note_sig
        out[start:end, 1] += g_r * note_sig

    # Gated bellows/pallet breath noise (strictly decays to 0 when no keys are held)
    if breath_gain > 0.0:
        gate = smooth((key_count > 0.0).astype(np.float64), 0.045)
        rn_b = np.random.default_rng([seed, 7719])
        bp_b = butter(2, [240.0, 1400.0], 'bandpass', fs=SR, output='sos')
        for ch in range(2):
            wind = sosfilt(bp_b, rn_b.standard_normal(n))
            wind /= max(float(np.std(wind)), 1e-12)
            out[:, ch] += breath_gain * gate * wind

    # Apply bellows/swell louver brightness modulation & amplitude
    out *= (am_mod * pressure)[:, None]

    # Dynamic swell louver filter (brighter at high pressure/CC11, darker & warmer when quiet)
    swell_lp = float(v.get('swell_dark_hz', 0.0))
    if swell_lp > 0.0:
        dark = sosfilt(butter(1, swell_lp, 'lowpass', fs=SR, output='sos'), out, axis=0)
        bright_mix = np.clip(0.30 + 0.70 * (np.clip(pressure, 0.0, 1.15) ** 1.3), 0.0, 1.0)[:, None]
        out = dark + (out - dark) * bright_mix

    # Passive LC / wooden reed-chest formant bank + warm highpass/lowpass cabinet voicing
    hp_hz = float(v.get('highpass_hz', 45.0))
    out = sosfilt(butter(2, hp_hz, 'highpass', fs=SR, output='sos'), out, axis=0)
    for f_hz, f_q, f_db in zip(v.get('formant_hz', []), v.get('formant_q', []), v.get('formant_db', [])):
        if abs(float(f_db)) > 1e-6:
            out = sosfilt(_peaking_sos(float(f_hz), float(f_q), float(f_db), SR), out, axis=0)
    lp_hz = float(v.get('lowpass_hz', 3600.0))
    lp_order = int(v.get('lowpass_order', 3))
    out = sosfilt(butter(lp_order, min(lp_hz, SR * 0.44), 'lowpass', fs=SR, output='sos'), out, axis=0)

    # Warm transistor/wooden preamp soft saturation (also prevents dense 8-note chord clipping)
    drive = float(cfg['preamp']['drive'])
    if drive > 0.0:
        asym = float(v.get('preamp_asymmetry', 0.0))
        if abs(asym) > 1e-9:
            u = out * drive
            out = (np.tanh(u + asym) - math.tanh(asym)) / (1.0 - math.tanh(asym) ** 2) / drive
        else:
            out = np.tanh(out * drive) / drive

    if cfg['leslie']['enabled']:
        mono = out.mean(axis=1)
        out = leslie(mono, controls, cfg)
    return finish(out, cfg['engine']['output_gain'])


def render(notes, seconds, config=None, controls=()):
    cfg = config or load_config()
    if cfg.get('voice', {}).get('kind', 'tonewheel') != 'tonewheel':
        return _render_reed_voice(notes, seconds, cfg, controls)
    validate(notes,seconds,controls,36,96)
    n = round(seconds*SR); out = np.zeros(n)
    seed = cfg['engine']['seed']; rng = np.random.default_rng(seed)
    phases = np.random.default_rng(seed).uniform(0,2*np.pi,91)
    bars = registration(cfg['drawbars']['registration'])
    bar_curves = [smooth(curve(controls,12+j,n,b*127/8),.004)*8/127 for j,b in enumerate(bars)]
    enabled = curve(controls,80,n,127 if cfg['percussion']['enabled'] else 0) >= 64
    click = cfg['contacts']['click_gain']; release = cfg['contacts']['release_s']
    for note in sorted(notes,key=lambda x:(x['time'],x['pitch'],x['off'],x['velocity'])):
        start = round(note['time']*SR); off = round(note['off']*SR)
        end = min(n,off+round(release*12*SR)); t = np.arange(start,end)/SR
        env = np.ones(len(t)); r = np.arange(end-start)
        env *= np.minimum(1,r/(SR*.002))
        env *= np.exp(-np.maximum(r-(off-start),0)/(SR*release))
        for j, offset in enumerate(OFFSETS):
            p = wheel_pitch(note['pitch']+offset); hz = wheel_frequency(p)
            if hz > SR*.45: continue
            contact = round(rng.uniform(0,.0018)*SR)
            gate = np.ones(len(t)); gate[:contact] = 0
            # Alternating closed/open microcontacts settle within 3 ms.
            edge = contact; state = 1
            while edge < min(len(t),contact+round(.003*SR)):
                next_edge = min(len(t),edge+max(1,round(rng.exponential(.00018)*SR)))
                gate[edge:next_edge] = state
                state = 1-state; edge = next_edge
            e = env*smooth(gate,.00012)
            amp = np.where(bar_curves[j][start:end]>0,2**((bar_curves[j][start:end]-8)*.5),0)
            # B-3 percussion steals the ninth contact (1-foot drawbar).
            if j == 8: amp = amp*(~enabled[start:end])
            tone = np.sin(2*np.pi*hz*t+phases[p-24])
            leak_p = wheel_pitch(p+1)
            tone += cfg['tonewheels']['leakage']*np.sin(2*np.pi*wheel_frequency(leak_p)*t+phases[leak_p-24])
            out[start:end] += .075*e*amp*tone
        # Stochastic electrical contact bounce, not velocity-scaled white attack.
        for when, amount in ((start,1),(off,.45)):
            count = min(round(.012*SR),n-when)
            if count <= 0: continue
            tt = np.arange(count)/SR
            noise = rng.normal(size=count)
            noise = sosfilt(butter(1,1400,'highpass',fs=SR,output='sos'),noise)
            out[when:when+count] += click*amount*noise*np.exp(-tt/cfg['contacts']['click_decay_s'])
    pc = cfg['percussion']
    triggers = [t for t,_ in percussion_triggers(notes)]
    for note in sorted(notes,key=lambda x:(x['time'],x['pitch'])):
        start_time = max(t for t in triggers if t <= note['time'])
        start = round(note['time']*SR)
        if not enabled[min(start,n-1)]: continue
        harmonic = 3 if curve(controls,81,n,127 if pc['harmonic']==3 else 0)[start]>=64 else 2
        fast = curve(controls,82,n,127 if pc['fast'] else 0)[start]>=64
        soft = curve(controls,83,n,127 if pc['soft'] else 0)[start]>=64
        tau = pc['fast_decay_s'] if fast else pc['slow_decay_s']
        end = min(n,round(note['off']*SR)+round(release*12*SR))
        t = np.arange(start,end)/SR; age = t-start_time
        envelope = (1-np.exp(-age/.001))*np.exp(-age/tau)
        envelope *= np.exp(-np.maximum(t-note['off'],0)/release)
        envelope *= np.minimum(1,np.maximum(t-note['time'],0)/.001)
        p = wheel_pitch(note['pitch']+(12 if harmonic==2 else 19))
        out[start:end] += pc['gain']*(.55 if soft else 1)*envelope*np.sin(2*np.pi*wheel_frequency(p)*t+phases[p-24])
    modes = np.rint(curve(controls,1,n,cfg['scanner']['mode']*127/6)*6/127).astype(int)
    out = scanner(out,modes,cfg)
    expression = smooth(curve(controls,11,n,127)/127,.01)
    drive = cfg['preamp']['drive']
    out = np.tanh(out*drive)/drive*expression
    return finish(leslie(out,controls,cfg) if cfg['leslie']['enabled'] else np.column_stack((out,out)),cfg['engine']['output_gain'])
