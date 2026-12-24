"""Gear-tuned continuous tonewheels, bounced contacts, scanner line and Leslie.

A wheel's tone rises and falls slightly once per turn, because no wheel is cut
or mounted perfectly true, and the motor shaft adds a slower-wheel wobble at 20
turns a second. A closed key also carries the wheels of drawbars pushed all the
way in and a few unrelated ones. The Leslie's horn and drum turn in a small
room: each wall sees a different side of the rotor, so every partial fades on
its own as the rotor turns.

Waveforms are generated, never sampled. The 91-wheel bank spans C1–F#8;
high harmonics fold back by octaves. Wheel phases are shared across keys.
"""
import math
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt, lfilter
from .keys_common import SR, ROOT, load_config as _load, validate, curve, smooth, finish
from . import amplifier
from soundbench.scripts.paths import preset_path
import itertools

CONFIG = preset_path('organ')
GEARS = np.array([(85,104),(71,82),(67,73),(35,36),(69,67),(12,11),
                  (37,32),(49,40),(48,37),(11,8),(67,46),(54,35)], float)
OFFSETS = (-12, 7, 0, 12, 19, 24, 28, 31, 36)
LEAKS = (7, 14, 16, 21, 26, 33)   # unrelated wheels heard under a held M100 key, in semitones from it
SHAFT_HZ = 20.0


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


def _lowshelf_sos(fc, gain_db, slope=0.72, sr=SR):
    if abs(float(gain_db)) < 1e-6:
        return None
    A = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(fc) / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / 2.0 * math.sqrt(max(1e-9, (A + 1.0 / A) * (1.0 / float(slope) - 1.0) + 2.0))
    t = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) - (A - 1.0) * cw + t)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
    b2 = A * ((A + 1.0) - (A - 1.0) * cw - t)
    a0 = (A + 1.0) + (A - 1.0) * cw + t
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
    a2 = (A + 1.0) + (A - 1.0) * cw - t
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


@njit(cache=True)
def _allpass_delay(x, delay, g):
    """Unconditionally passive Schroeder allpass diffuser (|g| < 0.7)."""
    n = len(x)
    out = np.empty(n)
    buf = np.zeros(delay)
    p = 0
    for i in range(n):
        v = buf[p]
        u = x[i] - g * v
        buf[p] = u
        out[i] = v + g * u
        p += 1
        if p == delay:
            p = 0
    return out


def _wooden_cabinet_er(stereo, *, mix=0.32, lp_hz=2100.0, size=1.0, seed=1729, sr=SR):
    """Passive wooden cabinet & floor early reflections (no sampled IRs).

    Combines asymmetric stereo FIR early taps (3.5-26 ms) with two short
    prime-delay Schroeder allpass diffusers on the reflected path so the
    enclosure blooms with 3D wood air while decaying >80 dB within 140 ms.
    """
    if mix <= 1e-6 or len(stereo) == 0:
        return stereo
    n = len(stereo)
    # Warm wood absorption lowpass on cabinet interior reflections
    refl_src = sosfilt(butter(2, min(float(lp_hz), sr * 0.44), 'lowpass', fs=sr, output='sos'), stereo, axis=0)
    # Asymmetric wooden louver & floor bounce times (ms) and passive gains
    taps_l = [(3.7, 0.34), (6.1, -0.28), (9.4, 0.25), (13.2, -0.21), (17.8, 0.17), (22.9, -0.13)]
    taps_r = [(4.3, 0.34), (6.8, -0.27), (10.3, 0.24), (14.6, -0.20), (19.1, 0.16), (24.7, -0.12)]
    # Cross-feed a touch of the opposite channel for real acoustic cabinet coupling
    wet = np.zeros_like(stereo)
    for ch, taps in ((0, taps_l), (1, taps_r)):
        other = 1 - ch
        acc = np.zeros(n, dtype=np.float64)
        for ms, g in taps:
            d = max(1, round(ms * float(size) * sr / 1000.0))
            if d < n:
                acc[d:] += g * (0.72 * refl_src[:n - d, ch] + 0.28 * refl_src[:n - d, other])
        # Two short passive Schroeder diffusers (prime delays, g=0.45 -> decays >80 dB in <100 ms)
        d1 = max(31, round((4.7 if ch == 0 else 5.3) * float(size) * sr / 1000.0))
        d2 = max(47, round((7.9 if ch == 0 else 8.7) * float(size) * sr / 1000.0))
        acc = _allpass_delay(_allpass_delay(acc, d1, 0.44), d2, 0.42)
        wet[:, ch] = acc
    return stereo + float(mix) * wet


def _stereo_dispersive_chorus(stereo, controls, ch_cfg, sr=SR):
    """Dual-phase stereo dispersive allpass chorus (B-3 C3 / Lowrey symphonic celeste)."""
    wet_amt = float(ch_cfg.get('wet', 0.0))
    depth = float(ch_cfg.get('depth', 0.0))
    if wet_amt <= 1e-6 or depth <= 1e-6:
        return stereo
    n = len(stereo)
    rate_hz = float(ch_cfg.get('rate_hz', 6.2))
    a = float(ch_cfg.get('allpass_coefficient', -0.66))
    taps = int(ch_cfg.get('taps', 14))
    has_cc1 = any(c == 1 for _, c, _ in controls)
    cc1_mod = smooth(curve(controls, 1, n, 64.0) / 64.0, 0.02) if (has_cc1 and ch_cfg.get('cc1_scales', False)) else np.ones(n)
    t = np.arange(n, dtype=np.float64) / sr
    out = np.empty_like(stereo)
    for ch, ph_off in ((0, 0.0), (1, 0.35)):
        phase = (t * rate_hz + ph_off) % 1.0
        tri = 1.0 - np.abs(2.0 * phase - 1.0)
        pos = np.clip(tri * (taps - 1) * depth * cc1_mod, 0.0, taps - 1.0001)
        lo = pos.astype(np.int64)
        u = pos - lo
        wet = np.zeros(n, dtype=np.float64)
        tap = stereo[:, ch].copy()
        for j in range(taps + 1):
            if j:
                tap = lfilter([a, 1.0], [1.0, a], tap)
            w = np.where(lo == j, 1.0 - u, 0.0) + np.where(lo + 1 == j, u, 0.0)
            wet += tap * w
        out[:, ch] = (1.0 - 0.5 * wet_amt) * stereo[:, ch] + wet_amt * wet
    return out


def _valve_amp_stage(stereo, v_cfg, sr=SR):
    """4x-oversampled asymmetric tube amp + B+ rectifier sag + transformer bass bloom."""
    if not v_cfg or not v_cfg.get('enabled', True):
        return stereo
    # Pre-valve low-end transformer shelf gives chords physical 16' gravity into the tubes
    pre_bass_db = float(v_cfg.get('pre_bass_db', 0.0))
    pre_bass_hz = float(v_cfg.get('pre_bass_hz', 105.0))
    y = stereo.copy()
    if abs(pre_bass_db) > 1e-6:
        y = sosfilt(_lowshelf_sos(pre_bass_hz, pre_bass_db, slope=0.68, sr=sr), y, axis=0)
    # Process stereo channels as [2, N] owners so L and R share the same push-pull B+ sag & intermodulation!
    in_gain = float(v_cfg.get('input_gain', 1.0))
    drive = float(v_cfg.get('drive', 1.4))
    asym = float(v_cfg.get('asymmetry', 0.16))
    sag = float(v_cfg.get('sag', 0.18))
    sag_thresh = float(v_cfg.get('sag_threshold', 0.24))
    y_t = amplifier.valve_stage(
        y.T,
        input_gain=in_gain,
        drive=drive,
        asymmetry=asym,
        sag=sag,
        sag_threshold=sag_thresh,
        sag_attack_ms=float(v_cfg.get('sag_attack_ms', 12.0)),
        sag_release_ms=float(v_cfg.get('sag_release_ms', 140.0)),
        sr=sr,
    ).T
    if in_gain > 1e-6:
        y_t = y_t / (in_gain ** 0.55)
    # Optional post-transformer warmth shelf
    post_bass_db = float(v_cfg.get('transformer_bass_db', 0.0))
    post_bass_hz = float(v_cfg.get('transformer_bass_hz', 95.0))
    if abs(post_bass_db) > 1e-6:
        y_t = sosfilt(_lowshelf_sos(post_bass_hz, post_bass_db, slope=0.70, sr=sr), y_t, axis=0)
    return y_t


def _leslie122_cabinet(stereo, controls, l_cfg, cab_cfg, sr=SR):
    """Acoustic Leslie 122 rotary cabinet: 800 Hz LR4 split, 15\" birch bass drum,
    directional phenolic horn polar beamwidth + Doppler, and wooden louver reflections.
    """
    n = len(stereo)
    mono = stereo.mean(axis=1)
    # Preserve a subtle fraction of pre-Leslie stereo chorus spread in the stationary cabinet path
    stereo_diff = 0.5 * (stereo[:, 0] - stereo[:, 1])

    # True 4th-order Linkwitz-Riley crossover (two cascaded 2nd-order Butterworths -> flat sum)
    xover = float(l_cfg.get('crossover_hz', 800.0))
    lp2 = butter(2, xover, 'lowpass', fs=sr, output='sos')
    hp2 = butter(2, xover, 'highpass', fs=sr, output='sos')
    low = sosfilt(lp2, sosfilt(lp2, mono))
    high = sosfilt(hp2, sosfilt(hp2, mono))

    # 15-inch birch bass enclosure voicing (warm 105 Hz body, sub-34 Hz protection)
    bass_bump_db = float(cab_cfg.get('bass_resonance_db', 3.4))
    bass_bump_hz = float(cab_cfg.get('bass_resonance_hz', 105.0))
    low = sosfilt(butter(2, 34.0, 'highpass', fs=sr, output='sos'), low)
    if abs(bass_bump_db) > 1e-6:
        low = sosfilt(_peaking_sos(bass_bump_hz, 0.85, bass_bump_db, sr), low)
    # Off-axis bass drum shadow filter
    low_dark = sosfilt(butter(1, 320.0, 'lowpass', fs=sr, output='sos'), low)

    # Phenolic horn throat voicing (warm wooden upper-mid throat, smooth 4.6 kHz rolloff)
    horn_lp = float(cab_cfg.get('horn_lowpass_hz', 4600.0))
    horn_pres_db = float(cab_cfg.get('horn_throat_db', 2.0))
    horn_pres_hz = float(cab_cfg.get('horn_throat_hz', 1350.0))
    if abs(horn_pres_db) > 1e-6:
        high = sosfilt(_peaking_sos(horn_pres_hz, 0.90, horn_pres_db, sr), high)
    high = sosfilt(butter(3, min(horn_lp, sr * 0.44), 'lowpass', fs=sr, output='sos'), high)
    # Off-axis directional polar beamwidth filter (horn pointing into rear wooden louvers)
    horn_dark_hz = float(cab_cfg.get('horn_dark_hz', 1150.0))
    high_dark = sosfilt(butter(2, horn_dark_hz, 'lowpass', fs=sr, output='sos'), high)

    target = curve(controls, 68, n, float(l_cfg.get('speed', 0.0)))
    out = np.zeros((n, 2), dtype=np.float64)
    samples = np.arange(n, dtype=np.float64)
    dist = float(l_cfg.get('distance_m', 1.0))

    # Upper phenolic horn rotor (counter-clockwise, directional HF beaming + Doppler)
    _, h_phase = rotor(target, float(l_cfg['horn_slow_hz']), float(l_cfg['horn_fast_hz']), float(l_cfg['horn_ramp_s']), sr)
    h_rad = float(l_cfg['horn_radius_m'])
    h_am = float(l_cfg['horn_am_depth'])
    horn_gain = float(cab_cfg.get('horn_gain', 0.96))

    # Lower 15-inch bass drum rotor (clockwise, deeper mass & slower ramp)
    _, d_phase = rotor(target, float(l_cfg['drum_slow_hz']), float(l_cfg['drum_fast_hz']), float(l_cfg['drum_ramp_s']), sr)
    d_phase = -d_phase
    d_rad = float(l_cfg['drum_radius_m'])
    d_am = float(l_cfg['drum_am_depth'])
    drum_gain = float(cab_cfg.get('drum_gain', 1.08))

    mic_angles = (-0.72, 0.72)
    horn_shade = float(cab_cfg.get('horn_shade', 0.30))
    drum_shade = float(cab_cfg.get('drum_shade', 0.14))
    for ch, mic in enumerate(mic_angles):
        # Horn path: subtle acoustic polar shading + Doppler + rear louver bounce (diffuser smooths out wah-wah!)
        ang_h = h_phase - mic
        cos_h = np.cos(ang_h)
        beam_h = np.clip(0.5 * (1.0 + cos_h), 0.0, 1.0)
        h_shaped = high_dark + (high - high_dark) * ((1.0 - horn_shade) + horn_shade * beam_h)
        delay_h = (dist - h_rad * cos_h) / 343.0 * sr
        h_moved = np.interp(samples - delay_h, samples, h_shaped, left=0.0, right=0.0)
        h_amp = 0.88 + h_am * cos_h
        # Rear-louver indirect bounce from opposite angle (smooths stereo field & prevents AM pumping)
        delay_rear = (dist + 0.35 + h_rad * cos_h) / 343.0 * sr
        h_rear = np.interp(samples - delay_rear, samples, high_dark, left=0.0, right=0.0)
        horn_ch = horn_gain * (0.72 * h_moved * h_amp + 0.32 * h_rear)

        # Bass drum path: solid low-end floor with gentle rotational air
        ang_d = d_phase - mic
        cos_d = np.cos(ang_d)
        beam_d = np.clip(0.5 * (1.0 + cos_d), 0.0, 1.0)
        d_shaped = low_dark + (low - low_dark) * ((1.0 - drum_shade) + drum_shade * beam_d)
        delay_d = (dist - d_rad * cos_d) / 343.0 * sr
        d_moved = np.interp(samples - delay_d, samples, d_shaped, left=0.0, right=0.0)
        d_amp = 0.92 + d_am * cos_d
        drum_ch = drum_gain * (0.70 * d_moved * d_amp + 0.32 * low)

        sign = 1.0 if ch == 0 else -1.0
        out[:, ch] = horn_ch + drum_ch + 0.16 * sign * stereo_diff

    return _wooden_cabinet_er(
        out,
        mix=float(cab_cfg.get('er_mix', 0.34)),
        lp_hz=float(cab_cfg.get('er_lp_hz', 2200.0)),
        size=float(cab_cfg.get('er_size', 1.05)),
        sr=sr,
    )


def _combo_amp_cabinet(stereo, cab_cfg, sr=SR):
    """Vintage open-back 12\"/15\" tube combo amplifier cabinet + tight spring tank + wooden air."""
    out = stereo.copy()
    # Optional short vintage spring tank before speaker baffle (fast decay keeps tail clean)
    spring_mix = float(cab_cfg.get('spring_mix', 0.0))
    if spring_mix > 1e-6:
        out = amplifier.spring_reverb_stage(
            out.T,
            mix=spring_mix,
            decay_s=float(cab_cfg.get('spring_decay_s', 0.44)),
            damping_hz=float(cab_cfg.get('spring_damping_hz', 2600.0)),
            highpass_hz=float(cab_cfg.get('spring_highpass_hz', 210.0)),
            sr=sr,
        ).T
    # Open-back 12"/15" speaker voicing (warm cabinet resonance + smooth cone rolloff)
    speaker_spec = dict(
        highpass_hz=float(cab_cfg.get('highpass_hz', 46.0)),
        resonance_hz=float(cab_cfg.get('resonance_hz', 128.0)),
        resonance_db=float(cab_cfg.get('resonance_db', 3.6)),
        resonance_q=float(cab_cfg.get('resonance_q', 0.95)),
        mid_dip_hz=float(cab_cfg.get('mid_dip_hz', 620.0)),
        mid_dip_db=float(cab_cfg.get('mid_dip_db', -1.2)),
        mid_dip_q=float(cab_cfg.get('mid_dip_q', 0.85)),
        presence_hz=float(cab_cfg.get('presence_hz', 1850.0)),
        presence_db=float(cab_cfg.get('presence_db', 1.8)),
        presence_q=float(cab_cfg.get('presence_q', 0.95)),
        lowpass_hz=float(cab_cfg.get('lowpass_hz', 3700.0)),
        lowpass_order=int(cab_cfg.get('lowpass_order', 3)),
    )
    out = amplifier.speaker_stage(out.T, speaker=speaker_spec, sr=sr).T
    return _wooden_cabinet_er(
        out,
        mix=float(cab_cfg.get('er_mix', 0.30)),
        lp_hz=float(cab_cfg.get('er_lp_hz', 2300.0)),
        size=float(cab_cfg.get('er_size', 0.92)),
        sr=sr,
    )


def _wood_chest_cabinet(stereo, cab_cfg, sr=SR):
    """Resonant mahogany parlor reed-chest cabinet + stereo internal chamber air."""
    out = stereo.copy()
    hp = float(cab_cfg.get('highpass_hz', 44.0))
    out = sosfilt(butter(2, hp, 'highpass', fs=sr, output='sos'), out, axis=0)
    for f_hz, f_q, f_db in zip(
        cab_cfg.get('chest_hz', [165.0, 440.0, 1450.0]),
        cab_cfg.get('chest_q', [0.85, 0.90, 0.85]),
        cab_cfg.get('chest_db', [3.6, 2.0, -1.8]),
    ):
        if abs(float(f_db)) > 1e-6:
            out = sosfilt(_peaking_sos(float(f_hz), float(f_q), float(f_db), sr), out, axis=0)
    lp = float(cab_cfg.get('lowpass_hz', 2700.0))
    out = sosfilt(butter(3, min(lp, sr * 0.44), 'lowpass', fs=sr, output='sos'), out, axis=0)
    return _wooden_cabinet_er(
        out,
        mix=float(cab_cfg.get('er_mix', 0.38)),
        lp_hz=float(cab_cfg.get('er_lp_hz', 1850.0)),
        size=float(cab_cfg.get('er_size', 0.88)),
        sr=sr,
    )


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
        if v.get('kind') not in ('tonewheel', 'combo', 'harmonium', 'band'):
            raise ValueError('voice.kind must be tonewheel, combo, harmonium, or band')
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
    if 'cabinet' in cfg:
        ck = cfg['cabinet'].get('kind', 'none')
        if ck not in ('none', 'leslie122', 'combo_amp', 'wood_chest'):
            raise ValueError('cabinet.kind must be none, leslie122, combo_amp, or wood_chest')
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


def room_paths(room, source, microphone, reflection, order=2):
    """Distance, departure azimuth, horizontal share and gain of each path to a microphone."""
    rows = []
    source = np.asarray(source, float)
    for shift in itertools.product(range(-order, order+1), repeat=3):
        for flip in itertools.product((0, 1), repeat=3):
            bounces = sum(abs(a-b)+abs(a) for a, b in zip(shift, flip))
            if bounces > order: continue
            image = [(1-2*b)*x+2*a*size for a, b, x, size in zip(shift, flip, microphone, room)]
            ray = np.array(image)-source; distance = np.linalg.norm(ray)
            rows.append((distance, math.atan2(ray[1], ray[0]), math.hypot(ray[0], ray[1])/distance, reflection**bounces))
    rows = np.array(sorted(rows))
    rows[:, 3] *= rows[0, 0]/rows[:, 0]
    return rows


@njit(cache=True)
def _rotor_in_room(band, phase, paths, radius, directivity, sr):
    out = np.zeros(len(band)); c = np.cos(paths[:, 1]); s = np.sin(paths[:, 1])
    nearest = paths[0, 0]-radius
    for i in range(len(band)):
        pc = math.cos(phase[i]); ps = math.sin(phase[i]); total = 0.0
        for k in range(len(paths)):
            facing = pc*c[k]+ps*s[k]
            at = i-(paths[k, 0]-nearest-radius*paths[k, 2]*facing)/343*sr
            j = int(math.floor(at)); u = at-j
            if j < 0 or j+1 >= len(band): continue
            total += paths[k, 3]*(1+directivity*facing)*((1-u)*band[j]+u*band[j+1])
        out[i] = total
    return out


def leslie_in_room(y, controls, cfg):
    """Horn and drum turning in a shoebox room, heard by two microphones."""
    l = cfg['leslie']; n = len(y)
    target = curve(controls, 68, n, l['speed'])
    low = sosfilt(butter(2, l['crossover_hz'], fs=SR, output='sos'), y)
    source = np.array(l['room_position_m'], float); out = np.zeros((n, 2))
    for band, name, direction in ((y-low, 'horn', 1), (low, 'drum', -1)):
        _, phase = rotor(target, l[name+'_slow_hz'], l[name+'_fast_hz'], l[name+'_ramp_s'], SR)
        for ch, angle in enumerate(l['room_microphones_rad']):
            microphone = source+[l['distance_m']*math.cos(angle), l['distance_m']*math.sin(angle), .2]
            paths = room_paths(l['room_m'], source, microphone, l['room_reflection'])
            out[:, ch] += _rotor_in_room(band, direction*phase, paths, l[name+'_radius_m'], l[name+'_am_depth'], SR)
    return out


def leslie(y, controls, cfg):
    l = cfg['leslie']; n = len(y)
    if l.get('room_reflection', 0) > 0:
        return leslie_in_room(y, controls, cfg)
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
    """Render layered console (`band`), combo (`combo`), or parlor reed (`harmonium`) organs."""
    validate(notes, seconds, controls, 36, 96)
    n = round(seconds * SR)
    if not notes:
        return np.zeros((n, 2), dtype=np.float64)
    v = cfg['voice']
    kind = v['kind']
    seed = cfg['engine']['seed']
    rng = np.random.default_rng(seed)

    # Pitch-class phases (top-octave divide-down coherence for combo; per-rank seeded for band/harmonium)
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
    if pitch_sag_cents != 0.0:
        # Positive: the pitch sags with the pressure, as on an instrument whose supply droops.
        # Negative: a free reed blown harder swings wider and sounds flatter.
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
    attack_key_power = float(v.get('attack_key_power', {'harmonium': 0.35, 'band': 0.20}.get(kind, 0.0)))
    harm_attack_lag = float(v.get('harmonic_attack_lag', 0.0 if kind == 'combo' else 0.35))
    key_tilt = float(v.get('key_tilt', 0.0))
    click_gain = float(cfg['contacts']['click_gain'])
    click_decay = float(cfg['contacts']['click_decay_s'])
    click_lo = float(v.get('click_lo_hz', 750.0))
    click_hi = float(v.get('click_hi_hz', 2600.0))
    breath_gain = float(v.get('breath_gain', 0.0))
    note_scale = float(v.get('note_scale', 0.11))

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
        # Pitch-dependent speech inertia for free reeds & acoustic console pipes/reeds
        key_atk = attack_s * ((261.63 / max(f_key, 45.0 if kind == 'harmonium' else 55.0)) ** attack_key_power)
        rel_env = np.where(rel_t > (off - start) / SR,
                           np.exp(-np.maximum(rel_t - (off - start) / SR, 0.0) / release_s),
                           1.0)

        # Chromatic chest pan
        pan = stereo_width * np.clip((pitch - 60.0) / 24.0, -1.0, 1.0)
        angle = (pan + 1.0) * (math.pi / 4.0)
        g_l, g_r = math.cos(angle), math.sin(angle)

        # Gentle key-scaling cutoff factor (keeps low bass chords warm and upper notes smooth)
        oct_rel = (pitch - 60.0) / 12.0
        cut_scale = 2.0 ** (key_tilt * oct_rel) if abs(key_tilt) > 1e-6 else 1.0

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
            rank_scatter = float(rk.get('tuning_scatter_cents', tuning_scatter))
            if rank_scatter > 0.0:
                detune += float(rs.normal(0.0, rank_scatter))
            f0 = 440.0 * (2.0 ** ((rk_pitch - 69.0 + detune / 100.0) / 12.0))
            if f0 > SR * 0.42:
                continue

            rk_cut = float(np.clip(float(rk.get('cutoff_hz', 2600.0)) * cut_scale, 260.0, 9000.0))
            h_nums, h_amps = _reed_harmonics(
                f0,
                float(rk.get('rolloff', 1.15)),
                float(rk.get('even_scale', 0.85)),
                rk_cut,
                ripple_db,
                rs,
                max_h=int(rk.get('max_harmonics', 22)),
            )

            # Phase origin: divide-down pitch-class lock for combo primary ranks; per-rank phase for detuned/console/harmonium
            if kind == 'combo' and abs(float(rk.get('detune_cents', 0.0))) < 1.0:
                base_phase = pc_phases[int(round(rk_pitch)) % 12]
                h_phases = base_phase * h_nums
            else:
                h_phases = rs.uniform(0.0, 2.0 * np.pi, len(h_nums))

            rk_atk = key_atk * float(rk.get('attack_mult', 1.0))
            rank_y = np.zeros(length, dtype=np.float64)
            base_ang = 2.0 * np.pi * f0 * tau_seg
            for h_k, a_k, ph_k in zip(h_nums, h_amps, h_phases):
                if h_k * f0 > SR * 0.44:
                    continue
                s_k = a_k * np.sin(h_k * base_ang + ph_k)
                if harm_attack_lag > 0.0:
                    h_atk = rk_atk * (1.0 + harm_attack_lag * math.sqrt(h_k - 1.0))
                    s_k *= (1.0 - np.exp(-rel_t / max(h_atk, 1e-4)))
                rank_y += s_k

            if harm_attack_lag == 0.0:
                rank_y *= (1.0 - np.exp(-rel_t / max(rk_atk, 1e-4)))

            if bar_curves is not None and 'drawbar' in rk:
                rank_y *= bar_curves[int(rk['drawbar'])][start:end] * (8.0 / max(bars[int(rk['drawbar'])], 1))
            note_sig += rk_gain * rank_y

        note_sig *= rel_env * note_scale

        # Soft mechanical key-click (busbar contact) or pallet air onset (harmonium)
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

    # Optional B-3 / Lowrey harmonic percussion (CC80 or preset percussion.enabled)
    pc = cfg['percussion']
    perc_enabled = curve(controls, 80, n, 127 if pc['enabled'] else 0) >= 64
    if bool(np.any(perc_enabled)):
        triggers = [t for t, _ in percussion_triggers(notes)]
        for note in sorted(notes, key=lambda x: (x['time'], x['pitch'])):
            start_time = max(t for t in triggers if t <= note['time'])
            start = round(note['time'] * SR)
            if start >= n or not perc_enabled[min(start, n - 1)]:
                continue
            harmonic = 3 if curve(controls, 81, n, 127 if pc['harmonic'] == 3 else 0)[start] >= 64 else 2
            fast = curve(controls, 82, n, 127 if pc['fast'] else 0)[start] >= 64
            soft = curve(controls, 83, n, 127 if pc['soft'] else 0)[start] >= 64
            tau = pc['fast_decay_s'] if fast else pc['slow_decay_s']
            end = min(n, round(note['off'] * SR) + round(release_s * 10.0 * SR))
            if end <= start:
                continue
            t_seg = np.arange(start, end) / SR
            age = t_seg - start_time
            p_env = (1.0 - np.exp(-age / 0.0012)) * np.exp(-age / tau)
            p_env *= np.exp(-np.maximum(t_seg - note['off'], 0.0) / release_s)
            p_env *= np.minimum(1.0, np.maximum(t_seg - note['time'], 0.0) / 0.0012)
            p_semi = 12 if harmonic == 2 else 19
            p_f0 = 440.0 * (2.0 ** ((wheel_pitch(note['pitch'] + p_semi) - 69.0) / 12.0))
            if p_f0 < SR * 0.44:
                p_sig = pc['gain'] * (0.55 if soft else 1.0) * p_env * np.sin(2.0 * np.pi * p_f0 * t_seg)
                out[start:end, 0] += 0.707 * p_sig
                out[start:end, 1] += 0.707 * p_sig

    # Gated bellows/pallet breath noise (strictly decays to 0 when no keys are held)
    if breath_gain > 0.0:
        gate = smooth((key_count > 0.0).astype(np.float64), 0.045)
        rn_b = np.random.default_rng([seed, 7719])
        bp_b = butter(2, [float(v.get('breath_lo_hz', 200.0)), float(v.get('breath_hi_hz', 1300.0))], 'bandpass', fs=SR, output='sos')
        for ch in range(2):
            wind = sosfilt(bp_b, rn_b.standard_normal(n))
            wind /= max(float(np.std(wind)), 1e-12)
            out[:, ch] += breath_gain * gate * wind

    # Split swell taper when a valve amp is present: pre-valve pressure drives tube
    # warmth & saturation organically, while post-valve taper preserves full expressive
    # swell-shoe dynamic range even when the power stage compresses at high CC11.
    has_valve = 'valve' in cfg and cfg['valve'].get('enabled', True)
    if has_valve:
        pre_gain = np.where(pressure > 1e-6, np.power(np.maximum(pressure, 0.0), 0.65), 0.0)
        post_gain = np.where(pressure > 1e-6, np.power(np.maximum(pressure, 0.0), 0.75), 0.0)
    else:
        pre_gain = pressure
        post_gain = None
    out *= (am_mod * pre_gain)[:, None]

    # Dynamic swell louver filter (brighter at high pressure/CC11, darker & warmer when quiet)
    swell_lp = float(v.get('swell_dark_hz', 0.0))
    if swell_lp > 0.0:
        dark = sosfilt(butter(1, swell_lp, 'lowpass', fs=SR, output='sos'), out, axis=0)
        bright_mix = np.clip(0.30 + 0.70 * (np.clip(pressure, 0.0, 1.15) ** 1.3), 0.0, 1.0)[:, None]
        out = dark + (out - dark) * bright_mix

    # Passive LC / wooden chest formant voicing before chorus & amp
    hp_hz = float(v.get('highpass_hz', 40.0))
    out = sosfilt(butter(2, hp_hz, 'highpass', fs=SR, output='sos'), out, axis=0)
    for f_hz, f_q, f_db in zip(v.get('formant_hz', []), v.get('formant_q', []), v.get('formant_db', [])):
        if abs(float(f_db)) > 1e-6:
            out = sosfilt(_peaking_sos(float(f_hz), float(f_q), float(f_db), SR), out, axis=0)
    lp_hz = float(v.get('lowpass_hz', 4800.0))
    lp_order = int(v.get('lowpass_order', 3))
    out = sosfilt(butter(lp_order, min(lp_hz, SR * 0.44), 'lowpass', fs=SR, output='sos'), out, axis=0)

    # Stereo dispersive chorus / B-3 C3 scanner ensemble (thickens chords pre-amp)
    if 'chorus' in cfg:
        out = _stereo_dispersive_chorus(out, controls, cfg['chorus'], SR)

    # Tube power amplifier + B+ rectifier sag + output transformer bass bloom
    if 'valve' in cfg:
        out = _valve_amp_stage(out, cfg['valve'], SR)
        if post_gain is not None:
            out = out * post_gain[:, None]
    else:
        drive = float(cfg['preamp']['drive'])
        if drive > 0.0:
            asym = float(v.get('preamp_asymmetry', 0.0))
            if abs(asym) > 1e-9:
                u = out * drive
                out = (np.tanh(u + asym) - math.tanh(asym)) / (1.0 - math.tanh(asym) ** 2) / drive
            else:
                out = np.tanh(out * drive) / drive

    # Physical acoustic cabinet & rotary speaker stage
    cab_cfg = cfg.get('cabinet', {})
    cab_kind = cab_cfg.get('kind', 'none')
    if cab_kind == 'leslie122':
        out = _leslie122_cabinet(out, controls, cfg['leslie'], cab_cfg, SR)
    elif cab_kind == 'combo_amp':
        out = _combo_amp_cabinet(out, cab_cfg, SR)
    elif cab_kind == 'wood_chest':
        out = _wood_chest_cabinet(out, cab_cfg, SR)
    elif cfg['leslie']['enabled']:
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
    wheels = cfg['tonewheels']; closed = cfg['drawbars'].get('closed_leakage', 0.0)*bool(bars.any())
    trueness = np.random.default_rng([seed, 91])
    wobble = wheels.get('wobble', 0.0)*2**trueness.uniform(-1, 1, 91); wobble_at = trueness.uniform(0, 2*np.pi, 91)
    shaft = wheels.get('shaft_wobble', 0.0)

    def wheel(p, t):
        tone = np.sin(2*np.pi*wheel_frequency(p)*t+phases[p-24])
        if wobble[p-24] or shaft:
            turn = SHAFT_HZ*GEARS[p%12,0]/GEARS[p%12,1]
            tone *= 1+wobble[p-24]*np.sin(2*np.pi*turn*t+wobble_at[p-24])+shaft*np.sin(2*np.pi*SHAFT_HZ*t)
        return tone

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
            amp = np.where(bar_curves[j][start:end]>0,2**((bar_curves[j][start:end]-8)*.5),closed)
            # B-3 percussion steals the ninth contact (1-foot drawbar).
            if j == 8: amp = amp*(~enabled[start:end])
            out[start:end] += .075*e*amp*wheel(p, t)
        for offset in LEAKS if wheels['leakage'] else ():
            out[start:end] += .075*env*wheels['leakage']*wheel(wheel_pitch(note['pitch']+offset), t)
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
