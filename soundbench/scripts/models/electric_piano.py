"""Tine and tonebar motion through an asymmetric magnetic pickup.

The tine swings in front of a pole tip, and the flux through the coil,
1/sqrt(gap^2 + (offset - x)^2), is differentiated to voltage. A gentle strike
stays on one side of the field; a hard one crosses it twice per cycle, which
trades the fundamental for its octave and upper harmonics and gives the bark.
Displacement is measured in units of the default gap. Air and magnetic drag
grow with the swing, so a loud note settles faster than a soft one.

Each key's swing, pickup offset and losses are tables over measured keys,
interpolated between them. `scripts/models/electric_piano_fit.py` measures them.
Two-times synthesis and polyphase decimation suppress nonlinear aliasing.
"""
import math
import numpy as np
from scipy.signal import resample_poly, butter, oaconvolve, sosfilt
from .keys_common import SR, ROOT, load_config as _load, validate, curve, smooth, finish
from soundbench.scripts.paths import preset_path

CONFIG = preset_path('electric-piano')
KEY_TABLES = ('swing', 'offset', 'loss', 'drag')


def load_config(path=CONFIG):
    cfg = _load('electric-piano', path)
    keys = cfg['keys']; pitch = keys['pitch']
    if len(pitch) < 2 or any(b <= a for a, b in zip(pitch, pitch[1:])):
        raise ValueError('keys.pitch must rise and name at least two keys')
    for name in KEY_TABLES:
        if len(keys[name]) != len(pitch) or not all(math.isfinite(v) and 0 <= v <= 60 for v in keys[name]):
            raise ValueError(f'keys.{name} needs one finite value in [0, 60] for each key')
    if min(keys['swing']) <= 0 or min(keys['loss']) <= 0:
        raise ValueError('keys.swing and keys.loss must be positive')
    if not .005 <= cfg['damper']['release_s'] <= 1:
        raise ValueError('invalid damper release')
    if not .1 <= cfg['pickup']['gap'] <= 5 or not 0 < cfg['hammer']['swing'] <= 10:
        raise ValueError('invalid pickup geometry')
    voicing = cfg['pickup']['voicing_db']
    if any(not 20 <= hz <= 20000 or abs(db) > 24 for hz, db in voicing) or any(b[0] <= a[0] for a, b in zip(voicing, voicing[1:])):
        raise ValueError('pickup.voicing_db needs rising [hz, dB] pairs within 24 dB')
    if cfg['effect']['mode'] not in ('off', 'tremolo', 'stereo'):
        raise ValueError('effect mode is off, tremolo or stereo')
    return cfg


def key_state(pitch, velocity, cfg):
    """(peak swing in gaps, pickup offset, loss 1/s, drag) of one strike."""
    keys = cfg['keys']; at = lambda name: float(np.interp(pitch, keys['pitch'], keys[name]))
    swing = float(np.exp(np.interp(pitch, keys['pitch'], np.log(keys['swing']))))
    swing *= cfg['hammer']['swing']*10**(cfg['hammer']['db_per_velocity']*(velocity-100)/20)
    return swing, at('offset'), at('loss'), at('drag')


def displacement(pitch, velocity, cfg, t):
    """Tine displacement over time, in gaps, before the damper."""
    hz = 440*2**((pitch-69)/12); tine = cfg['tine']; bar = cfg['tonebar']
    swing, _, loss, drag = key_state(pitch, velocity, cfg)
    fade = np.exp(-loss*t)
    x = swing*fade/(1+drag*swing/loss*(1-fade))*np.sin(2*np.pi*hz*t)
    if bar['beat_gain']:
        # The tonebar's coupled companion beats gently against the tine.
        x += bar['beat_gain']*swing*np.exp(-loss*t)*np.sin(2*np.pi*hz*2**(bar['beat_cents']/1200)*t)
    # The tonebar assembly rocks on its rubber mounts just after the strike.
    mount = bar['mount_hz']*2**((pitch-60)/bar['mount_octave_keys'])
    mount_loss = bar['mount_loss']*2**((pitch-60)/12*bar['mount_loss_register'])
    x += bar['mount_gain']*swing*np.exp(-mount_loss*t)*np.sin(2*np.pi*mount*t)
    # A harder strike is a shorter contact, which reaches the tine's own overtones.
    bright = 10**(tine['bell_db_per_velocity']*(velocity-100)/20)
    octave = (pitch-60)/12
    for ratio, gain, tilt, rate in zip(tine['ratios'], tine['bell_gain'], tine['bell_db_per_octave'], tine['bell_loss']):
        if hz*ratio < SR*.45:
            level = gain*bright*10**(tilt*octave/20)*swing
            x += level*np.exp(-rate*2**(octave*tine['bell_loss_register'])*t)*np.sin(2*np.pi*hz*ratio*t)
    return x


def pickup_voltage(x, offset, gap, sr=SR*2):
    flux = 1/np.sqrt(gap*gap+(offset-x)**2)
    return np.diff(flux, prepend=flux[0])*sr


def voicing_filter(points, taps=1024, size=8192):
    """Minimum-phase filter through [hz, dB] points, flat beyond the ends."""
    freq = np.fft.rfftfreq(size, 1/SR)
    db = np.interp(np.log(np.maximum(freq, 1)), np.log([p[0] for p in points]), [p[1] for p in points])
    cepstrum = np.fft.irfft(db*np.log(10)/20)
    cepstrum[1:size//2] *= 2; cepstrum[size//2+1:] = 0
    return np.fft.irfft(np.exp(np.fft.rfft(cepstrum)))[:taps]


def pedal_release(note, controls, seconds):
    off = note['off']; down = False
    events = sorted(e for e in controls if e[1]==64)
    for t,_,v in events:
        if t <= off: down=v>=64
    if not down: return off
    return next((t for t,_,v in events if t>off and v<64),seconds)


def render(notes, seconds, config=None, controls=()):
    cfg = config or load_config(); validate(notes,seconds,controls,28,100)
    sr=SR*2; n=round(seconds*sr); out=np.zeros(n)
    rng=np.random.default_rng(cfg['engine']['seed'])
    for note in sorted(notes,key=lambda x:(x['time'],x['pitch'],x['off'],x['velocity'])):
        start=round(note['time']*sr); release=pedal_release(note,controls,seconds)
        end=min(n,round((release+cfg['damper']['release_s']*12)*sr))
        t=np.arange(end-start)/sr
        offset=key_state(note['pitch'],note['velocity'],cfg)[1]
        x=displacement(note['pitch'],note['velocity'],cfg,t)*(1-np.exp(-t/cfg['hammer']['attack_s']))
        rel_s=cfg['damper']['release_s']
        tau_d=min(.004,.2*rel_s)
        u_rel=np.maximum(t-(release-note['time']),0.0)
        x*=np.exp(-(u_rel-tau_d*(1.0-np.exp(-u_rel/tau_d)))/rel_s)
        voltage=pickup_voltage(x,offset,cfg['pickup']['gap'],sr)
        # Induced voltage grows with pitch as the swing shrinks, which balances the keyboard.
        voltage/=2*np.pi*440
        out[start:end]+=voltage
        when=round(release*sr)
        count=min(round(.09*sr),n-when)
        if count>0:
            tt=np.arange(count)/sr
            thump=sosfilt(butter(2,220,fs=sr,output='sos'),rng.normal(size=count))
            out[when:when+count]+=cfg['damper']['thump_gain']*(note['velocity']/127)**.5*thump*(1-np.exp(-tt/.0005))*np.exp(-tt/.018)
    drive=cfg['amp']['drive']
    out=np.tanh(out*drive)/drive
    out=resample_poly(out,1,2)[:round(seconds*SR)]
    if cfg['pickup']['voicing_db']: out=oaconvolve(out,voicing_filter(cfg['pickup']['voicing_db']))[:len(out)]
    out=sosfilt(butter(2,cfg['amp']['lowpass_hz'],fs=SR,output='sos'),out)
    e=cfg['effect']; default={'off':0,'tremolo':1,'stereo':2}[e['mode']]
    mode=np.rint(curve(controls,92,len(out),default*127/2)*2/127).astype(int)
    depth=smooth(curve(controls,93,len(out),e['depth']*127)/127,.02)
    rate=smooth(.5+curve(controls,94,len(out),(e['rate_hz']-.5)/9.5*127)/127*9.5,.02)
    phase=np.cumsum(rate)*2*np.pi/SR
    result=np.column_stack((out,out))
    for ch in range(2):
        lfo=np.sin(phase+np.where(mode==2,ch*np.pi,0))
        result[:,ch]*=np.where(mode==0,1,1-depth*.5+depth*.5*lfo)
    result*=smooth(curve(controls,11,len(out),127)/127,.01)[:,None]
    return finish(result,cfg['engine']['output_gain'])
