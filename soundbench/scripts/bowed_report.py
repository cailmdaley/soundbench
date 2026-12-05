"""The bowed fit's report: held-out real notes beside the model's, measured the same way."""
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000


def summary(m):
    """A note's measurements as JSON scalars."""
    from soundbench.scripts.bowed_fit import tilt
    if 'decays' in m:
        return dict(t60_median=float(np.median([t for _, t in m['decays']])) if m['decays'] else None,
                    partials_decaying=len(m['decays']), attack_tilt=tilt(m['frequency'], m['attack_levels']))
    return dict(hnr=m['hnr'], attack=m['attack'], tilt=tilt(m['frequency'], m['levels']), vibrato=m['vibrato'])


def _spectrogram(ax, y, title):
    from scipy.signal import spectrogram
    f, t, s = spectrogram(y, SR, nperseg=2048, noverlap=2048-240)
    db = 10*np.log10(s+1e-14)
    ax.pcolormesh(t, f, db, vmin=db.max()-80, vmax=db.max(), shading='auto', cmap='magma')
    ax.set_ylim(0, 8000)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('s')
    ax.set_ylabel('Hz')


def write(out, instrument, notes, real, model, audio, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from soundbench.scripts.bowed_fit import onset, envelope, decays, hz
    out = Path(out)
    (out/'pairs').mkdir(exist_ok=True)
    held = [n for n in notes if n['heldout'] and n['key'] in model]
    lines = [f'# {instrument}: fitted preset against held-out recordings', '',
             'Each held-out note was never used to fit. Real is the recording, model the fitted preset at the same pitch,',
             'kind, sounding duration and dynamic, both onset-aligned and measured by the same code.', '']
    if metrics.get('preset'):
        p = metrics['preset']
        lines += [f"Preset config: friction={p.get('friction')}, bite_seconds={p.get('bite_seconds')}, "
                  f"vibrato_delay={p.get('vibrato_delay')} s, vibrato_ramp={p.get('vibrato_ramp')} s, "
                  f"ripple_gain={p.get('ripple_gain')}.", '']
    env = metrics.get('envelope', {})
    if env:
        k = np.array(env['knots_hz'])
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        ax.plot(k, env['trained_db'], 'k', lw=2)
        ax.set_xscale('log')
        ax.set_xlabel('Hz')
        ax.set_ylabel('dB, 1 kHz = 0')
        ax.set_title(f'{instrument}: fitted radiation envelope (training notes)')
        fig.savefig(out/'envelope.png', dpi=120)
        plt.close(fig)
        h = env['heldout']
        lines += ['## Radiation envelope', '', '![envelope](envelope.png)', '',
                  'Held-out RMS error of partial levels (dB, each note\'s level removed):', '',
                  '| note | provisional preset | flat body | fitted, no fine structure | fitted |', '|---|---:|---:|---:|---:|']
        for key in h['after']:
            lines.append(f"| {key} | {h['before'][key]:.1f} | {h['flat_body'][key]:.1f} | {h['no_ripple'][key]:.1f} | {h['after'][key]:.1f} |")
        lines += ['| **mean** | ' + ' | '.join(f"**{np.mean(list(h[k].values())):.1f}**" for k in ('before', 'flat_body', 'no_ripple', 'after')) + ' |', '']
    loss = metrics.get('loss')
    if loss:
        lines += ['## String loss from plucked notes', '',
                  'decay_t60 at ' + ', '.join(f'{f:.0f} Hz' for f in loss['decay_hz']) + ': ' + ', '.join(f'{t:.2f} s' for t in loss['decay_t60']), '',
                  'Held-out plucked notes, median |log(T60 model / T60 real)| per note (0.1 is 10%):', '',
                  '| note | provisional | fitted |', '|---|---:|---:|']
        for key in loss['heldout_after']:
            lines.append(f"| {key} | {loss['heldout_before'][key]:.2f} | {loss['heldout_after'][key]:.2f} |")
        lines.append('')
    if metrics.get('scans'):
        lines += ['## Single-knob scans (training notes)', '']
        for name, scan in metrics['scans'].items():
            lines.append(f"- `{name}`: chose {scan['chosen']} from " + ', '.join(f'{v} ({s:.2f})' for v, s in zip(scan['values'], scan['scores'])))
        if metrics.get('dynamics'):
            d = metrics['dynamics']
            lines.append(f"- soft to loud, change in spectral tilt: real {d['real_tilt_shift_db_per_octave']:.2f} dB/oct, model {d['model_tilt_shift_db_per_octave']:.2f} "
                         f"(IQR {d['model_iqr'][0]:.2f} to {d['model_iqr'][1]:.2f}) at `dynamics_position` {d['position']}")
        lines.append('')
    lines += ['## Held-out notes', '', '| note | kind | HNR real / model (dB) | attack real / model (s) | tilt real / model (dB/oct) | vibrato real / model (Hz, cents, delay s) |',
              '|---|---|---|---|---|---|']
    for n in held:
        r, m = summary(real[n['key']]), summary(model[n['key']])
        if n['kind'] == 'pizz':
            lines.append(f"| {n['key']} | pizz | | | {r['attack_tilt']:.1f} / {m['attack_tilt']:.1f} | T60 median {r['t60_median'] or 0:.2f} / {m['t60_median'] or 0:.2f} s |")
            continue
        vib = lambda v: f"{v['rate']:.1f}, {v['depth']:.0f}, {v['delay']:.2f}" if v and not math.isnan(v['rate']) else 'none'
        lines.append(f"| {n['key']} | {n['dynamic']} | {r['hnr']:.1f} / {m['hnr']:.1f} | {r['attack']:.3f} / {m['attack']:.3f} | {r['tilt']:.1f} / {m['tilt']:.1f} | {vib(r['vibrato'])} / {vib(m['vibrato'])} |")
    lines.append('')
    for n in held:
        y_real = n['audio'][onset(n['audio']):]
        y_model = audio[n['key']][onset(audio[n['key']]):]
        length = min(len(y_real), len(y_model), 4*SR)
        y_real, y_model = y_real[:length], y_model[:length]
        sf.write(out/'pairs'/f"{n['key']}-real.wav", y_real, SR, subtype='FLOAT')
        sf.write(out/'pairs'/f"{n['key']}-model.wav", y_model, SR, subtype='FLOAT')
        fig, ax = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        _spectrogram(ax[0, 0], y_real, f"real {n['key']}")
        _spectrogram(ax[0, 1], y_model, 'model')
        r, m = real[n['key']], model[n['key']]
        if n['kind'] == 'pizz':
            for d, label in ((r['decays'], 'real'), (m['decays'], 'model')):
                if d:
                    ax[1, 0].plot(*np.array(d).T, 'o-' if label == 'real' else 's--', ms=3, label=label)
            ax[1, 0].set_xscale('log')
            ax[1, 0].set_xlabel('partial Hz')
            ax[1, 0].set_ylabel('T60 s')
            ax[1, 0].set_title('decay of each partial')
        else:
            ax[1, 0].plot(r['frequency'], r['levels']-r['levels'].max(), 'o-', ms=3, label='real')
            ax[1, 0].plot(m['frequency'], m['levels']-m['levels'].max(), 's--', ms=3, label='model')
            ax[1, 0].set_xscale('log')
            ax[1, 0].set_ylim(-70, 3)
            ax[1, 0].set_xlabel('Hz')
            ax[1, 0].set_ylabel('partial dB re strongest')
            ax[1, 0].set_title('held partials')
        ax[1, 0].legend()
        for y, label in ((y_real, 'real'), (y_model, 'model')):
            e, hop = envelope(y)
            ax[1, 1].plot(np.arange(len(e))*hop, 20*np.log10(e/e.max()+1e-9), label=f'{label} level')
        ax[1, 1].set_ylim(-60, 3)
        ax[1, 1].set_xlabel('s')
        ax[1, 1].set_ylabel('dB')
        if n['kind'] == 'arco':
            twin = ax[1, 1].twinx()
            for (t, c), label in ((r['pitch'], 'real'), (m['pitch'], 'model')):
                twin.plot(t, c-np.median(c), lw=.8, alpha=.7, label=f'{label} pitch')
            twin.set_ylabel('cents')
            twin.set_ylim(-60, 60)
        ax[1, 1].legend(loc='lower left')
        ax[1, 1].set_title('level and pitch over time')
        fig.savefig(out/f"heldout-{n['key']}.png", dpi=110)
        plt.close(fig)
        lines += [f"![{n['key']}](heldout-{n['key']}.png)", '']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
