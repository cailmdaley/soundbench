#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy", "numba>=0.61", "scipy"]
# ///
"""Audio and routing invariants for both physical keyboards."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import mido
ROOT=Path(__file__).resolve().parents[1] / "soundbench"
sys.path.insert(0,str(ROOT/'scripts'))
from soundbench.scripts.models import organ, electric_piano as ep, electric_piano_fit as ep_fit
from soundbench.scripts.models.keys_common import SR
from soundbench.scripts.render_keys import track_events
from soundbench.scripts.instrumentation import resolve_instruments
from soundbench.scripts.paths import preset_path


def note(p=60,v=80,t=0,off=.3):
    return {'pitch':p,'velocity':v,'time':t,'off':off}


def pitch_peak(y,hz):
    y=y[4800:38400].mean(axis=1); size=524288
    spec=abs(np.fft.rfft(y*np.hanning(len(y)),size)); freq=np.fft.rfftfreq(size,1/SR)
    ids=np.flatnonzero(abs(freq-hz)<hz*.03); i=ids[np.argmax(spec[ids])]
    a,b,c=np.log(spec[i-1:i+2]+1e-30); delta=.5*(a-c)/(a-2*b+c)
    return (i+delta)*SR/size


class KeysTests(unittest.TestCase):
    def test_wheel_gears_and_foldback(self):
        self.assertEqual(organ.wheel_frequency(69),440)
        self.assertAlmostEqual(organ.wheel_frequency(64),40*69/67*8)
        self.assertEqual(organ.wheel_frequency(126),organ.wheel_frequency(114))
        errors=[1200*np.log2(organ.wheel_frequency(p)/(440*2**((p-69)/12))) for p in range(36,97)]
        self.assertLess(max(abs(np.array(errors))),3)
        self.assertGreater(max(abs(np.array(errors))),.5)

    def test_audio_tuning(self):
        for engine in (organ,ep):
            cfg=engine.load_config()
            if engine is organ:
                cfg['leslie']['enabled']=False; cfg['drawbars']['registration']='008000000'
                cfg['contacts']['click_gain']=0
            errors=[]
            for p in (36,48,60,69,84,96):
                target=organ.wheel_frequency(p) if engine is organ else 440*2**((p-69)/12)
                y=engine.render([note(p,off=.9)],1,cfg)
                cents=1200*np.log2(pitch_peak(y,target)/target)
                self.assertLess(abs(cents),3,(engine.__name__,p,cents)); errors.append(cents)
            print(engine.__name__,'audio tuning cents:',errors)

    def test_release_seed_and_polyphony(self):
        for engine in (organ,ep):
            cfg=engine.load_config(); rows=[note(p) for p in (36,48,55,60,64,67,72,76)]
            a=engine.render(rows,2,cfg); b=engine.render(rows,2,cfg)
            self.assertTrue(np.array_equal(a,b)); self.assertTrue(np.isfinite(a).all())
            self.assertLess(abs(a).max(),1)
            self.assertGreater(np.std(a[:14400]),1e-4)
            self.assertLess(np.std(a[72000:]),np.std(a[:14400])*1e-4)
            cfg['engine']['seed']+=1
            self.assertFalse(np.array_equal(a,engine.render(rows,2,cfg)))

    def test_single_trigger(self):
        rows=[note(t=0,off=.5),note(64,t=0,off=.4),note(67,t=.2,off=.7),note(t=.8,off=1)]
        self.assertEqual([t for t,_ in organ.percussion_triggers(rows)],[0,.8])

    def test_rotor_acceleration(self):
        target=np.full(SR*4,127.)
        rates,phase=organ.rotor(target,.8,6.7,.8,SR)
        self.assertLess(rates[0],.801)
        self.assertTrue(np.all(np.diff(rates)>0))
        self.assertAlmostEqual(rates[int(.8*SR)],.8+(6.7-.8)*(1-np.exp(-1)),places=3)
        self.assertGreater(rates[-1],6.6)

    def test_organ_velocity_independent(self):
        cfg=organ.load_config()
        self.assertTrue(np.array_equal(organ.render([note(v=20)],1,cfg),organ.render([note(v=127)],1,cfg)))

    def test_velocity_continuity(self):
        cfg=ep.load_config(); rms=[]
        for v in range(1,128):
            y=ep.render([note(v=v,off=.1)],.2,cfg); rms.append(np.std(y[:4800]))
        jumps=np.diff(rms)
        self.assertLess(np.max(abs(jumps)),.035)
        self.assertGreater(rms[-1],rms[31]*2)
        self.assertTrue(np.isfinite(rms).all())
        print('Electric piano velocity max adjacent RMS change:',max(abs(jumps)))

    def test_pedal_channel_and_modes(self):
        cfg=ep.load_config(); a=ep.render([note()],1,cfg)
        b=ep.render([note()],1,cfg,[(0,64,127),(.7,64,0)])
        self.assertGreater(np.std(b[24000:28800]),np.std(a[24000:28800])*3)
        stereo=ep.render([note(off=.8)],1,cfg,[(0,92,127)])
        self.assertGreater(np.std(stereo[:,0]-stereo[:,1]),1e-3)
        self.assertEqual(ep.pedal_release(note(),[(0,64,127),(.8,64,0)],1),.8)

    def test_percussion_releases_each_key(self):
        cfg=organ.load_config(); cfg['drawbars']['registration']='000000000'
        cfg['leslie']['enabled']=False; cfg['contacts']['click_gain']=0
        cfg['percussion'].update(enabled=True,harmonic=2,fast=False,soft=False)
        y=organ.render([note(60,off=.1),note(64,off=.8)],1,cfg).mean(axis=1)[19200:33600]
        t=np.arange(len(y))/SR; win=np.hanning(len(y))
        amps=[abs(np.sum(y*win*np.exp(-2j*np.pi*organ.wheel_frequency(p)*t))) for p in (72,76)]
        self.assertLess(amps[0],amps[1]*.001)

    def test_scanner_modes_and_empty_silence(self):
        cfg=organ.load_config(); cfg['leslie']['enabled']=False
        renders=[organ.render([note(off=.8)],1,cfg,[(0,1,round(i*127/6))]) for i in range(7)]
        for i in range(1,7): self.assertGreater(np.std(renders[i]-renders[0]),1e-4)
        for engine in (organ,ep): self.assertTrue(np.all(engine.render([],1)==0))

    def test_pickup_brightness_depends_on_velocity(self):
        cfg=ep.load_config()
        ratios=[]
        for v in (40,120):
            y=ep.render([note(60,v,off=.5)],.6,cfg).mean(axis=1)[4800:19200]
            t=np.arange(len(y))/SR; f=440*2**((60-69)/12); win=np.hanning(len(y))
            amps=[abs(np.sum(y*win*np.exp(-2j*np.pi*f*k*t))) for k in (1,2,3)]
            ratios.append((amps[1]+amps[2])/amps[0])
        self.assertGreater(ratios[1],ratios[0]*2)

    def recorded_error(self,cfg):
        """Median over recorded notes of the rms dB between recorded and rendered harmonics."""
        data=json.loads((ROOT/'references/electric-piano/recorded.json').read_text()); errors=[]
        for row in data['notes']:
            hz=ep_fit.hertz(row['pitch']); usable=ep_fit.HARMONICS*hz<11000
            y=ep.render([note(row['pitch'],row['velocity'],off=3.9)],4,cfg)[:,0]
            model=ep_fit.harmonic_levels(y,hz,data['times_s'])
            recorded=np.array(row['levels_db'],dtype=float)
            errors.append(min(np.sqrt(np.mean(ep_fit._residual(recorded,model+g,usable)**2)) for g in np.arange(-10,90,.5)))
        return np.median(errors)

    def test_electric_piano_matches_recorded_harmonics(self):
        cfg=ep.load_config(); self.assertLess(self.recorded_error(cfg),2.5)
        # Pickups all centered on their tines give the octave without the fundamental.
        cfg['keys']['offset']=[.05]*len(cfg['keys']['pitch'])
        self.assertGreater(self.recorded_error(cfg),6)

    def test_electric_piano_rejects_bad_key_tables(self):
        for change in ({'pitch':[60,60]},{'swing':[1.]},{'loss':[0.]*13}):
            cfg=ep.load_config(); cfg['keys'].update(change)
            with mock.patch.object(ep,'_load',return_value=cfg), self.assertRaises(ValueError): ep.load_config()

    def test_evidence_and_probe_gates(self):
        for instrument in ('organ','electric-piano'):
            path=ROOT/f'build/{instrument}-probe/metrics.json'
            if not path.exists(): continue
            probes=json.loads(path.read_text())['probes']
            for row in probes:
                self.assertLess(row['peak'],1)
                self.assertLess(row['final_second_rms'],1e-4,row['name'])
                self.assertTrue((path.parent/(row['name']+'.mp3')).exists())
                self.assertTrue((path.parent/(row['name']+'.spec.png')).exists())
            levels={r['name']:r['preview_lufs'] for r in probes}
            pair=('pickup-rounded','pickup-bark') if instrument=='electric-piano' else ('gospel-clean','gospel-driven')
            self.assertLess(abs(levels[pair[0]]-levels[pair[1]]),.5)

    def test_invalid(self):
        for engine in (organ,ep):
            for row in (note(off=None),note(p=5),note(v=0),note(t=.4,off=.2)):
                with self.assertRaises((ValueError,TypeError)): engine.render([row],1)

    def test_midi_and_routing(self):
        midi=mido.MidiFile(); tr=mido.MidiTrack(); midi.tracks.append(tr)
        tr.extend([mido.MetaMessage('track_name',name='keys'),mido.Message('note_on',note=60,velocity=80),
                   mido.Message('note_on',note=60,velocity=90,time=20),mido.Message('note_off',note=60,time=40),
                   mido.Message('note_off',note=60,time=40)])
        for model in ('organ','electric-piano'):
            binding=resolve_instruments(midi,{'instruments':{'keys':{'model':model}}})[0]
            self.assertEqual(binding.model,model)
            rows,_=track_events(midi,0,model); self.assertLess(rows[0]['off'],rows[1]['off'])
        tr.append(mido.Message('note_on',note=61,velocity=50))
        with self.assertRaises(ValueError): track_events(midi,0,'organ')

    def test_preset_stability(self):
        rows=[note(p,127,off=.5) for p in (36,48,55,60,64,67,72,76)]
        for engine,name in ((organ,'organ'),(ep,'electric-piano')):
            for path in (ROOT/'presets'/name).glob('*.toml'):
                cfg=engine.load_config(path); y=engine.render(rows,1.5,cfg)
                self.assertTrue(np.isfinite(y).all(),path.name)
                self.assertLess(abs(y).max(),1,path.name)
                self.assertLess(np.std(y[-4800:]),1e-4,path.name)

    def test_channel_pedal_isolation(self):
        midi=mido.MidiFile(); tr=mido.MidiTrack(); midi.tracks.append(tr)
        tr.extend([mido.Message('control_change',channel=0,control=64,value=127),
                   mido.Message('note_on',channel=0,note=60,velocity=80),
                   mido.Message('note_on',channel=1,note=64,velocity=80),
                   mido.Message('note_off',channel=0,note=60,time=96),
                   mido.Message('note_off',channel=1,note=64),
                   mido.Message('control_change',channel=0,control=64,value=0,time=384)])
        notes,controls=track_events(midi,0,'electric-piano')
        releases=[]
        for row in notes:
            channel=row['channel']
            releases.append(ep.pedal_release(row,[e[:3] for e in controls if e[3]==channel],1))
        self.assertEqual(releases,[.5,.1])

    def test_manifest_render(self):
        (ROOT/'build').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'build') as td:
            td=Path(td); midi=mido.MidiFile(); tr=mido.MidiTrack(); midi.tracks.append(tr)
            tr.extend([mido.Message('note_on',note=60,velocity=80),mido.Message('note_off',note=60,time=480)])
            midi.save(td/'notes.mid')
            for model in ('organ','electric-piano'):
                manifest=td/f'test.{model}.json'
                manifest.write_text(json.dumps({'performed_midi':str(td/'notes.mid'),'jobs':[{'index':0,'output':str(td/f'{model}.wav')}]}))
                proc=subprocess.run([sys.executable,str(ROOT/'scripts/render_keys.py'),str(manifest)],capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr)
                metrics=json.loads(manifest.with_suffix('.metrics.json').read_text())
                self.assertEqual(metrics['stems']['0']['model'],model)
                self.assertLess(metrics['peak'],1)

    def test_untouched_organ_presets_byte_identical(self):
        legacy = ('default', 'clean', 'flute', 'gospel', 'hollow', 'jazz')
        rows = [
            {'pitch': 48, 'velocity': 80, 'time': 0.0, 'off': 0.8},
            {'pitch': 55, 'velocity': 80, 'time': 0.0, 'off': 0.8},
            {'pitch': 64, 'velocity': 80, 'time': 0.1, 'off': 0.9},
            {'pitch': 67, 'velocity': 80, 'time': 0.4, 'off': 1.1},
        ]
        for name in legacy:
            with self.subTest(preset=name):
                cfg = organ.load_config(preset_path('organ', name))
                self.assertEqual(cfg.get('voice', {}).get('kind', 'tonewheel'), 'tonewheel')
                self.assertNotIn('valve', cfg)
                self.assertNotIn('cabinet', cfg)
                self.assertNotIn('chorus', cfg)
                y1 = organ.render(rows, 1.8, config=cfg, controls=[(0.5, 68, 127), (0.2, 11, 100)])
                y2 = organ.render(rows, 1.8, config=cfg, controls=[(0.5, 68, 127), (0.2, 11, 100)])
                self.assertTrue(np.array_equal(y1, y2))
                self.assertTrue(np.isfinite(y1).all())
                self.assertLess(np.max(np.abs(y1)), 0.98)

    def test_layered_organ_presets_physics_and_controls(self):
        from scipy.signal import welch, butter, sosfilt

        def band_db(sig, lo, hi):
            m = sig.mean(axis=1) if sig.ndim > 1 else sig
            fq, pxx = welch(m, fs=SR, nperseg=16384)
            mask = (fq >= lo) & (fq < hi)
            return 10.0 * np.log10(np.trapezoid(pxx[mask], fq[mask]) / (np.trapezoid(pxx, fq) + 1e-30) + 1e-18)

        def partial_beating_db(mono, f0):
            # Pure-NumPy/SciPy per-partial AM depth (dB) on harmonics 1..4
            t = np.arange(len(mono)) / SR
            lp = butter(2, 12.0, 'lowpass', fs=SR, output='sos')
            mods = []
            for h in range(1, 5):
                env = np.abs(sosfilt(lp, mono * np.exp(-2j * np.pi * h * f0 * t)))
                env = env[int(0.15 * SR):-int(0.15 * SR)]
                p90, p10 = np.percentile(env, [90, 10])
                mods.append(20.0 * np.log10((p90 + 1e-12) / (p10 + 1e-12)))
            return float(np.mean(mods))

        chord = [note(p, 86, 0.0, 0.8) for p in (43, 50, 55, 59, 62, 67)]
        for name in ('band', 'combo', 'harmonium'):
            with self.subTest(preset=name):
                cfg = organ.load_config(preset_path('organ', name))
                a = organ.render(chord, 1.8, cfg)
                b = organ.render(chord, 1.8, cfg)
                self.assertTrue(np.array_equal(a, b))
                self.assertTrue(np.isfinite(a).all())
                self.assertLess(np.max(np.abs(a)), 0.92)
                self.assertLess(np.std(a[-4800:]), 1e-4)
                # Genuine stereo cabinet air (not thin mono pinprick)
                mid = a[:int(0.8 * SR)].mean(axis=1)
                side = 0.5 * (a[:int(0.8 * SR), 0] - a[:int(0.8 * SR), 1])
                sm_db = 10.0 * np.log10((np.mean(side ** 2) + 1e-20) / (np.mean(mid ** 2) + 1e-20))
                self.assertGreater(sm_db, -13.5, (name, sm_db))
                # Low-end foundation weight (40-160 Hz) of the amplified organs
                if name != 'harmonium':
                    self.assertGreater(band_db(a[:int(0.8 * SR)], 40.0, 160.0), -8.0, name)
                # CC11 swell lowers level cleanly
                quiet = organ.render(chord, 1.8, cfg, controls=[(0.0, 11, 35)])
                self.assertLess(np.std(quiet[:28800]), np.std(a[:28800]) * 0.5)
                # Polyphonic nonlinear intermodulation glue (chord != linear sum of single notes)
                c3 = [note(p, 86, 0.0, 0.6) for p in (43, 55, 62)]
                y_sum = organ.render(c3, 1.0, cfg)
                y_lin = sum(organ.render([n], 1.0, cfg) for n in c3)
                self.assertGreater(np.std(y_sum - y_lin), 0.05 * np.std(y_sum), name)
                # Tuning accuracy (disable vibrato/scatter/chorus/leslie for pure pitch check)
                c_tune = copy.deepcopy(cfg)
                c_tune['voice']['vibrato_cents'] = 0.0
                c_tune['voice']['tuning_scatter_cents'] = 0.0
                c_tune['voice']['pitch_sag_cents'] = 0.0
                c_tune['chorus'] = {'wet': 0.0, 'depth': 0.0}
                c_tune['cabinet'] = {'kind': 'none'}
                c_tune['leslie']['enabled'] = False
                for p in (48, 60, 72):
                    target = 440.0 * 2.0 ** ((p - 69) / 12)
                    y_p = organ.render([note(p, 80, 0.0, 0.9)], 1.0, c_tune)
                    cents = 1200.0 * np.log2(pitch_peak(y_p, target) / target)
                    self.assertLess(abs(cents), 5.0, (name, p, cents))

        # Band CC68 Leslie slow/fast ramp changes audio cleanly and holds deep 40-80 Hz weight
        c_band = organ.load_config(preset_path('organ', 'band'))
        y_slow = organ.render(chord, 2.2, c_band, controls=[(0.0, 68, 0)])
        y_fast = organ.render(chord, 2.2, c_band, controls=[(0.0, 68, 127)])
        self.assertGreater(np.std(y_fast - y_slow), 0.02)
        self.assertGreater(band_db(y_slow[:int(0.8 * SR)], 40.0, 80.0), -8.5)

        # Combo CC1 modulation changes waveform
        c_combo = organ.load_config(preset_path('organ', 'combo'))
        y_vib_off = organ.render([note(60, 80, 0.0, 0.9)], 1.1, c_combo, controls=[(0.0, 1, 0)])
        y_vib_on = organ.render([note(60, 80, 0.0, 0.9)], 1.1, c_combo, controls=[(0.0, 1, 100)])
        self.assertGreater(np.std(y_vib_on - y_vib_off), 1e-2)

        # The harmonium's 16' and 8' reeds beat where their partials meet
        c_harm = organ.load_config(preset_path('organ', 'harmonium'))
        held_h = organ.render([note(60, 80, 0.0, 2.2)], 2.5, c_harm).mean(axis=1)
        self.assertGreater(partial_beating_db(held_h[int(0.2 * SR):int(2.0 * SR)], 261.63), 1.5)

    def test_harmonium_matches_recorded_keys(self):
        # Levels in dB of the first twelve partials of the 16' reed (the even ones shared with the 8')
        # on three keys of the recorded instrument, relative to the strongest.
        recorded = {
            60: [-2, -1, -6, -1, -10, 0, -18, -10, -19, -7, -23, -10],
            72: [-9, 0, -7, -12, -14, -6, -19, -15, -21, -14, -30, -18],
            84: [-1, 0, -18, -18, -7, -3, -17, -20, -27, -16, -27, -19]}
        cfg = organ.load_config(preset_path('organ', 'harmonium'))
        off = []
        for pitch, seen in recorded.items():
            y = organ.render([note(pitch, 80, 0.0, 4.0)], 4.2, cfg)[SR:4*SR]
            power = (np.abs(np.fft.rfft(y*np.hanning(len(y))[:, None], axis=0))**2).sum(1)
            f = np.fft.rfftfreq(len(y), 1/SR)
            low = 220*2**((pitch-69)/12)
            made = np.array([10*np.log10(power[abs(f/(low*h)-1) < .012].sum()) for h in range(1, 13)])
            off.append(made-np.array(seen)-np.mean(made-np.array(seen)))
        # Partials of one reed scatter by the preset's ripple_db; the rest is the fit's error.
        self.assertLess(np.sqrt(np.mean(np.square(off))), 6.0)

    def test_harder_blown_free_reed_sounds_flatter(self):
        cfg = copy.deepcopy(organ.load_config(preset_path('organ', 'harmonium')))
        cfg['voice']['bellows_depth'] = 0.0
        # Partial 9 belongs to the 16' reed alone.
        target = 9*220*2**((60-69)/12)
        loud, soft = (pitch_peak(organ.render([note(60, 80, 0.0, 2.8)], 3.0, cfg, controls=[(0.0, 11, v)]), target)
                      for v in (127, 50))
        self.assertGreater(1200*np.log2(soft/loud), 2.0)

if __name__=='__main__':
    (ROOT/'build').mkdir(exist_ok=True)
    unittest.main()
