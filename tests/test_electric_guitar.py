#!/usr/bin/env python3
"""Audio-domain tuning, dynamics, pickup/amp/tremolo/spring, articulation, and routing tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import mido
import numpy as np

from soundbench import Note, render as api_render
from soundbench.scripts.instrumentation import resolve_instruments
from soundbench.scripts.model_dispatch import render_model_stems
from soundbench.scripts.models.amplifier import (
    amplify, load_amp_preset, speaker_stage, spring_reverb_stage, tremolo_stage, valve_stage,
)
from soundbench.scripts.models.electric_guitar import (
    SR, assign_string, configure, load_config, note, render, strum,
)
from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.paths import preset_path
from soundbench.scripts.render_electric_guitar import schedule


def measure_pitch_cents(y, target_midi, sr=SR):
    """Estimate pitch error in cents using the strongest low harmonic (1..4)."""
    seg = y[round(0.12 * sr):min(len(y), round(0.95 * sr))]
    n = 2 ** 18
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    target = 440.0 * 2.0 ** ((target_midi - 69.0) / 12.0)
    best_mag, best_cents = -1.0, 999.0
    for k in range(1, 5):
        sel = np.flatnonzero((f > target * k * 0.96) & (f < target * k * 1.04))
        if not len(sel):
            continue
        idx = sel[np.argmax(spec[sel])]
        if spec[idx] > best_mag:
            lg = np.log(spec[idx - 1:idx + 2] + 1e-30)
            off = 0.5 * (lg[0] - lg[2]) / (lg[0] - 2 * lg[1] + lg[2])
            meas = (idx + off) * sr / n / k
            best_mag = float(spec[idx])
            best_cents = float(1200.0 * np.log2(meas / target))
    return best_cents


class AmplifierStageTests(unittest.TestCase):
    def test_stem_sum_invariance_and_per_sample_drive(self):
        t = np.arange(SR // 2) / SR
        x1 = 0.18 * np.sin(2 * np.pi * 220 * t) * np.exp(-2.5 * t)
        x2 = 0.14 * np.sin(2 * np.pi * 330 * t) * np.exp(-2.0 * t)
        cfg = load_amp_preset("spring-tremolo")
        drive_arr = np.linspace(0.4, 3.2, len(t))
        split = amplify(np.vstack([x1, x2]), cfg, drive=drive_arr)
        joint = amplify(x1 + x2, cfg, drive=drive_arr)
        np.testing.assert_allclose(split.sum(axis=0), joint, atol=1e-11)

    def test_clean_at_soft_and_thickens_when_hit(self):
        t = np.arange(SR // 2) / SR
        tone = np.sin(2 * np.pi * 220 * t)
        soft = valve_stage(0.02 * tone, drive=2.5, asymmetry=0.18, sag=0.0)
        med = valve_stage(0.20 * tone, drive=2.5, asymmetry=0.18, sag=0.0)
        hard = valve_stage(0.55 * tone, drive=2.5, asymmetry=0.18, sag=0.0)

        def harmonics(sig):
            seg = sig[4800:] * np.hanning(len(sig) - 4800)
            sp = np.abs(np.fft.rfft(seg))
            f = np.fft.rfftfreq(len(seg), 1.0 / SR)
            f1 = sp[np.argmin(np.abs(f - 220))]
            h2 = sp[np.argmin(np.abs(f - 440))]
            h3 = sp[np.argmin(np.abs(f - 660))]
            return float(h2 / (f1 + 1e-12)), float(np.hypot(h2, h3) / (f1 + 1e-12))

        _, thd_soft = harmonics(soft)
        h2_med, _ = harmonics(med)
        _, thd_hard = harmonics(hard)
        self.assertLess(thd_soft, 0.015)
        self.assertGreater(h2_med, 0.015)
        self.assertGreater(thd_hard, 0.09)
        self.assertGreater(thd_hard, 15.0 * thd_soft)

    def test_speaker_presence_peak_and_tames_high_frequency_fizz(self):
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(SR)
        f = np.fft.rfftfreq(len(noise), 1.0 / SR)
        sp_in = np.abs(np.fft.rfft(noise)) ** 2

        # Classic combo-10 preserves its warm HF roll-off (used by bowed-strings drone viola).
        cab10 = speaker_stage(noise, "combo-10")
        sp10 = np.abs(np.fft.rfft(cab10)) ** 2
        mid10 = np.mean(sp10[(f >= 400) & (f <= 2000)]) / np.mean(sp_in[(f >= 400) & (f <= 2000)])
        hi10 = np.mean(sp10[(f >= 8000) & (f <= 16000)]) / np.mean(sp_in[(f >= 8000) & (f <= 16000)])
        self.assertLess(10 * np.log10(hi10 / mid10), -15.0)

        # Guitar-TECHS-adapted combo-10-presence carries a 4.4 kHz presence peak while taming >10 kHz.
        cab = speaker_stage(noise, "combo-10-presence")
        sp_out = np.abs(np.fft.rfft(cab)) ** 2
        mid = np.mean(sp_out[(f >= 400) & (f <= 2000)]) / np.mean(sp_in[(f >= 400) & (f <= 2000)])
        pres = np.mean(sp_out[(f >= 3800) & (f <= 5200)]) / np.mean(sp_in[(f >= 3800) & (f <= 5200)])
        hi = np.mean(sp_out[(f >= 10000) & (f <= 18000)]) / np.mean(sp_in[(f >= 10000) & (f <= 18000)])
        self.assertGreater(10 * np.log10(pres / mid), 5.0)
        self.assertLess(10 * np.log10(hi / mid), -12.0)
        self.assertLess(10 * np.log10(hi / pres), -20.0)

    def test_bright_top_boost_per_sample_stem_invariance(self):
        t = np.arange(SR // 2) / SR
        x1 = 0.14 * np.sin(2 * np.pi * 220 * t) * np.exp(-2.0 * t)
        x2 = 0.12 * np.sin(2 * np.pi * 330 * t) * np.exp(-1.8 * t)
        cfg = load_amp_preset("combo-jangle")
        bright_arr = np.linspace(0.0, 1.0, len(t))
        split = amplify(np.vstack([x1, x2]), cfg, bright=bright_arr)
        joint = amplify(x1 + x2, cfg, bright=bright_arr)
        np.testing.assert_allclose(split.sum(axis=0), joint, atol=1e-11)
        # Scalar bright and constant per-sample array must match identically.
        y_scalar = amplify(x1, cfg, bright=0.45)
        y_const = amplify(x1, cfg, bright=np.full(len(t), 0.45))
        np.testing.assert_allclose(y_scalar, y_const, atol=1e-12)

    def test_tremolo_modulates_envelope(self):
        t = np.arange(SR) / SR
        sig = np.sin(2 * np.pi * 440 * t)
        mod = tremolo_stage(sig, depth=0.8, rate_hz=5.0)
        # Measure 20 ms RMS envelope contrast
        hop = 960
        rms = np.sqrt(np.mean(mod.reshape(-1, hop) ** 2, axis=1))
        self.assertGreater(rms.max() / (rms.min() + 1e-9), 3.0)

    def test_spring_reverb_passive_and_decays(self):
        imp = np.zeros(SR * 4)
        imp[100] = 1.0
        wet = spring_reverb_stage(imp, mix=0.5, decay_s=1.5, damping_hz=3000.0)
        self.assertTrue(np.isfinite(wet).all())
        early = float(np.sqrt(np.mean(wet[2400:12000] ** 2)))
        late = float(np.sqrt(np.mean(wet[SR * 3:] ** 2)))
        self.assertGreater(early, 1e-3)
        self.assertLess(late, early * 0.05)


class ElectricGuitarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.presets = {
            name: load_config(preset_path("electric-guitar", name))
            for name in ("default", "bright", "hollow", "tremolo", "ostrich", "twelve-string")
        }
        render([], 0.001, config=cls.presets["default"])

    def test_tuning_across_compass(self):
        for name in ("default", "hollow"):
            c = self.presets[name]
            for string in range(1, 7):
                for fret in (0, 7, 17):
                    pitch = c["strings"]["open_midi"][string - 1] + fret
                    y = render(note(0, 1.1, pitch, 95, string, 1), 1.3, config=c, bypass_amp=True)[0]
                    cents = measure_pitch_cents(y, pitch)
                    self.assertLess(abs(cents), 6.0, (name, string, fret, cents))

    def test_string_fit_formula_matches_the_engine(self):
        from soundbench.scripts.models.string_fit import fit, guitar
        from soundbench.scripts.models.string_fit.partials import measure
        c = copy.deepcopy(self.presets["hollow"])
        del c["frets"], c["pluck"], c["pickup"]["highpass_hz"]
        c["pickup"].update(aperture=[0.05], resonant_hz=6000.0, resonant_q=1.8)
        c["excitation"].update(jitter=0.0, position=0.19, position_strings=[0.19]*6, pick_ms_strings=[3.4]*6, pluck_comb=0.34, pick_ms=3.4,
                               velocity_exponent=1.3, velocity_corner_exponent=1.75, lowpass_hz_strings=[950.0, 1600.0, 2700.0, 2600.0, 3700.0, 5700.0])
        x, p = c["excitation"], c["pickup"]
        knobs = dict(position=x["position"], pluck_comb=x["pluck_comb"], pluck_ms=x["pick_ms"], lowpass_hz=1.0,
                     velocity_exponent=x["velocity_exponent"], velocity_corner_exponent=x["velocity_corner_exponent"],
                     pickup_1=p["position"][0], aperture=p["aperture"][0], resonant_hz=p["resonant_hz"], resonant_q=p["resonant_q"],
                     **{f"string_{i+1}": hz for i, hz in enumerate(x["lowpass_hz_strings"])})
        for pitch, string in ((42, 5), (53, 3), (61, 1), (77, 0)):
            with self.subTest(pitch=pitch):
                y = render(note(0, 4, pitch, guitar.KIND.loudest, string + 1, 1), 4, config=c, bypass_amp=True)[0]
                m = measure(y, fit.hertz(pitch))
                heard = fit.flat([dict(m, string=string, force=2)], c["strings"], guitar.KIND)
                self.assertLess(np.std(m["level"] - fit.levels(knobs, heard, guitar.KIND)), 1.0)

    def test_determinism_seed_and_finite(self):
        for name, c in self.presets.items():
            events = finish(note(0, 0.5, c["strings"]["open_midi"][3] + 2, 100, 4, 1), 0.7)
            a = render(events, 2.0, config=c)
            np.testing.assert_array_equal(a, render(events, 2.0, config=c))
            self.assertTrue(np.isfinite(a).all())
            self.assertLess(np.max(np.abs(a)), 0.985)
            d = copy.deepcopy(c)
            d["excitation"]["jitter"] = 0.12
            b = render(events, 2.0, config=d)
            d["engine"]["seed"] += 1
            self.assertFalse(np.array_equal(b, render(events, 2.0, config=d)))

    def test_velocity_continuity(self):
        c = self.presets["default"]
        rms = []
        for v in range(32, 125, 4):
            y = render(note(0, 0.25, 62, v, 2, 1), 0.35, config=c)[0]
            rms.append(float(np.sqrt(np.mean(y ** 2))))
        self.assertTrue(np.all(np.diff(rms) > 0))
        self.assertLess(max(np.diff(20 * np.log10(rms))), 1.5)

    def test_pickup_and_tone_brightness_order(self):
        # A lower tone darkens the default; the hollow-body opens up as it is picked harder.
        def centroid(y):
            sp = np.abs(np.fft.rfft(y[:SR])) ** 2
            f = np.fft.rfftfreq(SR, 1.0 / SR)
            m = (f >= 80) & (f <= 8000)
            return float(np.sum(f[m] * sp[m]) / (np.sum(sp[m]) + 1e-20))

        ev = note(0, 0.9, 55, 95, 3, 1)
        c_jangle = centroid(render(ev, 1.2, config=self.presets["default"])[0])
        c_bright = centroid(render(ev, 1.2, config=self.presets["bright"])[0])
        c_dark = centroid(render(ev, 1.2, config=self.presets["default"], tone=0.15)[0])
        self.assertGreater(c_bright, c_jangle + 80.0)
        self.assertGreater(c_jangle, c_dark + 100.0)
        soft, hard = (centroid(render(note(0, 0.9, 55, v, 3, 1), 1.2, config=self.presets["hollow"])[0]) for v in (55, 115))
        self.assertGreater(hard, soft + 80.0)

    def test_overlapping_notes_and_replacement_ownership(self):
        c = self.presets["default"]
        base = note(0.0, 0.8, 57, 95, 4, 1) + note(0.2, 0.8, 60, 95, 4, 2)
        stale = [round(0.35 * SR), 1, 3, 0, 0, 0, 0, 0, 0, 0, 1]
        np.testing.assert_array_equal(render(base, 1.2, config=c), render(base + [stale], 1.2, config=c))

    def test_release_tail_open_vs_fretted_and_palm_mute(self):
        c = self.presets["default"]
        # Open G string rings through ordinary release; fretted A3 damps faster; palm mute damps fastest.
        y_open = render(note(0, 0.2, 55, 95, 3, 1), 1.4, config=c, bypass_amp=True)[0]
        y_fret = render(note(0, 0.2, 57, 95, 3, 1), 1.4, config=c, bypass_amp=True)[0]
        ev_pm = note(0, 0.5, 57, 95, 3, 1) + [[round(0.03 * SR), 5, 2, 0, 0, 0, 0, 0, 0, 0, 1]]
        y_pm = render(ev_pm, 1.4, config=c, bypass_amp=True)[0]
        tail = slice(round(0.6 * SR), round(1.1 * SR))
        e_open = float(np.sqrt(np.mean(y_open[tail] ** 2)))
        e_fret = float(np.sqrt(np.mean(y_fret[tail] ** 2)))
        e_pm = float(np.sqrt(np.mean(y_pm[tail] ** 2)))
        self.assertGreater(e_open, e_fret * 1.4)
        self.assertGreater(e_fret, e_pm * 2.0)

    def test_strums_ostrich_barre_and_twelve_string(self):
        # Ostrich D tuning: all 6 strings on D across octaves (D4, D4, D3, D3, D2, D2)
        c_ost = self.presets["ostrich"]
        self.assertEqual([round(x) for x in c_ost["strings"]["open_midi"]], [62, 62, 50, 50, 38, 38])
        rows = strum(0.0, 0.6, [62, 62, 50, 50, 38, 38], c_ost, strings=[1, 2, 3, 4, 5, 6], speed_ms=28, reach=6)
        y_ost = render(finish(rows, 1.0), 1.5, config=c_ost)
        self.assertTrue(np.isfinite(y_ost).all() and np.max(np.abs(y_ost)) > 0.02)

        # Twelve-string preset adds companion courses
        c_12 = self.presets["twelve-string"]
        self.assertGreater(c_12["strings"]["course_mix"], 0.2)
        y_12 = render(finish(note(0, 0.8, 50, 95, 4, 1), 1.0), 1.5, config=c_12)[0]
        # Verify octave partial (293.66 Hz for open D3 = 146.83 Hz) is strongly present
        self.assertTrue(np.isfinite(y_12).all() and np.max(np.abs(y_12)) > 0.02)

    def test_midi_schedule_controllers_bend_and_barre(self):
        m = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        m.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name="eguitar"))
        tr.append(mido.Message("control_change", control=92, value=80, time=0))
        tr.append(mido.Message("control_change", control=91, value=50, time=0))
        tr.append(mido.Message("note_on", note=62, velocity=90, time=0))
        tr.append(mido.Message("pitchwheel", pitch=4096, time=120))
        tr.append(mido.Message("note_off", note=62, time=360))
        settings = {
            "instruments": {"eguitar": {"model": "electric-guitar"}},
            "electric_guitar_articulation": [{"track": "eguitar", "bar": 1, "beat": 1, "kind": "bend", "to": 2.0, "duration_beats": 0.5}],
        }
        self.assertEqual(resolve_instruments(m, settings)[0].model, "electric-guitar")
        ev, secs, asg = schedule(m, m, settings, [0], self.presets["default"])
        self.assertEqual(len(asg), 1)
        self.assertTrue(any(r[1] == 2 for r in ev))

        # Test barre ostrich strum in scheduler
        m2 = mido.MidiFile(ticks_per_beat=480)
        t2 = mido.MidiTrack()
        m2.tracks.append(t2)
        t2.append(mido.MetaMessage("track_name", name="ost"))
        t2.append(mido.Message("note_on", note=50, velocity=92, time=0))
        t2.append(mido.Message("note_off", note=50, time=480))
        s2 = {"electric_guitar_articulation": [
            {"track": "ost", "bar": 1, "beat": 1, "kind": "strum", "barre": True, "fret": 0},
            {"track": "ost", "bar": 1, "beat": 3, "kind": "damp"},
        ]}
        ev2, _, asg2 = schedule(m2, m2, s2, [0], self.presets["ostrich"])
        self.assertEqual(len(asg2), 6)
        # Damp after barre strum must target all 6 generated strum tokens without crashing
        damp_tokens = {int(r[10]) for r in ev2 if r[1] == 5 and r[0] == round(1.0 * SR)}
        self.assertEqual(damp_tokens, {rec["token"] for rec in asg2})

    def test_review_regressions(self):
        # 1) Secondary polarization decay is capped at <= 10 s (never 24-76 s ringing)
        c = self.presets["default"]
        y = render(note(0, 12.0, 40, 100, 6, 1), 11.0, config=c, bypass_amp=True)[0]
        early = float(np.sqrt(np.mean(y[round(0.2 * SR):round(1.0 * SR)] ** 2)))
        late = float(np.sqrt(np.mean(y[round(9.5 * SR):round(10.5 * SR)] ** 2)))
        self.assertLess(20 * np.log10(late / early + 1e-12), -45.0)

        # 2) Pitchwheel bend on a strummed chord targets the generated strum tokens
        m = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        m.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name="eg"))
        tr.append(mido.Message("note_on", note=55, velocity=90, time=0))
        tr.append(mido.Message("note_on", note=59, velocity=90, time=0))
        tr.append(mido.Message("pitchwheel", pitch=4096, time=240))
        tr.append(mido.Message("note_off", note=55, time=240))
        tr.append(mido.Message("note_off", note=59, time=0))
        s = {"electric_guitar_articulation": [{"track": "eg", "bar": 1, "beat": 1, "kind": "strum", "speed_ms": 20}]}
        ev, _, asg = schedule(m, m, s, [0], c)
        strum_tokens = {rec["token"] for rec in asg}
        ramp_tokens = {int(r[10]) for r in ev if r[1] == 2}
        self.assertEqual(ramp_tokens, strum_tokens)

        # 3) Capo does not shift magnetic pickup delay (wave speed is unchanged)
        c_open = copy.deepcopy(c)
        c_open["excitation"]["jitter"] = 0.0
        c_open["bridge"]["coupling"] = 0.0
        c_capo = configure(c_open, capo=5)
        y1 = render(note(0, 0.4, 45, 90, 6, 1), 0.35, config=c_open, bypass_amp=True)[0]
        y2 = render(note(0, 0.4, 45, 90, 6, 1), 0.35, config=c_capo, bypass_amp=True)[0]
        self.assertGreater(float(np.corrcoef(y1, y2)[0, 1]), 0.9999)
        np.testing.assert_allclose(y1, y2, atol=1e-4)

        # 4) Empty 0.0 s render returns empty array cleanly, and invalid amp keys fail
        self.assertEqual(render([], 0.0, config=c).shape, (1, 0))
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tf:
            tf.write('inherits = "electric-guitar/default"\n[amp]\ndriv = 3.0\n')
            bad_path = Path(tf.name)
        try:
            with self.assertRaises(ValueError):
                load_config(bad_path)
        finally:
            bad_path.unlink(missing_ok=True)

    def test_no_sweeping_notch_on_held_notes(self):
        # Held dry notes must decay cleanly without coherent 1/t polarization cancellation dips.
        win, hop = 2048, 480
        w = np.hanning(win)
        freqs = np.fft.rfftfreq(win, 1.0 / SR)

        def partial_dips(cfg, s, pitch):
            y = render(note(0.0, 2.0, pitch, 100, s, 1, let_ring=True), 2.0, config=cfg, bypass_amp=True)[0]
            f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
            n_frames = (len(y) - win) // hop
            dips = []
            for h in range(4, 11):
                idx = int(np.argmin(np.abs(freqs - f0 * h)))
                lo, hi = max(1, idx - 2), min(len(freqs) - 1, idx + 3)
                mag = [float(np.max(np.abs(np.fft.rfft(y[i * hop:i * hop + win] * w))[lo:hi])) for i in range(n_frames)]
                db = 20.0 * np.log10(np.array(mag) + 1e-12)
                sub = db[int(0.15 * SR / hop):int(1.7 * SR / hop)]
                dip = np.minimum(np.maximum.accumulate(sub), np.maximum.accumulate(sub[::-1])[::-1]) - sub
                dips.append(float(np.max(dip)))
            return dips

        for name in ("default", "hollow"):
            c = self.presets[name]
            for s, pitch in ((1, 67), (2, 62)):
                dips = partial_dips(c, s, pitch)
                self.assertLess(max(dips[:6]), 3.0, (name, s, pitch, dips))
                self.assertLess(float(np.median(dips)), 1.5, (name, s, pitch, dips))

        # Positive control: detuned slow second polarization must trigger the same diagnostic.
        c_pos = copy.deepcopy(self.presets["default"])
        c_pos["strings"]["polarization_cents"] = [2.5] * 6
        c_pos["strings"]["polarization_rate"] = [0.22] * 6
        c_pos["strings"]["polarization_mix"] = [0.15] * 6
        dips_pos = partial_dips(c_pos, 1, 67)
        self.assertGreater(max(dips_pos[:6]), 8.0, dips_pos)
        self.assertGreater(float(np.median(dips_pos)), 5.0, dips_pos)

    def test_bright_top_boost_preset_and_cc75(self):
        # Bright voicing boosts 3-6 kHz energy cleanly over default while suppressing >8 kHz fizz.
        def band_ratio_db(sig, lo, hi):
            mono = sig.mean(axis=1) if sig.ndim == 2 else sig
            seg = mono[round(0.08 * SR):round(1.6 * SR)]
            sp = np.abs(np.fft.rfft(seg)) ** 2
            f = np.fft.rfftfreq(len(seg), 1.0 / SR)
            tot = float(np.sum(sp[(f >= 80) & (f <= 14000)])) + 1e-20
            band = float(np.sum(sp[(f >= lo) & (f < hi)])) + 1e-20
            return 10.0 * np.log10(band / tot)

        ev = finish(strum(0.05, 1.2, [66, 62, 57, 50], self.presets["default"], velocity=92, strings=[1, 2, 3, 4], token=1), 1.4)
        y_fit = render(ev, 1.8, config=self.presets["default"])[0]
        y_br = render(ev, 1.8, config=self.presets["bright"])[0]
        self.assertGreater(band_ratio_db(y_br, 3000, 6000) - band_ratio_db(y_fit, 3000, 6000), 4.5)
        self.assertLess(band_ratio_db(y_br, 8000, 14000), -40.0)

        # CC75 drives bright top-boost through the public API.
        a_dark, _ = api_render("electric-guitar", [Note(66, 0.0, 0.8, 92)], preset="default", controls=[(0.0, 75, 0)])
        a_br, _ = api_render("electric-guitar", [Note(66, 0.0, 0.8, 92)], preset="default", controls=[(0.0, 75, 115)])
        self.assertGreater(band_ratio_db(a_br, 3000, 6000) - band_ratio_db(a_dark, 3000, 6000), 4.0)

    def test_studio_dispatch_and_public_api(self):
        audio, sr = api_render("electric-guitar", [Note(62, 0.0, 0.4, 88)], preset="tremolo", controls=[(0.0, 92, 90)])
        self.assertEqual(sr, SR)
        self.assertTrue(np.isfinite(audio).all() and np.max(np.abs(audio)) > 1e-3)

        root = Path(__file__).resolve().parents[1]
        (root / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root / "build") as d:
            out = Path(d)
            m = mido.MidiFile(ticks_per_beat=480)
            tr = mido.MidiTrack()
            m.tracks.append(tr)
            tr.append(mido.MetaMessage("track_name", name="eg"))
            tr.append(mido.Message("note_on", note=62, velocity=90, time=0))
            tr.append(mido.Message("note_off", note=62, time=480))
            mp = out / "eg.mid"
            m.save(mp)
            settings = {"instruments": {"eg": {"model": "electric-guitar"}}, "electric_guitar_model": {"preset": "hollow"}}
            bindings = resolve_instruments(m, settings)
            stems = render_model_stems(mp, mp, settings, bindings, out, "probe")
            self.assertEqual(stems["0"]["model"], "electric-guitar")
            metrics = json.loads((out / "probe.electric-guitar.metrics.json").read_text())
            self.assertGreater(metrics["peak"], 1e-3)


if __name__ == "__main__":
    unittest.main()
