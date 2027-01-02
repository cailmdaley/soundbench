#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Tambourine, shaker, handclaps, glockenspiel and celesta invariants."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import mido
import numpy as np
from scipy.signal import butter, sosfiltfilt

import soundbench
from soundbench.scripts.models import bars, shaken
from soundbench.scripts.render_shaken_struck import gestures, selected_config

SR = 48000
PARTICLES = ("tambourine", "shaker")
BARS = ("glockenspiel", "celesta")


def note(pitch=60, velocity=90, time=.05, off=.15):
    return dict(pitch=pitch, velocity=velocity, time=time, off=off)


def level_db(y):
    return 10*math.log10(np.mean(y**2)+1e-30)


def high_band(y):
    return sosfiltfilt(butter(4, 1500, "highpass", fs=SR, output="sos"), y)


def sounding(y, below_db=40, frame=.005):
    """Seconds the 5-ms level stays within below_db of its peak, first frame to last."""
    w = int(frame*SR)
    e = 10*np.log10(np.mean(y[:len(y)//w*w].reshape(-1, w)**2, axis=1)+1e-30)
    loud = np.flatnonzero(e > e.max()-below_db)
    return (loud[-1]-loud[0]+1)*frame


def fundamental(y, expected):
    """Strongest spectral peak within a semitone of `expected`, parabolically interpolated."""
    n = 1 << 19
    spec = np.abs(np.fft.rfft(y[:min(len(y), n)]*np.hanning(min(len(y), n)), n))
    freqs = np.fft.rfftfreq(n, 1/SR)
    band = np.flatnonzero((freqs > expected*2**(-1/12)) & (freqs < expected*2**(1/12)))
    i = band[np.argmax(spec[band])]
    a, b, c = np.log(spec[i-1:i+2])
    return freqs[i]+(a-c)/(2*(a-2*b+c))*freqs[1]


class ShakenTests(unittest.TestCase):
    def test_every_gesture_finite_audible_and_released(self):
        for instrument, keys in shaken.KEYS.items():
            c = shaken.load_config(instrument)
            for pitch in keys:
                with self.subTest(instrument=instrument, pitch=pitch):
                    y = shaken.render([note(pitch)], 2.5, c)
                    peak = np.max(abs(y))
                    self.assertTrue(np.isfinite(y).all())
                    self.assertLess(peak, 1)
                    self.assertGreater(peak, 1e-5)
                    self.assertLess(np.max(abs(y[-4800:])), peak*1e-3)

    def test_louder_with_velocity(self):
        # Across each gesture's useful velocities (its playing sheet): every one
        # sounds, and each is louder than the last.
        useful = {("tambourine", 60): (50, 100), ("tambourine", 61): (40, 90), ("tambourine", 62): (40, 90),
                  ("tambourine", 63): (60, 110), ("shaker", 60): (50, 110), ("shaker", 62): (40, 100),
                  ("handclaps", 60): (60, 127)}
        for instrument, keys in shaken.KEYS.items():
            c = shaken.load_config(instrument)
            for pitch in keys:
                low, high = useful[instrument, pitch]
                with self.subTest(instrument=instrument, pitch=pitch):
                    ys = [shaken.render([note(pitch, v)], 1.5, c) for v in np.linspace(low, high, 4).round()]
                    self.assertTrue(all(np.max(abs(y)) > 1e-4 for y in ys))
                    levels = [level_db(y) for y in ys]
                    self.assertTrue(all(b > a+1 for a, b in zip(levels, levels[1:])), levels)

    def test_harder_stroke_rattles_longer(self):
        # Dry Coulomb pin friction settles a free palm rattle in finite time,
        # so a harder stroke rattles longer than a softer one; without friction
        # the decay is purely exponential and its -50 dB duration stays flat.
        c = shaken.load_config("tambourine")
        lengthening = []
        for friction in (c["particles"]["friction"], 0.):
            trial = copy.deepcopy(c)
            trial["particles"]["friction"] = friction
            soft, hard = (sounding(high_band(shaken.render([note(61, v)], 1.5, trial)), 50) for v in (40, 120))
            lengthening.append(hard-soft)
        self.assertGreater(lengthening[0], .05)
        self.assertGreater(lengthening[0], lengthening[1]+.04)

    def test_shaker_collisions_stop_at_rest(self):
        c = shaken.load_config("shaker")
        settled = copy.deepcopy(c)
        settled["particles"]["rest"] = 10.
        self.assertLess(np.max(abs(shaken.render([note(60, 127)], 1., settled))), 1e-12)

    def test_tambourine_arrest_separates_rhythmic_strokes(self):
        # Post-stroke hand arrest stops shaken strokes well ahead of free palm
        # rattles and separates eighth notes at 160 BPM and sixteenths at 116.
        c = shaken.load_config("tambourine")
        shake = high_band(shaken.render([note(60, 90)], 1.5, c))
        palm = high_band(shaken.render([note(61, 90)], 1.5, c))
        self.assertLess(sounding(shake, 30), sounding(palm, 30)-.06)
        from scipy.signal import find_peaks
        w = 240
        for sp, count, min_rise in ((.1875, 24, 28.), (60/116/4, 32, 16.)):
            rows = [note(60, 112 if i % 4 == 2 else 76, .02+i*sp, .08+i*sp) for i in range(count)]
            y = shaken.render(rows, .4+count*sp, c)
            e = 10*np.log10(np.mean(y[:len(y)//w*w].reshape(-1, w)**2, axis=1)+1e-30)
            pks, _ = find_peaks(e, distance=int(.7*sp*SR/w), height=e.max()-28)
            rises = [e[b]-e[a:b].min() for a, b in zip(pks[:-1], pks[1:])]
            self.assertGreater(float(np.median(rises)), min_rise, (sp, np.median(rises)))

    def test_tambourine_shimmer_and_short_head_ring(self):
        # Bandpass jingles keep sub-2 kHz energy far below the 4-16 kHz shimmer,
        # and a palm hit's head (150-1500 Hz) clears within half a second.
        c = shaken.load_config("tambourine")
        rows = [note(60, 112 if i % 4 == 2 else 76, .02+i*.1875, .08+i*.1875) for i in range(16)]
        y = shaken.render(rows, 3.5, c)
        low = sosfiltfilt(butter(4, [200, 2000], "bandpass", fs=SR, output="sos"), y)
        hi = sosfiltfilt(butter(4, [4000, 16000], "bandpass", fs=SR, output="sos"), y)
        self.assertLess(level_db(low), level_db(hi)-25.)
        palm = shaken.render([note(61, 115, .05, .15)], 1.5, c)
        head = sosfiltfilt(butter(4, [150, 1500], "bandpass", fs=SR, output="sos"), palm)
        self.assertLess(sounding(head, 30), .22)
        self.assertLess(level_db(head[int(.5*SR):int(.8*SR)]), level_db(head[int(.05*SR):int(.15*SR)])-40.)

    def test_repeatable_and_seeded(self):
        for instrument, keys in shaken.KEYS.items():
            c = shaken.load_config(instrument)
            rows = [note(keys[0]), note(keys[-1], 100, .4, .9)]
            with self.subTest(instrument=instrument):
                a = shaken.render(rows, 2., c)
                np.testing.assert_array_equal(a, shaken.render(rows, 2., c))
                other = copy.deepcopy(c)
                other["engine"]["seed"] += 1
                self.assertFalse(np.array_equal(a, shaken.render(rows, 2., other)))

    def test_a_stroke_does_not_depend_on_the_render_length(self):
        c = shaken.load_config("tambourine")
        rows = [note(60, 90, .05, .15), note(62, 80, .5, 1.4)]
        np.testing.assert_array_equal(shaken.render(rows, 3., c)[:int(2.4*SR)], shaken.render(rows, 7., c)[:int(2.4*SR)])

    def test_eighths_lean_push_louder_than_pull(self):
        # A hand shaking eighths alternates push and pull: the pull lands softer.
        c = shaken.load_config("shaker")
        c["hand"]["level_db"] = 0.
        rows = [note(60, 100, .1+.25*i, .2+.25*i) for i in range(16)]
        y = shaken.render(rows, 4.5, c)
        frames = [level_db(y[round((.1+.25*i)*SR):round((.3+.25*i)*SR)]) for i in range(16)]
        push, pull = np.mean(frames[0::2]), np.mean(frames[1::2])
        self.assertGreater(push, pull+1)

    def test_roll_lasts_until_note_off(self):
        for instrument in PARTICLES:
            c = shaken.load_config(instrument)
            long = shaken.render([note(62, 90, .05, 1.05)], 2.5, c)
            short = shaken.render([note(62, 90, .05, .15)], 2.5, c)
            during, after = slice(int(.6*SR), int(1.*SR)), slice(int(1.6*SR), int(2.*SR))
            with self.subTest(instrument=instrument):
                self.assertGreater(level_db(long[during]), level_db(short[during])+20)
                self.assertGreater(level_db(long[during]), level_db(long[after])+30)

    def test_overlapping_gestures_add(self):
        c = shaken.load_config("tambourine")
        a = shaken.render([note(61, 100, .05, .5)], 2., c)
        b = shaken.render([note(61, 100, .05, .5), note(63, 60, .3, .6)], 2., c)
        np.testing.assert_array_equal(a[:int(.29*SR)], b[:int(.29*SR)])
        self.assertGreater(level_db(b[int(.3*SR):int(.5*SR)]), level_db(a[int(.3*SR):int(.5*SR)]))

    def test_claps_never_repeat(self):
        c = shaken.load_config("handclaps")
        y = shaken.render([note(60, 100, .1, .2), note(60, 100, .6, .7)], 1.2, c)
        a, b = y[int(.05*SR):int(.35*SR)], y[int(.55*SR):int(.85*SR)]
        self.assertLess(abs(np.dot(a, b))/np.sqrt(np.dot(a, a)*np.dot(b, b)), .5)
        self.assertLess(abs(level_db(a)-level_db(b)), 6)

    def test_more_clappers_widen_the_clap(self):
        c = shaken.load_config("handclaps")
        widths = []
        for people in (1, 12):
            c["claps"]["clappers"] = people
            widths.append(sounding(shaken.render([note(60, 100, .1, .2)], .8, c), 10))
        self.assertGreater(widths[1], widths[0])

    def test_keys_outside_the_instrument_fail(self):
        with self.assertRaises(ValueError):
            shaken.render([note(61)], 1., shaken.load_config("shaker"))
        with self.assertRaises(ValueError):
            shaken.render([note(62)], 1., shaken.load_config("handclaps"))
        # Backward compatibility: tambourine/default keeps its 4-key map (60-63).
        c_def = shaken.load_config("tambourine")
        self.assertEqual(shaken.allowed_keys(c_def), (60, 61, 62, 63))
        for bad in (59, 64, 65, 66):
            with self.assertRaises(ValueError):
                shaken.render([note(bad)], 1., c_def)


class RiqqTests(unittest.TestCase):
    def setUp(self):
        self.c = shaken.load_config("tambourine", shaken.preset_path("tambourine", "riqq"))

    def test_all_seven_strokes_finite_audible_nonclipping_and_released(self):
        self.assertEqual(shaken.allowed_keys(self.c), (60, 61, 62, 63, 64, 65, 66))
        for pitch in shaken.RIQQ_KEYS:
            hold = .45 if pitch == 62 else .1
            with self.subTest(pitch=pitch):
                y = shaken.render([note(pitch, 127, .05, .05 + hold)], 2.5, self.c)
                peak = float(np.max(np.abs(y)))
                self.assertTrue(np.isfinite(y).all())
                self.assertLess(peak, 1.0)
                self.assertGreater(peak, 1e-4)
                self.assertLess(float(np.max(np.abs(y[-4800:]))), peak * 5e-3)
        for bad in (59, 67):
            with self.assertRaises(ValueError):
                shaken.render([note(bad)], 1., self.c)

    def test_skin_head_dum_tak_ka_slap_and_brass_jingle_contrast(self):
        dum = shaken.render([note(61, 100, .05, .15)], 1.2, self.c)
        tak = shaken.render([note(63, 100, .05, .15)], 1.2, self.c)
        ka = shaken.render([note(64, 100, .05, .15)], 1.2, self.c)
        slap = shaken.render([note(65, 100, .05, .15)], 1.2, self.c)
        zill = shaken.render([note(66, 100, .05, .15)], 1.5, self.c)

        lo_sos = butter(4, [150, 1200], "bandpass", fs=SR, output="sos")
        hi_sos = butter(4, [2500, 16000], "bandpass", fs=SR, output="sos")

        def ratio_db(y):
            return level_db(sosfiltfilt(hi_sos, y)) - level_db(sosfiltfilt(lo_sos, y))

        # Dum is skin-head dominated; jingle_hit is brass-shimmer dominated; tak sits brighter than dum.
        self.assertGreater(ratio_db(zill), ratio_db(dum) + 8.0)
        self.assertGreater(ratio_db(tak), ratio_db(dum) + 1.5)
        # Ka is softer than tak at equal velocity.
        self.assertGreater(level_db(tak), level_db(ka) + 0.5)
        # Slap arrests jingles faster than open dum and chokes a ringing prior dum.
        self.assertLess(sounding(high_band(slap), 25), sounding(high_band(dum), 25))
        dum_alone = shaken.render([note(61, 110, .05, .15)], 1.0, self.c)
        slap_alone = shaken.render([note(65, 100, .12, .20)], 1.0, self.c)
        dum_choked = shaken.render([note(61, 110, .05, .15), note(65, 100, .12, .20)], 1.0, self.c)
        pre = int((.12 - self.c["strokes"]["slap_jingle_ms"] / 2000.0 - .002) * SR)
        np.testing.assert_array_equal(dum_alone[:pre], dum_choked[:pre])
        head_sos = butter(4, [150, 1000], "bandpass", fs=SR, output="sos")
        tail = slice(int(.20 * SR), int(.35 * SR))
        self.assertGreater(
            level_db(sosfiltfilt(head_sos, dum_alone)[tail]),
            level_db(sosfiltfilt(head_sos, dum_choked - slap_alone)[tail]) + 12.0,
        )

    def test_velocity_scaling_and_dynamic_brass_brightness(self):
        for pitch in shaken.RIQQ_KEYS:
            hold = .4 if pitch == 62 else .1
            with self.subTest(pitch=pitch):
                ys = [shaken.render([note(pitch, int(v), .05, .05 + hold)], 1.5, self.c) for v in (45, 72, 98, 124)]
                levels = [level_db(y) for y in ys]
                self.assertTrue(all(b > a + 1.0 for a, b in zip(levels, levels[1:])), levels)
        # Hammered brass jingles brighten above bright_pivot_hz from soft to loud velocity.
        mid_sos = butter(4, [2000, 4500], "bandpass", fs=SR, output="sos")
        top_sos = butter(4, [6500, 16000], "bandpass", fs=SR, output="sos")
        for pitch in (60, 63):
            with self.subTest(bright_pitch=pitch):
                soft = shaken.render([note(pitch, 45, .05, .15)], 1.2, self.c)
                loud = shaken.render([note(pitch, 124, .05, .15)], 1.2, self.c)
                tilt_soft = level_db(sosfiltfilt(top_sos, soft)) - level_db(sosfiltfilt(mid_sos, soft))
                tilt_loud = level_db(sosfiltfilt(top_sos, loud)) - level_db(sosfiltfilt(mid_sos, loud))
                self.assertGreater(tilt_loud, tilt_soft + 1.0)

    def test_roll_sustains_and_arrests(self):
        long_r = shaken.render([note(62, 92, .05, 1.05)], 2.2, self.c)
        short_r = shaken.render([note(62, 92, .05, .15)], 2.2, self.c)
        during, after = slice(int(.6 * SR), int(1.0 * SR)), slice(int(1.6 * SR), int(2.0 * SR))
        self.assertGreater(level_db(long_r[during]), level_db(short_r[during]) + 18.0)
        self.assertGreater(level_db(long_r[during]), level_db(long_r[after]) + 25.0)

    def test_deterministic_seeded_and_length_invariant(self):
        rows = [note(61, 100, .05, .15), note(63, 95, .25, .35), note(64, 75, .40, .50),
                note(65, 105, .55, .65), note(66, 110, .75, .85), note(60, 90, 1.0, 1.1)]
        a = shaken.render(rows, 2.6, self.c)
        np.testing.assert_array_equal(a, shaken.render(rows, 2.6, self.c))
        np.testing.assert_array_equal(a[:int(2.2 * SR)], shaken.render(rows, 5.5, self.c)[:int(2.2 * SR)])
        other = copy.deepcopy(self.c)
        other["engine"]["seed"] += 1
        self.assertFalse(np.array_equal(a, shaken.render(rows, 2.6, other)))

    def test_api_and_dispatcher_integration(self):
        self.assertEqual(soundbench.presets("tambourine")[0], "default")
        self.assertIn("riqq", soundbench.presets("tambourine"))
        maqsum = [
            soundbench.Note(61, 0.00, 0.12, 108),
            soundbench.Note(64, 0.15, 0.10, 65),
            soundbench.Note(63, 0.30, 0.12, 98),
            soundbench.Note(65, 0.50, 0.12, 104),
            soundbench.Note(60, 0.70, 0.12, 90),
            soundbench.Note(66, 0.90, 0.15, 110),
            soundbench.Note(62, 1.15, 0.45, 92),
        ]
        audio, sr = soundbench.render("tambourine", maqsum, preset="riqq")
        self.assertEqual(sr, SR)
        self.assertTrue(np.isfinite(audio).all())
        self.assertLess(float(np.max(np.abs(audio))), 1.0)
        self.assertGreater(float(np.max(np.abs(audio))), 1e-3)


class BarTests(unittest.TestCase):
    def test_tuned_across_the_compass(self):
        for instrument in BARS:
            c = bars.load_config(instrument)
            low, high = bars.COMPASS[instrument]
            for pitch in range(low, high+1, 4):
                expected = 440*2**((pitch-69)/12)
                with self.subTest(instrument=instrument, pitch=pitch):
                    y = bars.render([note(pitch, 100, 0., 1.5)], 3., c)
                    cents = 1200*math.log2(fundamental(y, expected)/expected)
                    self.assertLess(abs(cents), 4*c["bar"]["tuning_cents"]+3)

    def test_compass_is_enforced(self):
        for instrument in BARS:
            low, high = bars.COMPASS[instrument]
            for pitch in (low-1, high+1):
                with self.assertRaises(ValueError):
                    bars.render([note(pitch)], 1., bars.load_config(instrument))

    def test_velocity_louder_and_brighter(self):
        # Brightness: the upper partials' energy re the fundamental's, measured on
        # the rendered audio once the click has faded.
        for instrument in BARS:
            c = bars.load_config(instrument)
            low, high = bars.COMPASS[instrument]
            # Low in the compass, where the fundamental sits below the contact's
            # corner and the partials above it.
            pitch = low+6
            f1 = 440*2**((pitch-69)/12)
            with self.subTest(instrument=instrument):
                ys = [bars.render([note(pitch, v, 0., 1.)], 1.5, c) for v in (30, 70, 110)]
                levels = [level_db(y) for y in ys]
                self.assertTrue(all(b > a+2 for a, b in zip(levels, levels[1:])), levels)
                brightness = []
                for y in ys:
                    seg = y[int(.05*SR):int(.3*SR)]
                    spec = np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2
                    freqs = np.fft.rfftfreq(len(seg), 1/SR)
                    brightness.append(10*np.log10(spec[freqs > 1.5*f1].sum()/spec[abs(freqs-f1) < .03*f1].sum()))
                self.assertTrue(all(b > a+1 for a, b in zip(brightness, brightness[1:])), brightness)

    def test_no_partial_outlasts_the_fundamental(self):
        for instrument in BARS:
            c = bars.load_config(instrument)
            low, high = bars.COMPASS[instrument]
            for pitch in range(low, high+1):
                _, t60, _ = bars.partials(pitch, c)
                self.assertTrue(np.all(t60[1:] <= t60[0]), (instrument, pitch))

    def test_glockenspiel_rings_on_after_note_off(self):
        c = bars.load_config("glockenspiel")
        y = bars.render([note(84, 100, 0., .1)], 2., c)
        self.assertGreater(level_db(y[int(.6*SR):int(.8*SR)]), level_db(y[:int(.2*SR)])-20)

    def test_celesta_dampers_and_sustain_pedal(self):
        c = bars.load_config("celesta")
        rows = [note(72, 100, 0., .5)]
        damped = bars.render(rows, 2.5, c)
        held = bars.render(rows, 2.5, c, controls=[(0., 64, 127)])
        lifted = bars.render(rows, 2.5, c, controls=[(0., 64, 127), (1., 64, 0)])
        window = slice(int(.8*SR), int(.95*SR))
        self.assertLess(level_db(damped[window]), level_db(damped[:int(.4*SR)])-40)
        self.assertGreater(level_db(held[window]), level_db(held[:int(.4*SR)])-15)
        np.testing.assert_array_equal(held[:SR], lifted[:SR])
        self.assertLess(level_db(lifted[int(1.4*SR):int(1.6*SR)]), level_db(held[int(1.4*SR):int(1.6*SR)])-40)

    def test_pedal_changes_at_a_note_off_come_after_it(self):
        rows = [note(60, 90, 0., 1.), note(61, 90, 1., 2.)]
        # Pedal pressed as the first note is released catches only the second.
        self.assertEqual(bars.damper_times(rows, [(1., 64, 127), (2.5, 64, 0)], 4.), [1., 2.5])
        # Re-pedalled at the barline: the lift damps the first note.
        self.assertEqual(bars.damper_times(rows, [(0., 64, 127), (1., 64, 0), (1., 64, 127), (3., 64, 0)], 4.), [1., 3.])
        # Down then up on one tick, in that order, leaves the pedal up; up then down leaves it down.
        self.assertEqual(bars.damper_times(rows[:1], [(.5, 64, 127), (.5, 64, 0)], 4.), [1.])
        self.assertEqual(bars.damper_times(rows[:1], [(.5, 64, 0), (.5, 64, 127), (3., 64, 0)], 4.), [3.])

    def test_a_key_has_one_damper(self):
        # Released under the pedal, struck again and held: the pedal's lift
        # leaves the first vibration ringing until the key comes up.
        rows = [note(72, 100, 0., .3), note(72, 30, .4, 1.2)]
        self.assertEqual(bars.damper_times(rows, [(0., 64, 127), (.6, 64, 0)], 4.), [1.2, 1.2])
        # Without the pedal, a release while the key is struck again waits for that strike's release.
        self.assertEqual(bars.damper_times([note(72, 90, 0., .6), note(72, 90, .3, .9)], [], 4.), [.9, .9])
        # Played again on the instant it is released: the damper touches the bar between.
        self.assertEqual(bars.damper_times([note(72, 90, 0., 1.), note(72, 90, 1., 2.)], [], 4.), [1., 2.])
        # A strike held through a release keeps the key up even across a re-pedal at its own release.
        rows = [dict(note(72, 90, 0., .5), on_seq=1, off_seq=3), dict(note(72, 90, .6, 1.), on_seq=4, off_seq=7)]
        self.assertEqual(bars.damper_times(rows, [(.1, 64, 127, 2), (1., 64, 0, 5), (1., 64, 127, 6), (2., 64, 0, 8)], 4.), [2., 2.])
        # Another key holds nothing.
        self.assertEqual(bars.damper_times([note(72, 90, 0., .6), note(73, 90, .3, .9)], [], 4.), [.6, .9])

    def test_midi_keeps_the_order_of_events_at_one_instant(self):
        for pedal_first, falls in ((True, [2.]), (False, [1.])):
            midi = mido.MidiFile(ticks_per_beat=480)
            track = mido.MidiTrack()
            midi.tracks.append(track)
            track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
            track.append(mido.Message("note_on", note=72, velocity=90, time=0))
            first, second = mido.Message("control_change", control=64, value=127), mido.Message("note_off", note=72)
            if not pedal_first:
                first, second = second, first
            track += [first.copy(time=960), second.copy(time=0), mido.Message("control_change", control=64, value=0, time=960)]
            rows, pedal = gestures(midi, 0)
            with self.subTest(pedal_first=pedal_first):
                self.assertEqual(bars.damper_times(rows, pedal, 4.), falls)

    def test_repeated_and_overlapping_notes(self):
        for instrument, pitch in (("glockenspiel", 88), ("celesta", 76)):
            c = bars.load_config(instrument)
            one = bars.render([note(pitch, 90, 0., .6)], 2., c)
            with self.subTest(instrument=instrument):
                np.testing.assert_array_equal(bars.render([note(pitch, 90, 0., .6)], 2., c), one)
                # A second stroke while the first still sounds adds to it (a neighbour,
                # and the same bar, whose first vibration then rings until the key comes up).
                for other in (pitch, pitch+1):
                    two = bars.render([note(pitch, 90, 0., .6), note(other, 90, .3, .9)], 2., c)
                    np.testing.assert_array_equal(one[:int(.29*SR)], two[:int(.29*SR)])
                    after = slice(int(.32*SR), int(.55*SR))
                    self.assertGreater(level_db(two[after]), level_db(one[after])+3)
                    first = bars.render([note(pitch, 90, 0., .9 if other == pitch else .6)], 2., c)
                    alone = bars.render([note(other, 90, .3, .9)], 2., c)
                    np.testing.assert_allclose(two, first+alone, atol=1e-12)

    def test_seeded(self):
        for instrument in BARS:
            c = bars.load_config(instrument)
            rows = [note(76, 90, 0., .5)]
            other = copy.deepcopy(c)
            other["engine"]["seed"] += 1
            with self.subTest(instrument=instrument):
                self.assertFalse(np.array_equal(bars.render(rows, 1., c), bars.render(rows, 1., other)))


class RouteTests(unittest.TestCase):
    def test_replacement_notes_pair_first_in_first_out(self):
        midi = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        track.append(mido.Message("note_on", note=62, velocity=80, time=0))
        track.append(mido.Message("note_on", note=62, velocity=100, time=480))
        track.append(mido.Message("note_off", note=62, time=480))
        track.append(mido.Message("control_change", control=64, value=127, time=0))
        track.append(mido.Message("note_off", note=62, time=480))
        rows, pedal = gestures(midi, 0)
        self.assertEqual([(r["time"], r["off"], r["velocity"]) for r in rows], [(0., 1., 80), (.5, 1.5, 100)])
        self.assertEqual(pedal, [(1., 64, 127, 4)])

    def test_settings_override_and_refuse_unknown_options(self):
        c, _, _ = selected_config("handclaps", {"handclaps_model": {"clappers": 9, "timing_ms": 5, "output_gain": .2}})
        self.assertEqual((c["claps"]["clappers"], c["claps"]["timing_ms"], c["engine"]["output_gain"]), (9, 5, .2))
        with self.assertRaises(ValueError):
            selected_config("tambourine", {"tambourine_model": {"clappers": 3}})

    def test_public_render(self):
        for instrument, pitch in (("tambourine", 60), ("shaker", 60), ("handclaps", 60), ("glockenspiel", 84), ("celesta", 72)):
            with self.subTest(instrument=instrument):
                audio, sr = soundbench.render(instrument, [soundbench.Note(pitch, 0., .2, 90)])
                self.assertEqual(sr, SR)
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(np.max(abs(audio)), 1e-4)

    def test_tucker_kit(self):
        from soundbench.scripts.models import drums
        c = drums.load_config(drums.preset_path("drums", "tucker"))
        self.assertTrue(all("measured" in c[piece] for piece in drums.PIECES))
        y = drums.render([dict(pitch=p, velocity=100, time=.1*i, off=.1*i+.1) for i, p in enumerate((36, 41, 38))], 6., c)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.max(abs(y)), 1)
        # Running beats into simultaneous velocity-127 three-drum backbeats stay clear of
        # clipping across note-order seeds and through the public renderer's clip check.
        q = 60/132
        seq = [soundbench.Note(36, .1+b*q, .1, 84 if b < 2 else 127) for b in range(6)]
        for b in (2, 3, 5):
            seq += [soundbench.Note(41, .1+b*q, .1, 127), soundbench.Note(38, .1+b*q, .1, 127)]
        audio, sr = soundbench.render("drums", seq, preset="tucker")
        self.assertEqual(sr, SR)
        self.assertTrue(np.isfinite(audio).all())
        self.assertLess(np.max(abs(audio)), 1)

    def test_tucker_kit_speaks_where_her_drums_do(self):
        # On her records the strokes' energy sits around 100-300 Hz with little under
        # 60 Hz; a floor tom and snare together lift a backbeat above the bass drum.
        from soundbench.scripts.models import drums
        c = drums.load_config(drums.preset_path("drums", "tucker"))

        def stroke(cfg, *keys, v=84):
            return drums.render([dict(pitch=p, velocity=v, time=.05, off=.15) for p in keys], 5.2, cfg).mean(1)[:int(.5*SR)]

        def share(y, lo, hi):
            f = np.fft.rfftfreq(len(y), 1/SR)
            p = np.abs(np.fft.rfft(y))**2
            return 10*np.log10(p[(f >= lo) & (f < hi)].sum()/p[(f >= 20) & (f < 16000)].sum())

        def level(y, lo, hi):
            return 20*np.log10(np.abs(sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), y))[:int(.06*SR)].max())

        beat, back = stroke(c, 36), stroke(c, 36, 41, 38)
        self.assertLess(share(beat, 20, 60), -15)
        self.assertGreater(share(beat, 100, 300), -3)
        self.assertGreater(share(back, 125, 300), -3)
        self.assertGreater(level(back, 200, 4000)-level(beat, 200, 4000), 6)
        # Negative controls: a slack bass drum and the default kit fail the 100-300 / 125-300 Hz gates.
        c_low = copy.deepcopy(c)
        c_low["kick"]["measured"]["tune"] = .7
        self.assertLess(share(stroke(c_low, 36), 100, 300), -8)
        c_default = drums.load_config(drums.preset_path("drums", "default"))
        self.assertLess(share(stroke(c_default, 36, 41, 38), 125, 300), -6)
        # The wires sound at every strength, as they do on the recorded snare.
        for v in (56, 100):
            y = stroke(c, 38, v=v)
            self.assertGreater(level(y, 1500, 5000)-level(y, 100, 400), -20)


if __name__ == "__main__":
    unittest.main()
