"""Hand percussion invariants (Latin default kit and Cairo/Nubia kit)."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import soundbench
from soundbench import Note
from soundbench.scripts import render_shaken_struck
from soundbench.scripts.models import drums, hand_percussion as hp, shaken

SR = 48000

CAIRO_LOCKED_KEYS = {
    36: ("tar_dum", "tar", False),
    37: ("tar_tak", "tar", False),
    38: ("tar_slap", "tar", False),
    39: ("tar_tak", "tar", True),
    40: ("duff_dum", "duff", False),
    41: ("duff_tak", "duff", False),
    43: ("dohola_dum", "dohola", False),
    44: ("dohola_tak", "dohola", False),
    45: ("dohola_slap", "dohola", False),
    48: ("darbuka_dum", "darbuka", False),
    49: ("darbuka_tak", "darbuka", False),
    50: ("darbuka_ka", "darbuka", False),
    51: ("darbuka_slap", "darbuka", False),
    52: ("darbuka_tak", "darbuka", True),
    53: ("darbuka_pop", "darbuka", False),
    54: ("sagat_ring", "sagat", False),
    55: ("sagat_choke", "sagat", False),
}


def row(pitch, time=.05, velocity=90, off=None):
    return dict(pitch=pitch, time=time, velocity=velocity, off=off or time+.2)


def rms(y):
    return np.sqrt((y**2).mean())


def centroid_hz(y, fmin=35.0):
    f = np.fft.rfftfreq(len(y), 1/SR)
    p = np.abs(np.fft.rfft(y))**2
    p = np.where(f >= fmin, p, 0.0)
    return float((f*p).sum() / max(p.sum(), 1e-24))


class HandPercussionTests(unittest.TestCase):
    def setUp(self):
        self.c = hp.load_config("hand-percussion")

    def test_every_key_sounds_grows_and_dies(self):
        for key in map(int, self.c["keys"]):
            with self.subTest(key=key):
                levels = []
                for v in (40, 75, 110):
                    y = hp.render([row(key, velocity=v)], 2, self.c)
                    self.assertTrue(np.isfinite(y).all())
                    self.assertLess(np.abs(y).max(), 1)
                    self.assertLess(rms(y[-4800:]), 1e-4*np.abs(y).max())
                    levels.append(rms(y))
                self.assertEqual(levels, sorted(levels))

    def test_a_hand_on_the_skin_stops_the_ring(self):
        ring = hp.render([row(64)], 1, self.c)
        damped = hp.render([row(64), row(62, .15, 1)], 1, self.c)
        a, b = int(.2*SR), int(.3*SR)
        self.assertLess(rms(damped[a:b]), .3*rms(ring[a:b]))
        other = hp.render([row(64), row(75, .15, 1)], 1, self.c)
        self.assertGreater(rms(other[a:b]), .9*rms(ring[a:b]))

    def test_scrape_lasts_as_long_as_its_note(self):
        for held in (.12, .5):
            y = np.abs(hp.render([row(73, off=.05+held)], 1.5, self.c))
            loud = np.flatnonzero(y > .4*y.max())/SR
            self.assertAlmostEqual(loud[-1]-loud[0], held, delta=.06)

    def test_open_drums_are_ordered_by_pitch(self):
        def pitch(key):
            y = hp.render([row(key)], 1, self.c)
            f = np.fft.rfftfreq(len(y), 1/SR)
            s = np.abs(np.fft.rfft(y))*(f > 100)
            return f[s.argmax()]
        self.assertLess(pitch(64), pitch(63))
        self.assertLess(pitch(63), pitch(61))
        self.assertLess(pitch(61), pitch(60))

    def test_public_render_is_deterministic(self):
        notes = [Note(60, 0, .1), Note(64, .2, .1), Note(73, .4, .3)]
        a, _ = soundbench.render("hand-percussion", notes)
        b, _ = soundbench.render("hand-percussion", notes)
        np.testing.assert_array_equal(a, b)

    def test_shaker_presets_load(self):
        for name in ("maraca", "cabasa"):
            y, _ = soundbench.render("shaker", [Note(60, .1, .1, 95)], preset=name)
            self.assertGreater(np.abs(y).max(), 1e-3)
            shaken.load_config("shaker", shaken.preset_path("shaker", name))


class CairoHandPercussionTests(unittest.TestCase):
    def setUp(self):
        self.cairo = hp.load_config("hand-percussion", hp.preset_path("hand-percussion", "cairo"))
        self.tar = hp.load_config("hand-percussion", hp.preset_path("hand-percussion", "tar"))
        self.darbuka = hp.load_config("hand-percussion", hp.preset_path("hand-percussion", "darbuka"))

    def test_locked_midi_map_identical_across_presets(self):
        for name, cfg in (("cairo", self.cairo), ("tar", self.tar), ("darbuka", self.darbuka)):
            with self.subTest(preset=name):
                self.assertEqual(set(map(int, cfg["keys"])), set(CAIRO_LOCKED_KEYS))
                for key, (stroke, choke, is_roll) in CAIRO_LOCKED_KEYS.items():
                    k = cfg["keys"][str(key)]
                    self.assertEqual(k["stroke"], stroke)
                    self.assertEqual(k["choke"], choke)
                    self.assertEqual("roll_hz" in k, is_roll)
                self.assertEqual(cfg["keys"]["39"]["roll_alt_stroke"], "tar_slap")
                self.assertEqual(cfg["keys"]["52"]["roll_alt_stroke"], "darbuka_ka")
        for unmapped in (35, 42, 46, 47, 56, 60):
            with self.assertRaises(ValueError):
                hp.render([row(unmapped)], 1.0, self.cairo)

    def test_every_key_sounds_grows_with_velocity_and_decays(self):
        for key in sorted(CAIRO_LOCKED_KEYS):
            with self.subTest(key=key):
                levels = []
                for v in (40, 80, 120):
                    y = hp.render([row(key, velocity=v, off=.25)], 3.8, self.cairo)
                    self.assertTrue(np.isfinite(y).all())
                    pk = float(np.abs(y).max())
                    self.assertGreater(pk, 1e-4)
                    self.assertLess(pk, 1.0)
                    self.assertLess(rms(y[-4800:]), 1e-4*pk)
                    levels.append(rms(y))
                self.assertEqual(levels, sorted(levels))
                self.assertGreater(levels[2], 1.5*levels[0])

    def test_forte_no_clipping_across_all_cairo_presets(self):
        for name, cfg in (("cairo", self.cairo), ("tar", self.tar), ("darbuka", self.darbuka)):
            for key in sorted(CAIRO_LOCKED_KEYS):
                with self.subTest(preset=name, key=key):
                    y = hp.render([row(key, velocity=127, off=.40)], 3.8, cfg)
                    self.assertTrue(np.isfinite(y).all())
                    self.assertLess(float(np.abs(y).max()), 1.0)

    def test_rolls_follow_held_duration(self):
        for key in (39, 52):
            with self.subTest(key=key):
                short = hp.render([row(key, time=.05, velocity=100, off=.23)], 3.8, self.cairo)
                long = hp.render([row(key, time=.05, velocity=100, off=.60)], 3.8, self.cairo)
                self.assertTrue(np.isfinite(short).all() and np.isfinite(long).all())
                self.assertLess(float(np.abs(long).max()), 1.0)
                a, b = int(.38*SR), int(.58*SR)
                self.assertGreater(rms(long[a:b]), 2.0*rms(short[a:b]))

    def test_choke_groups_and_asymmetric_damping(self):
        # Darbuka slap (11 ms) chokes ringing darbuka dum sharply.
        ring_d = hp.render([row(48, time=.05, velocity=110)], 1.5, self.cairo)
        slap_d = hp.render([row(48, time=.05, velocity=110), row(51, time=.12, velocity=1)], 1.5, self.cairo)
        open_d = hp.render([row(48, time=.05, velocity=110), row(48, time=.12, velocity=1)], 1.5, self.cairo)
        self.assertLess(rms(slap_d[int(.15*SR):int(.25*SR)]), .2*rms(ring_d[int(.15*SR):int(.25*SR)]))
        # Asymmetric choke: 11 ms slap damps faster than 46 ms open dum re-strike.
        w = slice(int(.132*SR), int(.160*SR))
        self.assertLess(rms(slap_d[w]), .3*rms(open_d[w]))

        # Sagat choke (9 ms) damps open sagat ring, while another instrument does not.
        ring_s = hp.render([row(54, time=.05, velocity=110)], 1.5, self.cairo)
        choke_s = hp.render([row(54, time=.05, velocity=110), row(55, time=.15, velocity=1)], 1.5, self.cairo)
        other_s = hp.render([row(54, time=.05, velocity=110), row(48, time=.15, velocity=1)], 1.5, self.cairo)
        a, b = int(.18*SR), int(.40*SR)
        self.assertLess(rms(choke_s[a:b]), .2*rms(ring_s[a:b]))
        self.assertGreater(rms(other_s[a:b]), .95*rms(ring_s[a:b]))

    def test_acoustic_registers_and_sagat_ring_vs_choke(self):
        # Low skin dums sit in the bass register; darbuka tak/slap are brighter than darbuka dum.
        for key in (36, 40, 43):
            y = hp.render([row(key, velocity=105)], 1.5, self.cairo)
            f = np.fft.rfftfreq(len(y), 1/SR)
            dom = float(f[int(np.argmax(np.abs(np.fft.rfft(y))*(f >= 35.0)))])
            self.assertLess(dom, 180.0, f"key {key} dominant mode {dom:.1f} Hz")
        dum = hp.render([row(48, velocity=105)], 1.5, self.cairo)
        tak = hp.render([row(49, velocity=105)], 1.5, self.cairo)
        slap = hp.render([row(51, velocity=105)], 1.5, self.cairo)
        self.assertGreater(centroid_hz(tak), centroid_hz(dum))
        self.assertGreater(centroid_hz(slap), centroid_hz(dum))

        # Sagat ring is bright metallic brass (>2 kHz) and rings much longer than sagat choke.
        ring = hp.render([row(54, velocity=105)], 2.0, self.cairo)
        choke = hp.render([row(55, velocity=105)], 2.0, self.cairo)
        self.assertGreater(centroid_hz(ring, fmin=200.0), 2000.0)
        ratio_ring = rms(ring[int(.35*SR):int(.90*SR)]) / max(rms(ring[int(.05*SR):int(.15*SR)]), 1e-12)
        ratio_choke = rms(choke[int(.35*SR):int(.90*SR)]) / max(rms(choke[int(.05*SR):int(.15*SR)]), 1e-12)
        self.assertGreater(ratio_ring, 2.0*ratio_choke)

    def test_measured_stroke_bend_bloom_attack_and_compat(self):
        base = dict(
            tune=1.0,
            modes_hz=[100.0, 600.0],
            modes_t60=[0.5, 0.35],
            modes_db=[0.0, -3.0],
            modes_growth=[1.0, 1.0],
            modes_phase=[0.0, 0.0],
            bend_cents=120.0,
            scatter_db=0.0,
            bands_db=[-120.0]*16,
            bands_growth=[1.0]*16,
            bands_fast_ms=[3.0]*16,
            bands_slow_ms=[30.0]*16,
            bands_slow_share=[0.1]*16,
        )
        # Omitting optional fields matches the explicit defaults bit-for-bit.
        default_bend_ms = 1000.0 / (2.0 * math.log(1000.0) / 0.5)
        explicit = dict(base, modes_bend_w=[1.0, 1.0], bend_ms=default_bend_ms, attack_ms=2.0, bloom_depth=0.0, bloom_ms=18.0)
        y_base = drums.measured_stroke(base, .9, 12000, SR, np.random.default_rng(7))
        y_exp = drums.measured_stroke(explicit, .9, 12000, SR, np.random.default_rng(7))
        np.testing.assert_allclose(y_base, y_exp, atol=1e-12)

        # Per-mode bend weights isolate tension drop to weighted modes only.
        unbent = dict(base, bend_cents=0.0, modes_bend_w=[1.0, 1.0], bend_ms=25.0)
        zero_w = dict(base, bend_cents=120.0, modes_bend_w=[0.0, 0.0], bend_ms=25.0)
        np.testing.assert_allclose(
            drums.measured_stroke(unbent, 1.0, 12000, SR, np.random.default_rng(3)),
            drums.measured_stroke(zero_w, 1.0, 12000, SR, np.random.default_rng(3)),
            atol=1e-12,
        )
        hi_only_unbent = dict(unbent, modes_db=[-120.0, 0.0])
        hi_only_low_w = dict(base, modes_db=[-120.0, 0.0], modes_bend_w=[1.0, 0.0], bend_ms=25.0)
        np.testing.assert_allclose(
            drums.measured_stroke(hi_only_unbent, 1.0, 12000, SR, np.random.default_rng(3)),
            drums.measured_stroke(hi_only_low_w, 1.0, 12000, SR, np.random.default_rng(3)),
            atol=1e-5,
        )
        lo_unbent = drums.measured_stroke(dict(unbent, modes_db=[0.0, -120.0]), 1.0, 12000, SR, np.random.default_rng(3))
        lo_bent = drums.measured_stroke(dict(base, modes_db=[0.0, -120.0], modes_bend_w=[1.0, 0.0], bend_ms=25.0), 1.0, 12000, SR, np.random.default_rng(3))
        self.assertGreater(float(np.max(np.abs(lo_bent[:1440] - lo_unbent[:1440]))), 0.2)

        # Bloom swells upper modes without altering mode 0.
        hi_plain = drums.measured_stroke(dict(unbent, modes_db=[-120.0, 0.0], attack_ms=0.5, bloom_depth=0.0), 1.0, 12000, SR, np.random.default_rng(5))
        hi_bloom = drums.measured_stroke(dict(unbent, modes_db=[-120.0, 0.0], attack_ms=0.5, bloom_depth=0.75, bloom_ms=25.0), 1.0, 12000, SR, np.random.default_rng(5))
        self.assertLess(rms(hi_bloom[:480]), .55*rms(hi_plain[:480]))
        self.assertGreater(rms(hi_bloom[4800:9600]), .95*rms(hi_plain[4800:9600]))
        lo_plain = drums.measured_stroke(dict(unbent, modes_db=[0.0, -120.0], attack_ms=0.5, bloom_depth=0.0), 1.0, 12000, SR, np.random.default_rng(5))
        lo_bloom = drums.measured_stroke(dict(unbent, modes_db=[0.0, -120.0], attack_ms=0.5, bloom_depth=0.75, bloom_ms=25.0), 1.0, 12000, SR, np.random.default_rng(5))
        np.testing.assert_allclose(lo_plain, lo_bloom, atol=1e-5)

        # Attack ramp speed shapes early onset energy.
        fast = drums.measured_stroke(dict(unbent, attack_ms=0.2), 1.0, 4800, SR, np.random.default_rng(9))
        slow = drums.measured_stroke(dict(unbent, attack_ms=8.0), 1.0, 4800, SR, np.random.default_rng(9))
        self.assertGreater(rms(fast[:240]), 2.0*rms(slow[:240]))

    def test_schema_validation_rejects_bad_extensions(self):
        bad_overrides = [
            "[keys.36]\nchoke_ms = 0.5\n",
            "[keys.39]\nroll_hz = 80.0\n",
            "[strokes.tar_dum]\nmodes_bend_w = [1.0]\n",
            "[strokes.tar_dum]\nbloom_depth = 1.5\n",
            "[strokes.tar_dum]\nattack_ms = 0.0\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, snippet in enumerate(bad_overrides):
                p = Path(tmp) / f"bad_{idx}.toml"
                p.write_text('inherits = "hand-percussion/cairo"\n' + snippet)
                with self.subTest(idx=idx), self.assertRaises(ValueError):
                    hp.load_config("hand-percussion", p)

    def test_renderer_accepts_underscore_and_hyphen_model_settings(self):
        c_under, p_under, _ = render_shaken_struck.selected_config(
            "hand-percussion", {"hand_percussion_model": {"preset": "cairo"}}
        )
        c_hyph, p_hyph, _ = render_shaken_struck.selected_config(
            "hand-percussion", {"hand-percussion_model": {"preset": "cairo"}}
        )
        self.assertEqual(p_under, p_hyph)
        self.assertEqual(set(c_under["keys"]), set(c_hyph["keys"]))
        with self.assertRaises(ValueError):
            render_shaken_struck.selected_config(
                "hand-percussion",
                {"hand_percussion_model": {"preset": "cairo"}, "hand-percussion_model": {"preset": "tar"}},
            )

    def test_public_api_presets_and_determinism(self):
        available = set(soundbench.presets("hand-percussion"))
        self.assertTrue({"default", "cairo", "tar", "darbuka"} <= available)
        notes = [
            Note(36, 0.0, 0.15, 110),
            Note(40, 0.0, 0.15, 98),
            Note(43, 0.25, 0.15, 112),
            Note(48, 0.50, 0.12, 114),
            Note(49, 0.65, 0.10, 102),
            Note(51, 0.80, 0.10, 110),
            Note(52, 0.95, 0.32, 112),
            Note(53, 1.35, 0.10, 96),
            Note(54, 0.0, 0.12, 84),
            Note(55, 0.50, 0.10, 80),
            Note(39, 1.50, 0.28, 104),
        ]
        rendered = {}
        for name in ("cairo", "tar", "darbuka"):
            with self.subTest(preset=name):
                a, sr = soundbench.render("hand-percussion", notes, preset=name)
                b, _ = soundbench.render("hand-percussion", notes, preset=name)
                self.assertEqual(sr, SR)
                self.assertTrue(np.isfinite(a).all())
                self.assertGreater(float(np.abs(a).max()), 1e-3)
                self.assertLess(float(np.abs(a).max()), 1.0)
                np.testing.assert_array_equal(a, b)
                rendered[name] = a
        # Solo presets retain the kit map while adjusting acoustic balance.
        self.assertGreater(float(np.max(np.abs(rendered["tar"] - rendered["cairo"]))), 1e-4)
        self.assertGreater(float(np.max(np.abs(rendered["darbuka"] - rendered["cairo"]))), 1e-4)


if __name__ == "__main__":
    unittest.main()
