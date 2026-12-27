"""Hand percussion invariants."""
import unittest

import numpy as np

import soundbench
from soundbench import Note
from soundbench.scripts.models import hand_percussion as hp, shaken

SR = 48000


def row(pitch, time=.05, velocity=90, off=None):
    return dict(pitch=pitch, time=time, velocity=velocity, off=off or time+.2)


def rms(y):
    return np.sqrt((y**2).mean())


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


if __name__ == "__main__":
    unittest.main()
