"""Strings that swing in two planes and strike their frets."""
import copy
import unittest
import numpy as np
from soundbench.scripts.models import electric_bass, electric_guitar, fretted_string as fs
from soundbench.scripts.paths import preset_path

SR = fs.SR


def band(y, lo, hi, start, stop):
    x = y[round(start*SR):round(stop*SR)]
    power = abs(np.fft.rfft(x*np.hanning(len(x))))**2
    hz = np.fft.rfftfreq(len(x), 1/SR)
    return 10*np.log10(power[(hz >= lo) & (hz < hi)].sum()+1e-20)


def plain(c, **frets):
    """The same bass with every pluck alike, and with the frets as given."""
    c = copy.deepcopy(c)
    c['pluck'].update({k: 0. for k in fs.SPREADS}, pull_ms=.1)
    c['frets'].update(dead_spots=0., **frets)
    return c


class FrettedStringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = electric_bass.load_config()

    def heard(self, c, pitch=33, lane=2, velocity=100, seconds=1.2, token=0):
        return fs.render(np.array([[480, 0, lane, 0, pitch, velocity, 0, 0, 0, 0, token]], float), round(seconds*SR), 1, c, {})[0]

    def test_gaps_follow_the_action_the_nut_and_the_frets(self):
        level = np.zeros(20)
        gaps = fs.fret_gaps(2., .5, 0., level, 20)
        self.assertAlmostEqual(gaps[0, 0], .5)
        self.assertAlmostEqual(gaps[0, 11], 2.)
        self.assertTrue(np.all(np.isinf(gaps[5, :5])))
        raised = level.copy()
        raised[7] = .1
        self.assertAlmostEqual(gaps[0, 7]-fs.fret_gaps(2., .5, 0., raised, 20)[0, 7], .1)
        self.assertGreater(fs.fret_gaps(2., .5, .2, level, 20)[0, 6], gaps[0, 6])

    def test_a_string_clear_of_its_frets_decays_as_stated(self):
        c = plain(self.c, action_mm=200., nut_mm=100., detune_hz=0., stretch=0., aside=1.)
        c['strings']['decay_t60'] = [[2.]*len(c['strings']['decay_hz'])]*4
        c['pickup']['magnet_mm'] = 1e6
        y = self.heard(c)
        self.assertAlmostEqual(band(y, 40, 5000, .2, .5)-band(y, 40, 5000, .8, 1.1), 60*.6/2, delta=.3)

    def test_striking_the_frets_brings_back_the_highs(self):
        low, high = (self.heard(plain(self.c, action_mm=a, nut_mm=n), velocity=120) for a, n in ((1.5, .3), (200., 100.)))
        self.assertGreater(band(low, 1500, 5000, .15, .5)-band(high, 1500, 5000, .15, .5), 6)

    def test_frets_give_no_energy(self):
        y = self.heard(plain(self.c, action_mm=1.2, nut_mm=.4), velocity=127, seconds=2)
        levels = [band(y, 20, 12000, t, t+.25) for t in np.arange(.1, 1.7, .25)]
        self.assertTrue(np.all(np.diff(levels) < .5))
        self.assertTrue(np.isfinite(y).all())

    def test_no_two_plucks_are_alike_and_each_can_be_repeated(self):
        first, again, second = (self.heard(self.c, token=t, seconds=.4) for t in (1, 1, 2))
        np.testing.assert_array_equal(first, again)
        self.assertGreater(np.std(first-second), .02*np.std(first))

    def test_harder_plucks_are_louder_and_a_pick_is_brighter(self):
        levels = [np.std(self.heard(plain(self.c), velocity=v, seconds=.6)) for v in (20, 45, 80, 120)]
        self.assertTrue(np.all(np.diff(levels) > 0))
        rows = lambda touch: np.array([[480, 0, 1, 0, 45, 60, 0, 0, 0, touch, 0]], float)
        tone = {t: fs.render(rows(t), SR//2, 1, plain(self.c), {})[0] for t in (0, fs.HARD, fs.SOFT)}
        bright = {t: band(y, 2000, 8000, .01, .06)-band(y, 40, 2000, .01, .06) for t, y in tone.items()}
        self.assertGreater(bright[fs.HARD], bright[0])
        self.assertGreater(bright[0], bright[fs.SOFT])

    def test_a_slide_keeps_the_note_and_lands_in_tune(self):
        rows = np.array([[480, 0, 2, 0, 36, 90, 0, 0, 0, 0, 1], [9600, 2, 2, 0, 40, 0, 2400, 0, 0, 0, 1]], float)
        y = fs.render(rows, round(1.4*SR), 1, plain(self.c, stretch=0.), {})[0]
        z = y[round(.5*SR):]
        size = 2**20
        power = abs(np.fft.rfft(z*np.hanning(len(z)), size))
        hz = np.fft.rfftfreq(size, 1/SR)
        near = (hz > 78) & (hz < 87)
        self.assertLess(abs(1200*np.log2(hz[near][power[near].argmax()]/82.407)), 8)

    def test_tables_are_checked(self):
        for table, key, value in (('frets', 'action_mm', 0), ('frets', 'stretch', .5), ('frets', 'aside', 0), ('pluck', 'place_spread', 3),
                                  ('pluck', 'pull_ms', 0), ('pickup', 'magnet_mm', 0), ('frets', 'surprise', 1)):
            with self.subTest(key=key):
                c = copy.deepcopy(self.c)
                c[table][key] = value
                with self.assertRaises(ValueError):
                    fs.check(c)


class FrettedGuitarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = electric_guitar.load_config(preset_path('electric-guitar', 'hollow'))

    def tone(self, c, pitch, string, **k):
        return electric_guitar.render(electric_guitar.note(0, .9, pitch, 80, string, 0, **k), 1., config=c, bypass_amp=True)[0]

    def test_in_tune_with_and_without_a_capo(self):
        for capo, pitch, string in ((0, 40, 6), (0, 57, 4), (0, 71, 1), (3, 60, 3)):
            with self.subTest(pitch=pitch, capo=capo):
                y = self.tone(electric_guitar.configure(self.c, capo=capo), pitch, string)[round(.1*SR):round(.8*SR)]
                size, f = 2**20, 440*2**((pitch-69)/12)
                power = abs(np.fft.rfft(y*np.hanning(len(y)), size))
                hz = np.fft.rfftfreq(size, 1/SR)
                near = (hz > .96*f) & (hz < 1.04*f)
                self.assertLess(abs(1200*np.log2(hz[near][power[near].argmax()]/f)), 10)

    def test_a_choke_stops_the_string(self):
        rows = electric_guitar.note(0, 2, 52, 90, 4, 0)+[[round(.3*SR), 5, 3, 0, 0, 0, 0, 0, 0, .03, 0]]
        y = electric_guitar.render(rows, 1., config=self.c, bypass_amp=True)[0]
        self.assertLess(band(y, 60, 6000, .5, .8), band(y, 60, 6000, .05, .3)-60)

    def test_the_hardest_strokes_still_get_louder_and_the_hard_pick_is_brighter(self):
        c = copy.deepcopy(self.c)
        c['pluck'].update({k: 0. for k in fs.SPREADS})
        play = lambda v, h=0: electric_guitar.render(electric_guitar.note(0, .9, 62, v, 2, 0, hardness=h), 1., config=c, bypass_amp=True)[0]
        self.assertGreater(band(play(127), 100, 6000, .05, .5), band(play(118), 100, 6000, .05, .5)+.5)
        bright = [band(y, 1500, 8000, .02, .3)-band(y, 100, 1000, .02, .3) for y in (play(100), play(100, 2))]
        self.assertGreater(bright[1], bright[0])

    def test_courses_keep_the_waveguide(self):
        with self.assertRaises(ValueError):
            c = copy.deepcopy(self.c)
            c['strings']['course_mix'] = .4
            electric_guitar.render(electric_guitar.note(0, .1, 52, 90, 4, 0), .1, config=c)


if __name__ == '__main__':
    unittest.main()
