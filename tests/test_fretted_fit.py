"""What string_fit.hearing measures, and that string_fit.fretted finds its way back to a bass it is given."""
import copy
import unittest
import numpy as np
from soundbench.scripts.models import electric_bass
from soundbench.scripts.models.string_fit import fretted, hearing
from soundbench.scripts.paths import preset_path

SR = hearing.SR


def ringing(hz, seconds=1.6, seed=None):
    t = np.arange(round(seconds*SR))/SR
    y = sum(np.sin(2*np.pi*k*hz*t+k)*np.exp(-t*(1+.2*k))/k for k in range(1, 40))
    return y if seed is None else y+.05*np.random.default_rng(seed).standard_normal(len(t))


class HearingTests(unittest.TestCase):
    def test_a_note_is_no_distance_from_itself_and_further_from_a_duller_one(self):
        y = ringing(110)
        dull = np.convolve(y, np.ones(24)/24)[:len(y)]
        duller = np.convolve(y, np.ones(96)/96)[:len(y)]
        a, b, c = (hearing.blocks(x, 0) for x in (y, dull, duller))
        self.assertEqual(hearing.distance(a, a), 0)
        self.assertLess(5, hearing.distance(a, b))
        self.assertLess(hearing.distance(a, b), hearing.distance(a, c))

    def test_the_gain_of_a_file_does_not_matter(self):
        y = ringing(110)
        np.testing.assert_allclose(hearing.blocks(y, -6), hearing.blocks(.01*y, -6), rtol=1e-6)

    def test_hiss_under_a_clean_note_accounts_for_a_hissy_recording(self):
        clean = ringing(196, 3)
        noise = lambda i: .03*np.random.default_rng(i).standard_normal(len(clean))
        recorded = clean+noise(1)
        floor = hearing.hiss([recorded, clean+noise(2)])[0]
        want, n = hearing.blocks(recorded, 0), round(hearing.SECONDS*SR)
        scaled = floor*hearing.power(recorded[:n])[1]
        without, under = (hearing.distance(hearing.blocks(clean, 0, x), want) for x in (0., scaled))
        self.assertGreater(without, 5)
        self.assertLess(under, .5*without)

    def test_likeness_tells_ringing_from_noise(self):
        self.assertGreater(np.nanmin(hearing.likeness(ringing(110), 110)[:2, :3]), .98)
        noise = np.random.default_rng(1).standard_normal(round(1.6*SR))
        self.assertLess(np.nanmax(hearing.likeness(noise, 110)), .8)


class FrettedFitTests(unittest.TestCase):
    def test_every_knob_at_rest_leaves_the_preset_alone(self):
        c = electric_bass.load_config(preset_path('electric-bass', 'default'))
        rest = {n: 1. if log or n == 'taps' else 0. for n, (_, _, log) in fretted.FACTORS.items() if n not in ('highs_4', 'highs_5')}
        moved = fretted.moved(c, rest)
        np.testing.assert_allclose(moved['strings']['decay_t60'], c['strings']['decay_t60'], rtol=1e-3)
        for name in ('swing_mm', 'angle', 'release_ms', 'reach'):
            np.testing.assert_allclose(moved['pluck'][name], c['pluck'][name], rtol=1e-3)

    def test_a_short_search_moves_a_dulled_bass_back(self):
        c = fretted.alike(electric_bass.load_config(preset_path('electric-bass', 'default')))
        bass = fretted.Instrument('electric-bass')
        wanted = {}
        for note in ((28, 3, 2), (43, 1, 2)):
            y, db = bass.play(bass.flat(c), note, 1)
            wanted[note] = 0., hearing.blocks(y, 0), np.zeros(len(hearing.CENTERS)), []
        dulled = copy.deepcopy(c)
        dulled['pickup']['resonant_hz'] = .4*c['pickup']['resonant_hz']
        space = {'resonant_hz': fretted.DIRECT['resonant_hz'][1]}
        found = fretted.search('electric-bass', dulled, wanted, space, 1, None, 3, .3, 1)
        near = [fretted.score(bass, x, wanted, (1,))[0]['near'] for x in (dulled, found)]
        self.assertLess(near[1], .5*near[0])


if __name__ == '__main__':
    unittest.main()
