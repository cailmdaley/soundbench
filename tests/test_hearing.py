import unittest

import numpy as np

import soundbench
from soundbench import Note
from soundbench.hearing import SR, whistle


def beeps(w):
    """Real riqq and mazhar recordings reach share 0.29 at -29 dB; a beeping cymbal had 0.77 at -12 dB."""
    return w["share"] > 0.5 and w["level_db"] > -24


class Whistle(unittest.TestCase):
    def test_tells_a_beep_from_a_pitched_note(self):
        t = np.arange(4 * SR) / SR
        noise = np.random.default_rng(1).normal(0, 0.01, len(t))
        note = sum(np.sin(2 * np.pi * 440 * k * t) / k for k in range(1, 12))
        self.assertTrue(beeps(whistle(noise + 0.1 * np.sin(2 * np.pi * 2628 * t))))
        self.assertFalse(beeps(whistle(noise + 0.1 * note)))

    def test_finger_cymbals_over_drums_do_not_beep(self):
        notes = []
        for bar in range(4):
            for i, key in enumerate((48, 50, 49, 50, 48, 48, 49, 50)):
                notes.append(Note(key, bar * 1.6 + i * 0.2, 0.12, 100))
            notes += [Note(54, bar * 1.6, 0.12, 80), Note(55, bar * 1.6 + 0.4, 0.08, 72), Note(54, bar * 1.6 + 0.8, 0.12, 80)]
        audio, sr = soundbench.render("hand-percussion", notes, preset="cairo")
        w = whistle(audio[: int(6.4 * sr)], sr)
        self.assertFalse(beeps(w), w)

    def test_finger_cymbals_ring_only_while_held(self):
        def late(duration):
            audio, sr = soundbench.render("hand-percussion", [Note(54, 0.0, duration, 100)], preset="cairo")
            return np.sqrt(np.mean(audio[int(0.8 * sr): sr] ** 2))
        self.assertLess(late(0.1), 0.01 * late(2.0))


if __name__ == "__main__":
    unittest.main()
