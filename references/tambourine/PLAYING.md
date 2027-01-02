# Tambourine: playing sheet

```toml
[instruments]
tambourine = { model = "tambourine", gain_db = 0, pan = 0.25 }

[tambourine_model]
preset = "default"
# seed = 7             # picks the hand's small variations; same seed and score, same audio
# output_gain = 0.0048 # lower it if the renderer refuses a clipping stem
```

The hand puts kinetic energy into ten loose jingle pairs; they collide while their rattle speed lasts and lose speed to viscous collision damping plus a small dry (Coulomb) pin friction that settles the free rattle to exact zero in finite time without a velocity dead zone.
Post-stroke hand arrest (`arrest`) is what separates rhythmic strokes: after a shake's throw or a roll ends, the hand adds damping to arrest the frame, while palm hits and fingertip taps leave the frame open so the jingles rattle freely.
Each jingle pair rings through a two-zero bandpass modal bank (zeros at DC for a +6 dB/oct low-frequency roll-off and at Nyquist, with independent per-object modal signs), tuned slightly differently from its neighbours, and the damped wooden frame hears every collision.
`preset`, `seed` and `output_gain` are the only `tambourine_model` options; any other key fails.

Use a named pitched MIDI voice (`tambourine` here), **not** LilyPond `\drummode` with the GM map (GM key 54 isn't a gesture here).
All keys select gestures; there are no keyswitches, pitch bends or CCs.

| MIDI | LilyPond absolute pitch | Gesture | Note length | Useful velocity |
| --- | --- | --- | --- | --- |
| 60 (C4) | `c'` | Shake: one throw of the hand, arrested afterward | Ignored after the stroke | 50–115 |
| 61 (C♯4) | `cis'` | Palm on the head: the head sounds and the jingles jump freely | Ignored after the hit | 40–100 |
| 62 (D4) | `d'` | Shake roll: a fast tremolo of alternating strokes | The hand arrests at note-off | 40–100 |
| 63 (D♯4) | `dis'` | Fingertip tap: stirs the jingles lightly, no head tone | Ignored after the tap | 60–115 |

All other keys fail.
Velocity 1–127 is continuous with no hard threshold: shakes, palm hits and rolls sound down to velocity 1, and fingertip taps down to about velocity 3 (softer taps can stochastically draw zero collisions).
The tap is much quieter than a shake at the same velocity.

## Push and pull

Consecutive shakes (key 60) less than 0.6 s apart alternate push and pull, as a hand does.
The first shake after a gap of 0.6 s or more is a push; the next is a pull, and so on.
The pull carries 0.77 of the push's energy and lands 12 ms late (measured from Freesound 219269).
Eighth notes therefore lean onto every beat: put accents on the pushes, and shape dynamics with velocity on top of the lean.
To make every shake a push, space them at least 0.6 s apart.
Rolls, palms and taps don't change the alternation.
Every stroke also varies a little in time (`timing_ms = 6`) and energy (`level_db = 1.2`, giving ~1.7–2.1 dB stroke-to-stroke audio scatter), so repeated shakes never repeat verbatim (consecutive beat-1 stroke correlations stay near 0.1 or below).
A shake's energy is spread over 22 ms centred on the onset, so the rattle starts slightly before the written time.

## Release

Every note needs an explicit note-off; an unclosed note fails rendering.
Shakes are arrested by the hand once their 22 ms throw finishes and drop 30 dB below their peak in about 135–160 ms (velocity 40–112), independent of note length.
Palms and taps leave the frame free until the next gesture: after a palm hit the head (150–1500 Hz) drops 20 dB in about 105 ms and 30 dB in about 160 ms (gone inside 0.4 s, matching Iowa's `pp` 250 ms and `mf` 180 ms and slightly longer than `ff` 120 ms), while the free jingles drop 30 dB in about 240–285 ms and settle cleanly to zero in finite time via dry pin friction.
Because there is one hand holding the frame, a shake played shortly after a palm hit arrests the remaining free rattle once the shake's throw ends; a palm hit played after a shake opens the frame and rings freely.
A roll stops striking at note-off and is arrested by the hand within a fraction of a second.
There is no separate choke or damping controller.

## Balance and limits

Not yet heard by a human; checked by measurement against recordings.
The stem is mono, with fixed gain and no normalization: eighth-note shakes at velocity 76 with an accented shake on the backbeat at velocity 112 (`q = 116`) sit near −30.5 LUFS; replacing the backbeat with a velocity 100 palm hit sits near −27.0 LUFS.
Velocity 127 peaks near −11.5 dBFS on a shake, −4.1 dBFS on a palm hit, −14.5 dBFS on a roll and −25.7 dBFS on a tap.
For a pop backbeat, accent the shake (key 60 at 100–115) rather than the palm: the palm brings the head's low thump.
The preset is fitted jointly to VCSL Tambourine 2 (shakes, rim hits and rolls), VCSL Tambourine 1 (shakes) and University of Iowa MIS concert tambourine palm hits and shake rolls, with room reverb tails floored out of the envelope loss and six takes held out across all three instruments.
In shaken eighths (v76 with v112 backbeats), each stroke rises above the preceding trough by a median ~31–32 dB at 160 BPM (the reference player, Freesound 219269 at 160 BPM, rises ~35 dB), ~40 dB at 132 BPM, ~45 dB at 116 BPM, and ~20 dB in sixteenths at 116 BPM (only 160 BPM has a reference player recording; 116 and 132 BPM are measured on the model alone).
At velocity 80, over each gesture's loudest 100 ms, a roll sits +0.6 dB against a single shake, a palm hit +6.2 dB and a tap −15.6 dB.
Against the reference player's 160 BPM eighths, loudness-matched, every octave band from 300 Hz to 16 kHz lies within 3 dB (no excess below 3 kHz).
Rolls are smoother than VCSL's recorded rolls (3–5 dB vs 10–15 dB stroke-rate modulation; grain ~2.0 vs 2.6–2.8) and do not excite the head resonance as Iowa's concert rolls do.
There is no thumb roll, no hand-muted jingles and no control over shake direction beyond the alternation.

## Egyptian riqq (`preset = "riqq"`)

Selecting `preset = "riqq"` switches the tambourine model to an Egyptian hammered brass-jingle riqq with an 8-mode stretched skin/mylar head (including velocity-dependent tension pitch bend and sympathetic jingle buzz), flexural doublet splitting and soft-to-loud brass brightness coupling, and a 7-stroke MIDI map:

| MIDI | LilyPond absolute pitch | Gesture | Note length | Useful velocity |
| --- | --- | --- | --- | --- |
| 60 (C4) | `c'` | Shake: hand throw with post-stroke frame arrest | Ignored after the stroke | 50–115 |
| 61 (C♯4) | `cis'` | Dum: open center skin stroke with tension pitch drop and free jingle rattle | Ignored after the hit | 45–120 |
| 62 (D4) | `d'` | Roll: held tremolo of alternating strokes, arrested at note-off | Held to note-off | 40–110 |
| 63 (D♯4) | `dis'` | Tak: crisp dominant-hand rim stroke with upper head partials and brass ping | Ignored after the hit | 55–120 |
| 64 (E4) | `e'` | Ka: softer off-hand rim stroke for maqsum and baladi fills | Ignored after the hit | 40–105 |
| 65 (F4) | `f'` | Slap (sak): muted palm slap that chokes any ringing prior stroke and arrests jingles | Ignored after the hit | 60–120 |
| 66 (F♯4) | `fis'` | Jingle hit: direct hammered brass zill strike with long metallic shimmer | Ignored after the hit | 55–120 |
