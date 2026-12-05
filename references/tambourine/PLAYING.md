# Tambourine: playing sheet

```toml
[instruments]
tambourine = { model = "tambourine", gain_db = 0, pan = 0.25 }

[tambourine_model]
preset = "default"
# seed = 7             # picks the hand's small variations; same seed and score, same audio
# output_gain = 0.0015 # lower it if the renderer refuses a clipping stem
```

The hand puts energy into the loose jingle pairs; they collide while that energy lasts and settle once it falls below what it takes to lift them.
A harder stroke rattles louder, denser and a little longer before the jingles settle.
Each jingle pair is tuned slightly differently from its neighbours, and the frame hears every collision.
`preset`, `seed` and `output_gain` are the only `tambourine_model` options; any other key fails.

Use a named pitched MIDI voice (`tambourine` here), **not** LilyPond `\drummode` with the GM map (GM key 54 isn't a gesture here).
All keys select gestures; there are no keyswitches, pitch bends or CCs.

| MIDI | LilyPond absolute pitch | Gesture | Note length | Useful velocity |
| --- | --- | --- | --- | --- |
| 60 (C4) | `c'` | Shake: one stroke of the hand | Ignored after the stroke | 50–100 |
| 61 (C♯4) | `cis'` | Palm on the head: the head sounds and the jingles jump | Ignored after the hit | 40–90 |
| 62 (D4) | `d'` | Shake roll: a fast tremolo of alternating strokes | The hand stops at note-off | 40–90 |
| 63 (D♯4) | `dis'` | Fingertip tap: stirs the jingles lightly, no head tone | Ignored after the tap | 60–110 |

All other keys fail.
Velocity 1–127 is continuous above a threshold; the ranges above come from the model's level response, not from listening.
A stroke too soft to lift the jingles leaves them silent: a shake below about velocity 21, a roll below about 14, a tap below about 50.
The tap is much quieter than a shake at the same velocity.

## Push and pull

Consecutive shakes (key 60) less than 0.6 s apart alternate push and pull, as a hand does.
The first shake after a gap of 0.6 s or more is a push; the next is a pull, and so on.
The pull is softer and lands a few milliseconds late.
Eighth notes at quarter = 120 therefore lean onto every beat: put accents on the pushes, and shape dynamics with velocity on top of the lean.
To make every shake a push, space them at least 0.6 s apart.
Rolls, palms and taps don't change the alternation.
Every stroke also varies a little in time and level, so repeated shakes never sound machine-identical.
A stroke's energy is spread over a few tens of milliseconds centred on the onset, so the rattle starts slightly before the written time.

## Release

Every note needs an explicit note-off; an unclosed note fails rendering.
Shakes, palms and taps ring their natural tail whatever the note length: the jingles rattle until they settle.
A roll stops striking at note-off, and the jingles settle within a fraction of a second.
There is no choke or damping gesture.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization: eighth-note shakes at velocity 76 with a palm on the backbeat at velocity 100 sit near −27 LUFS, and velocity 127 peaks near −7 dBFS.
For a pop backbeat, accent the shake (key 60 at 100–115) rather than the palm: the palm brings the head's low ring, a thump a pop tambourine's backbeat doesn't have.
The head rings for over a second, longer than a real head after a palm stroke, whose early decay is much faster.
The preset is fitted to a concert tambourine's palm hits and shake rolls.
A single shake falls 30 dB below its peak 190–285 ms later (velocity 60–112); an eighth at quarter = 116 lasts 259 ms, and real single shakes fall that far in 150–220 ms.
In eighths at quarter = 116 each stroke rises a median 29 dB above the lowest level since the previous one; at 160 BPM, 17 dB, where a real player's rise 35 dB. At fast tempos the strokes blur into a continuous rattle.
Single shakes are not among the fitted takes: their level against rolls follows the shaker, whose shakes and rolls were fitted together.
At velocity 80, over each gesture's loudest 100 ms, a roll sits about 8 dB above a single shake, a palm hit about 4 dB above it and a tap about 15 dB below.
Against a real player's eighths, loudness-matched, it puts about the same share of its energy above 10 kHz (1 dB more), less between 5 and 10 kHz and far more below 5 kHz: fuller in the middle, not harsher on top.
There is no thumb roll, no hand-muted jingles and no control over shake direction beyond the alternation.
