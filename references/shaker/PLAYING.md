# Shaker: playing sheet

```toml
[instruments]
shaker = { model = "shaker", gain_db = 0, pan = -0.25 }

[shaker_model]
preset = "default"
# seed = 7             # picks the hand's small variations; same seed and score, same audio
# output_gain = 0.00065 # lower it if the renderer refuses a clipping stem
```

Each stroke of the hand throws the beads against the shell; their impacts make a dense grain coloured by the shell's resonance, and they settle once the stroke's energy falls below what it takes to lift them.
A harder stroke is louder, denser and a little longer.
`preset`, `seed` and `output_gain` are the only `shaker_model` options; any other key fails.

Use a named pitched MIDI voice (`shaker` here), not LilyPond `\drummode` with the GM map.
There are no keyswitches, pitch bends or CCs.

| MIDI | LilyPond absolute pitch | Gesture | Note length | Useful velocity |
| --- | --- | --- | --- | --- |
| 60 (C4) | `c'` | Shake: one stroke of the hand | Ignored after the stroke | 50–110 |
| 62 (D4) | `d'` | Roll: a fast tremolo of alternating strokes | The hand stops at note-off | 40–100 |

All other keys fail.
Velocity is continuous above a threshold; the ranges above come from the model's level response, not from listening.
A stroke too soft to lift the beads leaves them silent: a shake below about velocity 5, a roll below about 3.

## Push and pull

Consecutive shakes (key 60) less than 0.6 s apart alternate push and pull, as a hand does.
The first shake after a gap of 0.6 s or more is a push; the next is a pull, and so on.
The pull is softer and lands a few milliseconds late, so straight eighths or sixteenths lean onto the beat without any velocity shaping.
Put accents on the pushes; to make every shake a push, space them at least 0.6 s apart.
A roll doesn't change the alternation.
Every stroke also varies a little in time and level, so a repeated pattern never sounds machine-identical.
A stroke's energy is spread over a few tens of milliseconds centred on the onset, so the grain starts slightly before the written time.

## Release

Every note needs an explicit note-off; an unclosed note fails rendering.
A shake rings its natural tail whatever the note length.
A roll stops striking at note-off, and the beads settle within a fraction of a second.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization: eighth-note shakes at velocity 80 sit near −31 LUFS, and velocity 127 peaks near −3 dBFS; the renderer refuses a clipping stem rather than normalizing it.
Single shakes follow the recordings' envelopes, whose last tenth of a second is gate-trimmed in the samples, so the very end of a shake's decay is unmeasured.
At one velocity a roll's sustained level sits about 7 dB above a single shake, close to the fitted recordings.
The preset is fitted to a small bead shaker's single shakes and fast rolls; the push/pull lean is measured from a recorded shaker loop.
The beads are one grain source, not individually tracked: there is no swirl, no tilt-and-pour and no egg-shaker slap.
