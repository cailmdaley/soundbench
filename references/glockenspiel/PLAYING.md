# Glockenspiel: playing sheet

Use `model = "glockenspiel"`; MIDI **72–112 (C5–E8)**, at sounding pitch.
Glockenspiel parts are customarily written two octaves below sounding; write MIDI at the pitch you want to hear.
Notes outside the compass fail rather than transpose.
There are no keyswitches, pitch bends or CCs; CC64 has no effect.

```toml
[instruments]
glock = { model = "glockenspiel", gain_db = 0, pan = 0 }

[glockenspiel_model]
preset = "default"
# seed = 7             # picks each bar's small tuning error and the mallet noise
# output_gain = 0.056  # lower it if the renderer refuses a clipping stem
```

Each bar is a set of damped modes: its fundamental and a few inharmonic partials, whose ratios and levels change smoothly along the compass.
A hard plastic mallet adds a short click at the onset.
Each bar carries a small tuning error of its own, the same every time it is struck.
`preset`, `seed` and `output_gain` are the only `glockenspiel_model` options; any other key fails.

| Gesture | MIDI request | Behavior |
| --- | --- | --- |
| Soft / normal / bright stroke | Velocities about 30–60 / 60–95 / 95–127 | Continuous: a harder stroke is louder and brighter, because the mallet leaves the bar sooner and excites more of its upper partials; above about C7 the partials already lie past the contact's reach, and a harder stroke is mostly just louder; the click brightens too. |
| Release | Note-off | None: a glockenspiel has no dampers, and every note rings its full natural decay whatever its length. |
| Repeated note | Same key again | Adds a new strike to the bar's ring; it doesn't stop the earlier one. |

Low bars ring for many seconds, the top octave for a second or two.
Fast passages blur together as they would on the instrument; a player's hand damping isn't modelled, so leave space where the harmony changes.
Every note still needs an explicit note-off; an unclosed note fails rendering.

The stem ends a few seconds after the MIDI's last event, with a quarter-second fade.
A low final note can be cut before it has died away: lengthen its note (the length doesn't damp it) to give the tail room.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization: an eighth-note figure at velocity 90 sits near −24 LUFS, and velocity 127 peaks near −14 dBFS.
The mallet click in the top octave (above about MIDI 100) is still louder than the recordings'.
The preset is fitted to plastic-mallet notes at one loud dynamic; softer strokes follow the mallet's contact model, not recordings.
There is one mallet: no brass or rubber mallets, dead strokes, hand-damped notes or rolls (write repeated notes instead).
