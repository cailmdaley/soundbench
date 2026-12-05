# Celesta: playing sheet

Use `model = "celesta"`; MIDI **60–108 (C4–C8)**, at sounding pitch.
Celesta parts are customarily written an octave below sounding; write MIDI at the pitch you want to hear.
Notes outside the compass fail rather than transpose.
There are no keyswitches or pitch bends; CC64 is the only controller.

```toml
[instruments]
celesta = { model = "celesta", gain_db = 0, pan = 0 }

[celesta_model]
preset = "default"
# seed = 7             # picks each bar's small tuning error and the action's noise
# output_gain = 0.1    # lower it if the renderer refuses a clipping stem
```

Each key's hammer strikes a steel bar: its fundamental and a few inharmonic partials, whose ratios and levels change smoothly along the compass.
The action adds a soft knock at the onset.
Each bar carries a small tuning error of its own, the same every time it is struck.
`preset`, `seed` and `output_gain` are the only `celesta_model` options; any other key fails.

| Gesture | MIDI request | Behavior |
| --- | --- | --- |
| Soft / normal / bright stroke | Velocities about 30–60 / 60–95 / 95–127 | Continuous: a harder stroke is louder and brighter, because the hammer leaves the bar sooner and excites more of its upper partials. |
| Damper release | Note-off | The damper falls and the note fades out over a short release. |
| Sustain | CC64 ≥64 down, <64 up | Holds released notes until the pedal lifts; then their dampers fall. No half-pedal. |
| Repeated note | Same key again | Adds a new strike; each strike is damped at its own note-off. |

The pedal applies to the whole track, across its channels.
LilyPond `\sustainOn` / `\sustainOff` emits the supported CC64 messages.
Every note needs an explicit note-off; an unclosed note fails rendering.
Low notes ring for several seconds under the pedal, the top octave for two or three.

The stem ends a few seconds after the MIDI's last event, with a quarter-second fade.
A pedal held to the end rings to that boundary and can produce a cut tail: lift it, or lengthen the last notes, to give the tail room.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization.
Dense fortissimo chords approach full scale at the default gain; the renderer refuses a clipping stem rather than normalizing it, so lower `output_gain`.
The preset is fitted to one sampled celesta at a single dynamic; other velocities follow the hammer's contact model, not recordings.
The resonator boxes under the bars and any sympathetic ringing of undamped bars are not modelled.
