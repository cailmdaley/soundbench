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
# output_gain = 0.11   # lower it if the renderer refuses a clipping stem
```

Each key's hammer strikes a steel bar: its fundamental and a few inharmonic partials, whose ratios and levels change smoothly along the compass.
The action adds a soft knock at the onset.
Each bar carries a small tuning error of its own, the same every time it is struck.
`preset`, `seed` and `output_gain` are the only `celesta_model` options; any other key fails.

| Gesture | MIDI request | Behavior |
| --- | --- | --- |
| Soft / normal / bright stroke | Velocities about 30–60 / 60–95 / 95–127 | Continuous: a harder stroke is louder and brighter, because the hammer leaves the bar sooner and excites more of its upper partials; above about C6 the partials already lie past the contact's reach, and a harder stroke is mostly just louder. |
| Damper release | Note-off | The damper falls and the note fades out over a short release. |
| Sustain | CC64 ≥64 down, <64 up | Holds released notes until the pedal lifts; then their dampers fall. No half-pedal. |
| Repeated note | Same key again | Adds a new strike to the bar. A key has one damper: it falls once the key is up and the pedal is up, so while a later strike of the same key is held, earlier strikes keep ringing. |

The pedal applies to the whole track, across its channels.
A pedal change and a note-off at the same instant take effect in the order the MIDI file lists them.
LilyPond `\sustainOn` / `\sustainOff` emits the supported CC64 messages.
Every note needs an explicit note-off; an unclosed note fails rendering.
Low notes ring for several seconds under the pedal, the top octave for two or three.

The stem ends a few seconds after the MIDI's last event, with a quarter-second fade.
A pedal held to the end rings to that boundary and can produce a cut tail: lift it, or lengthen the last notes, to give the tail room.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization: an eighth-note figure at velocity 90 sits near −24 LUFS, and velocity 127 peaks near −15 dBFS.
The preset is fitted to one sampled celesta at a single dynamic; other velocities follow the hammer's contact model, not recordings.
The resonator boxes under the bars and any sympathetic ringing of undamped bars are not modelled.
