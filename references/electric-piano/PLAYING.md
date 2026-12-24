# Tine electric piano: playing sheet

Use `model = "electric-piano"`; MIDI **28–100 (E1–E7)**, the 73-key range.
There are no keyswitches, program-change presets or track-name gestures.
Every note needs a note-off.
Velocity continuously changes hammer impulse, modal brightness and nonlinear pickup bark; there are no sample-layer boundaries.
CC64 sustain is independent on each MIDI channel.

```toml
[instruments]
keys = { model = "electric-piano", gain_db = 0, pan = 0 }

[electric_piano_model]
preset = "tremolo"

[[controls]]
track = "keys"
bar = 1
beat = 1
control = 92
value = 64
```

`[[controls]]` uses one-based score bar/beat positions and follows the performance clock.
Generators can emit ordinary channel-matched MIDI CC events instead.
LilyPond `\sustainOn` / `\sustainOff` emits the supported CC64 messages.
Set the effect mode before the note-on or in a rest.

| Gesture | MIDI request | Behavior |
| --- | --- | --- |
| Soft / singing / barking strike | Velocities about 35–60 / 60–90 / 95–127 | Continuous hammer/pickup response; use the `bark` preset for much stronger high-velocity bite. |
| Damper release | Note-off, CC64 up | Felt damping has 55 ms amplitude e-fold time, plus a low-frequency felt thump. No pedal means damping begins at note-off. |
| Sustain | CC64 ≥64 down, <64 up | Holds released notes until pedal-up. No half-pedal or sympathetic resonance. Close the final pedal explicitly. |
| Swell / volume | CC11 0–127; default 127 | 10 ms smoothing, volume only; unlike velocity it doesn't change the strike. |
| Effect off / tremolo / stereo vibrato | CC92 **0 / 64 / 127** | Tremolo modulates both channels together. “Stereo vibrato” is the Rhodes suitcase-style **opposed amplitude modulation**, not pitch vibrato. |
| Effect depth | CC93 0–127; preset default about 64 | Depth 0–1, 20 ms smoothing. At full depth each channel ranges from silence to unity. |
| Effect rate | CC94 0–127; default about 53 | **0.5 + 9.5×value/127 Hz**, 20 ms smoothing. CC94=53 is about 4.46 Hz; rate is not tempo-synchronized. |
| Strike size / pickup distance / amp drive | Preset TOML | `hammer.swing` scales every key's tine swing, `pickup.gap` moves every pickup nearer or farther, and `amp.drive` saturates the amplifier; these aren't MIDI CC gestures. |

A pedal held to the end sustains to the render boundary and can produce a cut tail.
Write the final CC64=0 early enough for at least 0.7 s of release; the renderer adds 2 s after the MIDI's end.
Pitch bend, CC1, CC67 and release velocity have no effect.
Retriggering a held pitch starts another independently decaying modal voice; repeated pedal-down notes accumulate rather than choking one another.

## Presets and timbre choice

| Preset | Use |
| --- | --- |
| `default` | A 1977 Rhodes Mark I Stage 73, measured key by key at five strengths; effects off. Soft notes are nearly pure, and hard ones trade the fundamental for the octave. |
| `tremolo` | Same keys, 4.5 Hz tremolo at depth 0.5. |
| `bark` | The same keys struck 1.6 times as hard, with twice the bell and a slowly beating tonebar. An expressive setting, not a fit. |

`default` and `bark` read about −24 LUFS on the same ballad passage before mixing.
Neighboring keys differ in color on purpose: each pickup was set by hand on the measured instrument.

## Useful writing

For a soul ballad, use left-hand roots/octaves around E2–C3, open seventh/ninth voicings around C4–C5, and velocities 60–85.
Pedal each harmony, then clear just before the next root; slow tremolo at depth 0.3–0.55 leaves the phrasing visible.
For gospel-rock fills, use short mixolydian/blues fragments, sixths and clipped dominant voicings around A3–E5, velocities 85–110, with little pedal.
Dense close-position bass chords muddy the pickup; space the bass and keep most chord tones above middle C.
Above D6 (MIDI 86) the last measured key's pickup and decay are held.
Large pedal-down clusters can still clip; the renderer reports clipping rather than normalizing notes or hiding it with a limiter.
