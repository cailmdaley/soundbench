# Brass, clarinet and flute — composer sheet

Five monophonic wind models in `soundbench/scripts/models/chamber_winds.py`.
Each is a self-sustained oscillator (lips, reed or air jet) on a waveguide bore; the pitch that sounds is the bore resonance the oscillator locks onto, so notes slot, attacks take a few cycles to speak, and loud playing is brighter because the oscillator itself saturates.

```toml
[instruments]
trumpet = { model = "trumpet", gain_db = 0, pan = 0.15 }
french-horn = { model = "french-horn", gain_db = 0, pan = -0.25 }
trombone = { model = "trombone", gain_db = 0, pan = 0.25 }
clarinet = { model = "clarinet", gain_db = 0, pan = -0.15 }
flute = { model = "flute", gain_db = 0, pan = -0.3 }
[trumpet_model]
preset = "flugelhorn"   # default, anechoic, flugelhorn, harmon, or a file of your own
# Optional: output_gain overrides the preset's calibrated gain (use gain_db above for mix balance).
```

**Write sounding pitch.** No transposition: the trumpet, horn, trombone and clarinet sound what is written in the MIDI.
One track per player. Simultaneous onsets fail; an onset while a note sounds takes the instrument over.
The renderer rejects notes outside the compass, missing note-offs and nonpositive durations. CC64 does nothing.

| Model | Compass (MIDI) | Registers |
| --- | --- | --- |
| `trumpet` | 52–84 (E3–C6) | The valve combination (0–6 semitones) sets the bore; the lips choose a partial 2–10 of its harmonic series (never the flat 7th). |
| `french-horn` | 41–77 (F2–F5) | A double horn: the B-flat side from F3 = 53 up, the longer F side below. Partials 2–12. |
| `trombone` | 40–70 (E2–B♭4) | Seven slide positions; partials 2–8. |
| `clarinet` | 50–84 (D3–C6) | Chalumeau and throat (to G♯4 = 68) on the bore's first mode; clarion (A4 = 69 up) on the third mode, a twelfth over its chalumeau fingering, with the register hole open. No altissimo. |
| `flute` | 60–96 (C4–C7) | First octave on the first mode; second octave (D5 = 74 up) overblown from the first octave's fingerings; third octave (D6 = 86 up) on the third mode. |

## Dynamics

Velocity sets the player's blowing pressure geometrically between the preset's two `pressure` values (`pressure[0]·(pressure[1]/pressure[0])^(velocity/127)`), so soft notes sit just above the threshold of speaking; the fit pinned velocity 32 to the recordings' pp, 72 to mf and 112 to ff.
Every note of each compass speaks at velocities 32, 72 and 112 (the tests check each one, in every preset).
Velocity changes both level and colour: there is no separate loudness knob inside the instrument.

## Gestures

| Score request | MIDI | Result |
| --- | --- | --- |
| Tongued note | A note that starts after the previous one ends | The tongue's release lets the breath in within a millisecond or so, then it settles over `attack_s`; a short noise burst marks the tongue. A brass player has already pitched the note, so the release starts the lips moving at that pitch (`tongue`, a fraction of blowing pressure) and the bore takes over within a few periods: 20–40 ms, as in the recordings. The clarinet and flute start from rest. |
| Slur / legato | The next note starts before the previous note-off (overlap), or CC68 ≥ 64 with a gap of at most `slur_s` | Breath carries on; fingers, valves and lips move. A brass player's lips glide over about 10 ms, so a lip slur between partials of one valve combination breaks over cleanly; a valve slur passes through a short transitional sound. |
| Crescendo / diminuendo through a held note | CC2 (breath pressure), 96 nominal, 0–127 | Physical: louder *and* brighter, as a player's breath does. Very high values can overblow a flute or crack a high trumpet note. |
| Written level arc without timbre change | CC11, 0 silent, 127 full | A 12-Hz-smoothed output level after the instrument. |
| Vibrato | CC1, 0 off (default), 127 full | ± `vibrato_cents` at `vibrato_hz`. Brass: lips plus partial bore coupling (hand vibrato, ~60% depth). Flute: breath modulation, so level swings with pitch. Clarinet: bore pitch modulation (approximating jaw vibrato). |
| Pitch bend | MIDI pitch wheel (±2 semitones) | Smoothly bends the sounding pitch across the bore and lips/reed/jet. |

Even with CC1 at 0 a player's breath is never perfectly still: `tremor_cents` (about 2 cents at 1.5–6 Hz); set it to 0 for a machine-steady line.

## Presets

| Preset | What it is |
| --- | --- |
| `trumpet/default` | Open B-flat trumpet fitted to one player's sustained notes, soft and loud, a few feet away in a room: round when soft, brassy when pushed. |
| `trumpet/anechoic` | Open B-flat trumpet fitted to anechoic notes at pp, mf and ff: close and bright at every dynamic. |
| `trumpet/flugelhorn` | Wider, conical bore and deep cup: lower bell cutoff, little wave steepening, darker than the trumpet at every dynamic. Fitted to how one player's flugelhorn differs from their trumpet. |
| `french-horn/default` | Double horn with the hand in the bell, fitted to sustained notes at up to four dynamics. Low notes at soft dynamics take a tenth of a second to bloom. |
| `trombone/default` | Tenor trombone fitted to sustained notes at three dynamics; above F4 = 65 the fit is extrapolated. |
| `trumpet/harmon` | A harmon mute in the bell: its transmission peaks and troughs, fitted to recorded harmon-muted sustains. Nasal, close, quiet. |
| `clarinet/default` | B-flat clarinet fitted to one player's sustained notes at three dynamics, a few feet away in a room: hollow and reedy in the low register. |
| `clarinet/anechoic` | B-flat clarinet fitted to anechoic isolated notes: darker, with fewer upper harmonics. |
| `flute/default` | Concert flute fitted to anechoic isolated notes, non-vibrato. |

## Approximations

- A brass bore is an equivalent cone: its resonances are an exact harmonic series of the pedal, so partials are in tune with each other where a real instrument's are not; valve combinations and slide positions are perfectly in tune (the player's slides). The mouthpiece cup is an output peak (`formant_hz`, `formant_db`), not a lumped element in the loop.
- The clarinet's tone-hole lattice is one low-pass reflection at the open end, a loss that delays every frequency alike (`even_loss_hz`, which keeps the low register's even harmonics weak), and a radiation shelf; the register hole is placed exactly at the sounding mode's pressure node.
- The flute's jet is a delay, a low-pass and a tanh profile with an offset, not a fluid simulation; the player's jet length is set per note so pitch and register are right, and blowing harder does not sharpen the pitch as it does on a real flute.
- `tuning_cents` (one entry per compass note) holds the per-note correction the fit measured at mf so the model plays equal temperament; it is a player's correction, not the instrument's construction.
- Mutes are filters on the radiated sound; a real mute also changes how notes slot.
