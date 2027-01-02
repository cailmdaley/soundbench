# Playing the rababa

Use `model = "rababa"` for the Egyptian and Nubian spiked skin-resonator folk fiddle (two coupled horsehair/gut strings over a stretched goatskin drumhead and coconut/wood shell resonator).
Track names are ordinary selectors (`rababa`, `drone`, or any Voice name).
Every MIDI note requires a `note_off`.

```toml
[instruments]
rababa = { model = "rababa", gain_db = 0, pan = -0.15 }

[rababa_model]
preset = "default"       # Egyptian/Nubian skin-resonator rababa
tuning = "standard"      # standard (G3D4), D3A3, A3D4, D4G4, D4A4, C4G3, or two MIDI pitches high to low
maqam = "bayati"         # optional maqam from soundbench.scripts.models.maqam
tonic = "D"              # tonic note name or pitch class 0..11
nuance = "24tet"         # 24tet (50c quarter tones) or traditional
bend_range = 2.0         # pitchwheel range in semitones (+/-200c for +/-8192)

[rababa_strings]
melody = 1               # optional selector -> physical string (1 high, 2 low/drone)
drone = 2
```

## Pitch, tunings, and physical strings

Two strings numbered high to low (`1` melody, `2` drone/low):

| String | `standard` (`G3D4`) | `D3A3` | `A3D4` | `D4G4` | `D4A4` | `C4G3` |
|---|---|---|---|---|---|---|
| 1, high | D4 / MIDI 62 | A3 / 57 | D4 / 62 | G4 / 67 | A4 / 69 | C4 / 60 |
| 2, low | G3 / MIDI 55 | D3 / 50 | A3 / 57 | D4 / 62 | D4 / 62 | G3 / 55 |

Each string spans open pitch through open +24 semitones (default compass MIDI **55–86**, or down to MIDI 50 in `D3A3`), with up to 2.5 semitones of negative microtonal bend slack below open strings.
Automatic string assignment picks the lowest finger position on a free playable string; pin strings via `CC20` or `[rababa_strings]` for drones, double stops, and continuous portamento phrases.
All pitches are sounding MIDI pitches.

## Microtonal tuning and pitchwheel

Standard MIDI pitchwheel spans **±200 cents** for ±8192 (`bend_range = 2.0`; `-2048` = `-50` cents, matching LilyPond `\include "arabic.ly"`).
Per-channel pitchwheel state persists across consecutive notes until updated; a reset landing at `note_off` applies to the next note rather than pulling the releasing tail off pitch.
Mid-note pitchwheel messages glide smoothly over 4 ms transitions.
`maqam`, `tonic`, `nuance`, `tuning_cents`, and MIDI pitchwheel compose additively.

## Channel-scoped MIDI controls

Set controllers before `note_on`; `CC2`, `CC4`, `CC8`, and `CC11` also update held notes on that channel.
Use separate channels when controlling a melody voice and an open-string drone independently.

| CC | Meaning and mapping | Starting value |
|---|---|---|
| 1 | Finger vibrato depth: `45 × value/127` cents | 0 off; 45 ≈16 cents for singing sustains |
| 2 | Manual bow normal force (bypasses Helmholtz preview): `0.002 + 0.998 × value/127` N | automatic Helmholtz corridor |
| 4 | Bow speed magnitude: `0.01 + 0.49 × value/127` m/s | 28 ≈0.12 m/s |
| 5 | Slide / portamento duration: `0.01 + 0.99 × value/127` s | 10 ≈0.085 s |
| 8 | Bow contact position β (bridge fraction): `0.04 + 0.26 × value/127` | 44 ≈0.13 |
| 11 | Bow-arm dynamics: `value/127` (faster bow nearer bridge; moves held notes) | 95 ≈0.75 neutral |
| 16 | Upward slide into note: starts `−4 × value/127` semitones below target | 0 off |
| 17 | Downward slide into note: starts `+4 × value/127` semitones above target | 0 off |
| 20 | Physical string pin: `0` auto, `1` high string, `2` low/drone string | 0 |
| 22 | Bow style: `0` normal Helmholtz guard, `1` surface, `2` crunch, `3` raw | 0 |
| 23 | Phrase ending: `0` infer from gap, `1` decrescendo, `2` continue | 0 |
| 25 | Vibrato delay: `2 × value/127` s | 13 ≈0.20 s |
| 26 | Vibrato rate: `3.5 + 5.0 × value/127` Hz | 53 ≈5.6 Hz |
| 27 | Grit / rosin texture: `value/127` (sweet 0 to gritty 1) | 44 ≈0.35 |
| 28 | Pizzicato: `0..63` bowed, `64..127` plucked | 0 |
| 65 | Fretless portamento: `64..127` glides smoothly from preceding note on the same string (gap ≤ 60 ms) | 0 |
| 68 | Slurred bow continuation: `64..127` keeps the active bow stroke across adjacent notes (gap ≤ 15 ms) | 0 |

## Gestures

- **Open drone + melody**: Hold the open low string (`G3 = 55`) on string 2 (`CC20 = 2`, channel 1) while playing ornamented melody on string 1 (`CC20 = 1`, channel 0).
- **Sa'idi fretless portamento**: Enable `CC65 = 127` and `CC68 = 127` with `CC5` controlling glide duration (`85 ms` default) for half-cosine slides between connected pitches on string 1.
- **Approach slides**: Set `CC16` (slide up from below) or `CC17` (slide down from above) before `note_on` and reset to `0` afterward; ensure upward slides stay at or above the string's open pitch.

## Generator API

```python
from soundbench.scripts.models.rababa import load_config, render

rows = [
    dict(time=0.0, off=0.7, pitch=62.0, velocity=92, string=1),
    dict(time=0.7, off=1.4, pitch=63.5, velocity=96, string=1, slur=True, portamento=True),
    dict(time=0.0, off=1.4, pitch=55.0, velocity=64, string=2, vibrato=0.0),
]
audio = render(rows, 3.0, config=load_config())[0]
```

Required note keys: `time`, `off` (seconds), `pitch`, `velocity`.
Optional keys: `string` (`1..2`), `owner`, `slur`, `portamento`, `bend`, `slide` (`-4..4`), `slide_seconds` (`0.01..1`), `force`, `speed`, `position`, `vibrato` (`0..45` cents), `vibrato_delay`, `vibrato_rate`, `grit` (`0..1`), `dynamics` (`0..1`), `pizz`, `bow_style`, `phrase_end`, `stroke_seconds`, `player`, and continuous `controls=[(dt, "force"|"speed"|"position"|"dynamics"|"bend", value), ...]`.
Pass `channels=1` for mono per owner, or `diagnostics=True` for string assignment and Helmholtz decisions.
