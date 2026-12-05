# Playing the cello

Use `model = "cello"`. The cello is the fiddle's model (`soundbench.scripts.models.fiddle`) with four strings an octave and a fifth under the violin's, over its own fitted body and player, so every control, gesture and generator key in [the fiddle's sheet](../fiddle/PLAYING.md) works here, along with the dynamics, long-note strokes, late vibrato and pizzicato described in [the viola's sheet](../viola/PLAYING.md).

```toml
[instruments]
cello = { model = "cello" }

[cello_model]
# tuning = [57, 50, 43, 36]   # four MIDI pitches high to low, or "standard"
```

## Compass

| String | Open pitch |
|---|---|
| 1, highest | A3 / MIDI 57 |
| 2 | D3 / 50 |
| 3 | G2 / 43 |
| 4, lowest | C2 / 36 |

Each string plays its open pitch to 24 semitones above, so the compass is MIDI 36–81; a bass line lives in 36–60 and a singing line in 50–72.

## Status

Fitted to Philharmonia cello notes (body, vibrato rate/depth, attack, rosin noise; soft-to-loud tilt measured; hyperbolic Stribeck friction with bow-bite onset, calibrated across MIDI 36–81) and Iowa MIS cello pizzicato (string loss, pluck) with odd pitches held out. No listening approval yet.
