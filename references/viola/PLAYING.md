# Playing the viola

Use `model = "viola"`. The viola is the fiddle's model (`soundbench.scripts.models.fiddle`) with four strings a fifth lower and its own fitted body and player, so every control, gesture and generator key in [the fiddle's sheet](../fiddle/PLAYING.md) works here; this page says what differs.

```toml
[instruments]
viola = { model = "viola" }

[viola_model]
# preset = "drone"      # steel strings, pickup and valve amp, for held open-string drones
# tuning = [69, 62, 55, 48]   # four MIDI pitches high to low, or "standard"

[viola_strings]
drone = 2                # optional selector -> physical string, high to low
```

## Compass

| String | Open pitch |
|---|---|
| 1, highest | A4 / MIDI 69 |
| 2 | D4 / 62 |
| 3 | G3 / 55 |
| 4, lowest | C3 / 48 |

Each string plays its open pitch to 24 semitones above, so the compass is MIDI 48–93; the singing range is 48–84.

## What a viola score uses

- **Dynamics:** CC11 (or the note key `dynamics`, 0–1, 0.75 neutral) is the bow arm: louder plays a faster bow nearer the bridge, moving level smoothly over roughly 12 dB while keeping Helmholtz motion clean. It moves held notes, so a CC11 ramp is a crescendo or diminuendo through one long note. Velocity stays a level at note-on.
- **Long notes turn the bow** every `stroke_seconds` (about 3 s, slightly uneven), with a short dip in bow speed; notes that start together share the bow. A note's `stroke_seconds` overrides it; 0 holds one stroke.
- **Vibrato** arrives late in long notes: it waits, then grows in over the preset's ramp. Notes shorter than `vibrato_after` seconds have none. CC1 sets the depth as on the fiddle.
- **Pizzicato:** CC28 ≥ 64 before note-on (or `pizz=True`) plucks the string with a fingertip near the end of the fingerboard; the note-off lifts the finger. Velocity sets how hard.
- **Legato:** slur as on the fiddle (CC68 = 127 at the destination's note-on, starting exactly at the previous note-off): on one string the bow keeps going and only the finger moves.

## Drone preset

`preset = "drone"` is a viola strung with steel guitar strings, read by a magnetic pickup near the bridge into a small valve amplifier and loudspeaker (`soundbench/scripts/models/amplifier.py`, shared with the electric guitar), bowed hard and long. Hold open strings: D4 on string 2 and A4 on string 1, together for the fifth.

- **CC12 (or `drive`, 0–1, default 0.35) is the grit.** It is the pickup's volume knob: up drives the valves harder (and keeps the treble a passive knob loses when turned down), and the player digs in with the bow as it goes up. Around 0.2–0.3 it is a dark, steady hum to sit under a song; 0.8–1 bites. It moves while notes are held, and the latest value anywhere wins.
- The bow turns about every 4 s without an audible gap, and the contact point, pressure and speed wander slowly, so the drone's colour keeps moving.
- The amplifier processes each part (owner) separately.

## Status

Fitted to Philharmonia viola notes (body, vibrato rate/depth, attack, rosin noise; pizzicato string loss and pluck from Philharmonia plucks; soft-to-loud tilt measured; hyperbolic Stribeck friction with bow-bite onset, calibrated across MIDI 48–93) with odd pitches held out; the report is the fit's output, not bundled. The drone preset's settings were chosen against comb-filtered mix-proxy measurements of John Cale's viola on three Velvet Underground recordings (*Venus in Furs*, *Heroin*, *The Black Angel's Death Song*), not isolated stems. No listening approval yet.
