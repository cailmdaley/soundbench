# Kisir and simsimiyya playing contract

Physical model of the Nubian skin-headed bowl lyre (`kisir` / `tanbura`) and the bright Suez / Red Sea lyre (`simsimiyya`).
Traveling-wave strings couple through a shared bridge port to a circular stretched-skin modal drumhead, shallow bowl cavity, and an envelope-relative soft-knee grazing bridge shimmer.

## Presets and open tunings

- `default` (Nubian kisir / tanbura): five strings in Nubian pentatonic tuning **D3 (50), E3 (52), G3 (55), A3 (57), B3 (59)**, warm skin-head resonance, and moderate grazing bridge buzz.
- `simsimiyya` (Suez / Red Sea lyre): seven strings in **D3 (50), E3 (52), G3 (55), A3 (57), B3 (59), D4 (62), E4 (64)**, brighter nail/plectrum attack, longer sustain, and lighter bridge shimmer.

Playable range spans from 2.5 semitones below the lowest open string up to `max_stop` (24 semitones) above the highest open string, allowing quarter-tone half-flats and downward pitchwheel bends on open strings.

```toml
[instruments]
kisir = { model = "kisir", gain_db = 0, pan = 0.2 }

[kisir_model]
preset = "default"          # "default" or "simsimiyya"
maqam = "nubian-pentatonic" # or "bayati", "rast", "hijaz", "equal", ...
tonic = "D"                 # note name or pitch class 0..11
nuance = "24tet"            # "24tet" or "traditional"
bend_range = 2.0            # MIDI pitchwheel semitones (+/-200 cents default)
buzz = 0.11                 # bridge buzz shimmer amount (0..1)
strum_ms = 16.0             # default strum-and-block sweep duration (2..80 ms)
let_ring = false            # true to ignore note-off damping globally
# tuning = [50, 52, 55, 57, 59]  # optional custom open MIDI pitches (3..12 strings)
```

## MIDI controls

Controllers are per channel on each note-bearing MIDI track and latch at note-on.
Standard MIDI pitchwheel uses `bend_range = 2.0` semitones (±200 cents for ±8192, matching LilyPond `arabic.ly` quarter tones) and persists per channel across consecutive notes until changed.

| Control | Range | Behavior |
|---|---|---|
| Pitchwheel | −8192..+8191 | ±200 cents by default (`-2048` = −50c half-flat). Persists per channel across notes; mid-note changes glide smoothly. |
| CC23 | 0–31 / 32–95 / 96–127 | Playing mode: individual pluck (`0–31`), Nubian strum-and-block (`32–95`, simultaneous notes within 18 ms ring while all other strings are damped by the left hand with skin thump), or all-muted percussive chuck (`96–127`). |
| CC20 | 0–127 | Strum sweep duration (`4 + 32 * value / 127` ms). |
| CC24 | 0–127 | Per-note bridge buzz multiplier (`2 * value / 127`). |
| CC25 | 0–63 / 64–95 / 96–127 | Stroke direction: alternating down/up (`0–63`), downstroke (`64–95`), upstroke (`96–127`). |
| CC64 | 0–63 / 64–127 | Let-ring sustain pedal (holds open strings ringing past note-off). |

## Generator API

Import `soundbench.scripts.models.kisir`.

- `load_config(path=None)` loads and validates a preset TOML file.
- `note(on, off, pitch, velocity, string, token, *, owner=0, direction="down", let_ring=False, buzz_scale=1.0)` creates pluck and release events (1-based string index).
- `strum_block(on, off, pitches, config, *, velocity=85, direction="down", strum_ms=16.0, token=0, owner=0, let_ring=False, buzz_scale=1.0)` sweeps all strings, letting `pitches` ring and damping blocked strings with a skin-head thump.
- `chuck(on, config, *, velocity=80, direction="down", strum_ms=14.0, token=0, owner=0)` emits an all-strings-blocked percussive sweep.
- `render(events, seconds, owners=1, config=None)` renders `(owners, samples)` mono float64 audio at 48 kHz.
