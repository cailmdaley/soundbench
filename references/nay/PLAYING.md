# Nay and kawala — composer sheet

Monophonic oblique end-blown cane flutes in `soundbench/scripts/models/nay.py`, covering the Egyptian nay (`default`) and the deeper Nubian/Sa'idi folk kawala (`kawala`).

An oblique-rim air jet drives an open cylindrical cane bore with band-limited rim turbulence injected inside the waveguide loop, pitch-tracked rim edge-tone resonators at `f0` and `2*f0`, a warm escaping lip-air band, open cane-node formants, and half-hole shading.

```toml
[instruments]
nay = { model = "nay", gain_db = 0, pan = 0.15 }

[nay_model]
preset = "default"       # default, kawala, or a .toml file path
maqam = "bayati"         # equal, bayati, rast, hijaz, saba, sikah, huzam, nahawand, kurd, ajam, ...
tonic = "D"              # note name or pitch class 0..11
nuance = "24tet"         # "24tet" (50c quarter tones) or "traditional" (regional inflections)
# Optional: tuning_cents (dict or 12-entry list), bend_range (default 2.0 st), output_gain
```

**Write sounding pitch.** One track per player. Simultaneous onsets fail; an overlapping onset takes over the instrument (legato slur). CC64 has no effect.

| Preset | Compass (MIDI) | Registers | Character |
| --- | --- | --- | --- |
| `default` | 50–91 (D3–G6) | Mode 1: 50–68; Mode 2 (octave): 69–80; Mode 3 (twelfth): 81–91 | Lyrical Egyptian oblique-rim cane nay with airy mid-band breath halo and crisp overblown upper registers. |
| `kawala` | 48–88 (C3–E6) | Mode 1: 48–66; Mode 2 (octave): 67–78; Mode 3 (twelfth): 79–88 | Deeper, rawer 6-hole folk kawala with darker cane resonance, fuller bore bleed, and stronger rim sigh. |

## Quarter tones, maqam tuning, and pitch wheel

- **Maqam tables (`[nay_model]`)**: `maqam`, `tonic`, `nuance` (`"24tet"` or `"traditional"`), and `tuning_cents` compose additively with MIDI pitch wheel.
- **Persistent MIDI pitch wheel**: honored per channel across notes at `bend_range = 2.0` semitones by default (`±8192 = ±200c`, so `-2048 = -50c` matching LilyPond `\include "arabic.ly"`). Mid-note wheel changes glide smoothly (8 ms head-tilt inflection); resets landing at note-off do not disturb the release tail.
- **Half-hole shading**: automatically engages when a note's maqam or pitch-wheel microtonal offset sits near a quarter tone (`±50c`), increasing viscous bore damping and rim breath while preserving exact sounding pitch. Use **CC20** (`0..127`) for explicit half-hole veil on any note.

## Controls

| Score request | MIDI | Behavior |
| --- | --- | --- |
| Tongued attack | Gap after previous note | Full oblique-rim sigh (`chiff_noise`, `chiff_ms`) and breath rise (`attack_s`). |
| Legato slur | Overlapping notes, or CC68 ≥ 64 within `slur_s` | Continuous bore wave, smooth pitch glide, and ~30% finger-change puff instead of a fresh sigh. |
| Breath pressure | CC2 (96 nominal, 0–127) | Physical loudness, harmonic brightness, and subtle `pressure_pitch_cents` pull. |
| Expression | CC11 (127 full, 0 silent) | Smooth 12 Hz post-instrument gain without altering timbre. |
| Vibrato | CC1 (0 off, 127 full) | Pitch and coupled breath modulation (`vibrato_cents` at `vibrato_hz`). |
| Half-hole shading | CC20 (0 open, 127 veiled) | Overrides automatic quarter-tone shading (`max(auto, CC20/127)`). |
| Brightness | CC74 (64 nominal) | Smooth embouchure brightness tilt (±9 dB above 1 kHz) for darker or brighter reedless color. |

## Approximations

- The cane bore is modeled as a fractional cylindrical delay line with lumped viscous low-pass loss, DC blocking, and two peaking cane-node formants rather than a multi-hole transmission-line lattice.
- Half-hole shading adjusts loop damping, loop cutoff, and rim turbulence with exact loop phase-delay compensation rather than modeling individual finger-hole inertance.
- `tuning_cents` calibrates equal-tempered reference pitch across the compass at mezzoforte; maqam and pitch-wheel offsets apply on top.
