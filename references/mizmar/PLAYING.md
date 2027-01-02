# Mizmar and arghul — composer sheet

Monophonic beating-reed Egyptian folk winds in `soundbench/scripts/models/mizmar.py`, covering the Sa'idi conical double-reed shawm (`default`) and the dual-pipe cylindrical cane single-reed `arghul` (`arghul`).

An implicit Bernoulli closing-reed waveguide drives either a conical wooden bore (full-period in-phase return, complete harmonic series, flared-bell 12 dB/oct high-pass radiation, and a 3-band piercing nasal formant cluster) for the `mizmar`, or a pair of cylindrical cane bores (half-period inverted return, odd-harmonic-weighted buzzing timbre) for the `arghul`, where a fingered melody pipe and a continuous low drone pipe share circular-breathing pressure and mouth-cavity acoustic coupling.

```toml
[instruments]
mizmar = { model = "mizmar", gain_db = 0, pan = 0.1 }

[mizmar_model]
preset = "default"       # default, arghul, or a .toml file path
maqam = "hijaz"          # equal, hijaz, bayati, rast, saba, sikah, huzam, nahawand, kurd, ...
tonic = "D"              # note name or pitch class 0..11
nuance = "traditional"   # "24tet" (50c quarter tones) or "traditional" (regional inflections)
# Arghul / drone overrides:
# drone_midi = "tonic"   # MIDI 36..72, note name ("D3", "C3"), or "tonic" (auto-locks below tonic)
# drone_gain = 0.52      # 0..2 (0 disables drone)
# Optional: tuning_cents (dict or 12-entry list), bend_range (default 2.0 st), output_gain
```

**Write sounding pitch.** One track per player. Simultaneous onsets fail; an overlapping onset takes over the melody pipe smoothly. CC64 has no effect.

| Preset | Compass (MIDI) | Bore / Drone | Character |
| --- | --- | --- | --- |
| `default` | 52–86 (E3–D6) | Conical wooden double-reed shawm; drone off (`drone_gain = 0`) | Piercing Sa'idi Egyptian mizmar with strong upper nasal formants, circular-breathing legato, onset scoops, and repeated-note folk grace cuts. |
| `arghul` | 50–79 (D3–G5) | Cylindrical cane single-reed melody pipe + continuous cylindrical bass drone (default D3, MIDI 50) | Hypnotic Upper Egyptian dual-pipe cane reed with odd-harmonic buzzing timbre, continuous bass drone spanning melody rests, and subtle mouth-cavity inter-pipe coupling. |

## Quarter tones, maqam tuning, and pitch wheel

- **Maqam tables (`[mizmar_model]`)**: `maqam`, `tonic`, `nuance` (`"24tet"` or `"traditional"`), and `tuning_cents` compose additively with MIDI pitch wheel. When `drone_midi = "tonic"`, the arghul drone locks to the maqam tonic octave (including microtonal tonics such as Sikah E-half-flat).
- **Persistent MIDI pitch wheel**: honored per channel across notes at `bend_range = 2.0` semitones by default (`±8192 = ±200c`, so `-2048 = -50c` matching LilyPond `\include "arabic.ly"`). Mid-note wheel moves glide smoothly (3 ms); resets landing at or after note-off do not disturb the release tail.

## Controls

| Score request | MIDI | Behavior |
| --- | --- | --- |
| Circular-breathing legato | Gaps `<= circular_gap_s`, overlaps, or CC68 ≥ 64 within `slur_s` | Continuous bore wave across transitions without breath dropout; repeated notes insert a brief upper grace cut (`repeat_cut_ms`). |
| Phrase breath / scoop | Rest longer than `circular_gap_s` | Reed stops cleanly and re-attacks with crisp reed chirp and upward micro-pitch scoop (`scoop_cents`, scaled by CC22). |
| Breath pressure | CC2 (96 nominal, 0–127) | Physical reed drive, loudness, harmonic bite, and subtle `pressure_pitch_cents` pull; jaw-pressure saturation keeps extreme breath from choking the reed. |
| Expression | CC11 (127 full, 0 silent) | Smooth 12 Hz post-instrument gain without altering timbre. |
| Vibrato | CC1 (0 off, 127 full) | Pitch and coupled breath vibrato (`vibrato_cents` at `vibrato_hz`). |
| Drone gate / level | CC20 (arghul default 127; mizmar 0) | `0` silences the drone pipe; `1..127` scales drone level smoothly while keeping the drone reed stably above oscillation threshold. |
| Drone pitch | CC21 (MIDI 36–72) | Retunes the continuous cylindrical drone pipe in real time (6 ms glide). |
| Onset scoop depth | CC22 (64 nominal, 0–127) | Scales tongued attack pitch scoop from `0x` to `2x`. |
| Brightness | CC74 (64 nominal, 0–127) | Smooth ±6 dB high-shelf tilt above 1.4 kHz for darker or more biting nasal projection. |

## Approximations

- The conical shawm bore is modeled as a fractional delay line with full-period positive return, lumped one-pole viscothermal loss, DC blocking, flared-bell high-pass radiation, and three peaking formants rather than a multi-hole flared-cone transmission line.
- The arghul's coupled melody and drone pipes share a common breath-pressure lane and bounded internal pressure injection (`drone_coupling`) rather than solving a 3-port acoustic mouth-cavity scattering junction.
- Quadratic `bore_correction` (and `drone_bore_correction`) calibrates equal-tempered reference pitch across the compass; maqam and pitch-wheel offsets apply on top.
