# Playing the physical electric guitar

Use sounding pitches, not octave-transposed notation pitches.
One render contains one shared electric guitar: all `electric-guitar` tracks share six strings (or six paired courses on `twelve-string`), magnetic pickups, passive tone control and one shared valve amplifier/loudspeaker chain.
Presets cannot coexist inside one render; split tracks across models or separate renders if you need two different guitars at once.

```toml
[instruments]
guitar = { model = "electric-guitar", gain_db = 0, pan = 0.2 }

[electric_guitar_model]
preset = "default"               # clean jangle (as-fitted); or "bright", "hollow", "hollow-waveguide", "tremolo", "ostrich", "twelve-string"
# output_gain = 1.0              # optional absolute engine gain override, not dB
# tuning = "standard"            # standard, drop-d, dadgad, open-d, open-g, ostrich-d, or six MIDI opens
# capo = 0                       # 0..12; score still uses sounding pitches
# tone = 0.85                    # optional pickup tone override (0..1)
# bright = 0.85                  # optional amplifier top-boost bright voicing (0..1)
# drive = 1.5                    # optional valve amp drive override (>=0)
# tremolo_depth = 0.55           # optional optical tremolo depth (0..1)
# tremolo_rate_hz = 4.6          # optional optical tremolo rate (0.1..20 Hz)
# spring_mix = 0.30              # optional spring reverb wet mix (0..1)
# bypass_amp = false             # true outputs dry pickup DI signal

[electric_guitar_strings]
guitar = 1                       # optional track pin, 1 = highest string
```

## Presets

| Preset | Pickup & body | Amp, speaker & effects | Idiom |
|---|---|---|---|
| `default` | Bridge-leaning single coil, fitted to EGFxSet Clean Bridge; open bright tone | Clean small valve combo (`combo-10-presence` speaker adapting the Guitar-TECHS P1 4.4 kHz presence peak), stays clean on soft picking | Clean jangle (as-fitted) for arpeggios and eighth-note rhythm strums |
| `bright` | Same bridge pickup as `default` | Small valve combo with Vox/Fender top-boost bright voicing (`bright = 0.78`) | Mix-ready bright jangle with 3–6 kHz chime matching classic combo records |
| `hollow` | Bridge pickup of a Gretsch Anniversary, fitted to direct recordings; darkens a lot as velocity falls, and no two plucks are alike (the engine's seed repeats a take) | Warmer valve push (`combo-12` speaker) with soft even-harmonic edge when hit hard | Warm hollow-body rhythm and quiet duet lines |
| `hollow-waveguide` | The same guitar with a plain string, where every pluck of a note is alike; renders fastest | As `hollow` | As `hollow` |
| `tremolo` | Clean bridge/middle pickup with mild bite | Open-back combo + optical amplitude tremolo (~4.6 Hz) + dispersive 3-spring reverb | Singing single-note lead lines |
| `ostrich` | All six strings tuned to D across octaves (`[62, 62, 50, 50, 38, 38]`) with ±2–3 cent chorus detune | Clean-to-warm valve combo | Hypnotic Velvet Underground drone strumming and single-finger barre riffs |
| `twelve-string` | Paired courses (unison E/B, octave-up G/D/A/E) with staggered pick crossing | Clean bright combo | Shimmering 12-string arpeggios and chord strums |

## Compass, tuning and release

Standard open strings, **1 through 6**: E4 B3 G3 D3 A2 E2 (MIDI **64 59 55 50 45 40**).
Each string permits frets **0..22** above its tuned/capo open pitch (standard range E2–D6, MIDI 40–86; drop-D / ostrich-D reaches D2, MIDI 38).
Named tunings:
- `standard`: `[64, 59, 55, 50, 45, 40]`
- `drop-d`: `[64, 59, 55, 50, 45, 38]`
- `dadgad`: `[62, 57, 55, 50, 45, 38]`
- `open-d`: `[62, 57, 54, 50, 45, 38]`
- `open-g`: `[62, 59, 55, 50, 43, 38]`
- `ostrich-d`: `[62, 62, 50, 50, 38, 38]`

Open strings ring naturally through ordinary note-off; only retriggering or explicit damping stops them.
Fretted note-offs use register-dependent finger damping.
**CC64 ≥ 64 holds MIDI notes; CC64 < 64 submits their note-offs to this physical release policy.**
Track-level harmony-aware sustain works via `[tracks] guitar = { let_ring = true }`.
When spring reverb is active (`spring_mix > 0`), the renderer automatically extends the final tail so the reverb decays cleanly after the strings are damped.

## Continuous MIDI controllers

| Controller | Range | Effect |
|---|---|---|
| CC64 | < 64 off / ≥ 64 hold | Sustain / let-ring |
| CC74 | 0..127 → 0..1 | Passive pickup tone control (initial value on track) |
| CC75 | 0..127 → 0..1 | Amplifier top-boost bright voicing (smoothed 15 ms) |
| CC91 | 0..127 → 0..1 | Spring reverb wet mix (smoothed 15 ms) |
| CC92 | 0..127 → 0..1 | Optical tremolo depth (smoothed 15 ms) |
| CC94 | 0..127 → 0.5..10.0 Hz | Optical tremolo rate (smoothed 15 ms) |
| CC1 | 0..127 → 0.7×..3.0× | Pushes valve amp input gain (with inverse sqrt makeup so grit rises without losing level) |
| CC11 | 0..127 → 0..1 | Expression volume swell (post-amp) |
| Pitch wheel | ±2 semitones (preset `max_bend_semitones`) | Smooth bend on held notes of that track |

## Score-addressed gestures

Use `[[electric_guitar_articulation]]`. Bar and beat are one-based in the scored MIDI.
All `guitar` gestures work identically (`pluck`, `strum`, `chuck`, `rasgueado`, `palm-mute`, `damp`, `hammer`, `pull`, `slide`, `bend`), with two electric-guitar extensions:

- **`bend`** allows up to **±2 semitones** (whole-tone bends) by default.
- **`barre = true`** (or **`fret = <int>`**) on `strum`, `chuck`, or `rasgueado` strikes all chosen `strings` (default `[1, 2, 3, 4, 5, 6]`) at one common fret. On `ostrich` tuning, a single scored note with `kind = "strum", barre = true, fret = 0` strums all six D strings across three octaves with staggered hand timing.

```toml
[[electric_guitar_articulation]]
track = "ostrich"
bar = 1
beat = 1
kind = "strum"
barre = true
fret = 0
direction = "down"
speed_ms = 24
```

## Useful ranges and limits

- Velocities **55–95** stay crystal clean on `default` and `tremolo`; **95–120** gently thicken the small valve amp and engage rectifier sag.
- On `hollow`, velocities **85–115** bring out its soft even-harmonic edge; keep quiet duet notes around **50–78**.
- The `combo-10-presence` loudspeaker cabinet carries a ~4.4 kHz cone-breakup presence peak and rolls off cleanly above ~7 kHz, keeping jangle articulate through 3–6 kHz without ultrasonic fizz.
- Magnetic pickups use traveling-wave spatial comb + Gaussian polepiece aperture + bilinear RLC coil resonance; the two string polarizations share the same pitch (two-stage decay without inter-polarization beating); pickup-to-string magnetic pull ("stratitis"), acoustic cabinet-to-string feedback, and natural harmonics are not modelled.
- Listening status: `hollow` strings and pickup fitted to direct Gretsch recordings and the others to EGFxSet Clean, `combo-10-presence` adapts the Guitar-TECHS P1 DI→amp speaker fit, the tuning and balance of the 12-string courses are measured on a recorded one, other speakers and bright top-boost/valve/spring/tremolo/body settings and the delay between a course's strings are physical priors; awaiting human listening verdict.
