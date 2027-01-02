# Qanun playing contract

Physical model of the Arabic trapezoidal plucked zither (`qanun` / `kanun`).
Each course runs three independent coupled nylon/PVDF traveling-wave strings with contractive 33-tap minimum-phase FIR loop loss, two-stage allpass dispersion, symmetric triple-course detuning, staggered risha sweep excitation, and dual attack transients (stretched skin-bridge snap and horn plectrum click) driving a coupled 24-mode stretched-skin bridge + trapezoidal wooden soundbox resonator bank.

Playable compass spans **G2 (43) to G6 (91)** with extended tuning/bend slack from **D2 (38) to C7 (96)** so low bass courses and quarter-tone mandal offsets stay safely in range.
Distinct pitches allocate independent physical courses (`MAX_COURSES = 32`) so sweeping glissandos and arpeggios ring polyphonically without choking; repeated strikes on the same course reuse that course smoothly for unison tremolos.
All pitches are sounding MIDI pitches.

```toml
[instruments]
qanun = { model = "qanun", gain_db = 0, pan = 0.2 }

[qanun_model]
preset = "default"                 # fitted Arabic/Turkish trapezoidal qanun
maqam = "rast"                     # optional maqam from soundbench.scripts.models.maqam
tonic = "C"                        # tonic note name or pitch class 0..11
nuance = "24tet"                   # 24tet (50c quarter tones) or traditional
bend_range = 2.0                   # pitchwheel range in semitones (+/-200c for +/-8192)
# tuning_cents = { E = -50, B = -50 }  # optional explicit pitch-class or MIDI-note mandal offsets
```

## Mandal microtonal tuning and pitchwheel

Standard MIDI pitchwheel spans **±200 cents** for ±8192 (`bend_range = 2.0`; `-2048` = `-50` cents, matching LilyPond `\include "arabic.ly"`).
Per-channel pitchwheel state persists across consecutive notes until updated; a reset landing at `note_off` applies to the next note rather than pulling the releasing tail off pitch.
`maqam`, `tonic`, `nuance`, `tuning_cents`, and MIDI pitchwheel compose additively.
Mid-note pitchwheel messages trigger crisp 4 ms mandal lever flips on both sustained plucks and tremolo notes.

## MIDI controls

Controllers are per channel inside each note-bearing MIDI track and latch at `note_on` (except `CC64`, which acts continuously as a sustain pedal).

| Control | Range | Behavior |
|---|---|---|
| Pitchwheel | −8192..+8191 | ±200 cents by default (`-2048` = −50c half-flat). Persists per channel across notes; mid-note steps model mandal lever flicks. |
| CC23 | 0–47 / 48–95 / 96–119 / 120–127 | Playing mode: single pluck (`0–47`), alternating right/left unison tremolo (`48–95`, canonical `64`), alternating octave tremolo (`96–119`, canonical `96`), or crisp hand-damped/choked pluck (`120–127`, canonical `127`). |
| CC20 | 0–127 | Tremolo stroke rate (`6 + 18 * value / 127` strokes/s; default `42` → ~12/s). |
| CC21 | 0–127 | Tremolo timing evenness (`value / 127`; default `112` → 0.88). |
| CC22 | 0–127 | Tremolo right-hand accent (`1 + 0.45 * value / 127`; default `34` → 1.12). |
| CC25 | 0–42 / 43–84 / 85–127 | Hand selection: automatic alternation on fast passages <160 ms (`0–42`), right hand / brighter (`43–84`), left hand / warmer reversed sweep (`85–127`). |
| CC71 | 0–127 | Continuous soft hand damping on note release (`0` = preset release curve; `1..127` scales release T60 smoothly from `0.45 s` down to `choke_seconds`). |
| CC64 | 0–63 / 64–127 | Open-course sustain pedal (`>= 64` holds note releases until pedal lift; unlifted pedal lets courses ring freely). |

## Generator API

Import `load_config`, `note`, `mandal_flick`, `tremolo`, `glissando`, and `render` from `soundbench.scripts.models.qanun`.

- `note(on, off, pitch, velocity, token, *, owner=0, hand=0, let_ring=False, damp_t60=0.0, course=-1, position=0.0)` emits a triple-course pluck and release.
- `mandal_flick(on, points, token, *, owner=0, ease=0)` emits mid-note mandal pitch ramps `[(dt_s, target_midi_pitch), ...]`.
- `tremolo(on, off, pitch, velocity, token, *, rate=12.0, evenness=0.88, accent=1.12, octave=False, seed=817, owner=0, let_ring=False)` emits alternating right/left-hand unison or octave tremolos.
- `glissando(on, duration, pitches, *, velocity=84, direction="up", accel=0.18, token=0, owner=0, let_ring=True, release_after=1.2, seed=817)` emits a polyphonic cascading sweep across open courses in any maqam scale.
- `render(events, seconds, owners=1, config=None, *, member_stems=False, excite_member=None, apply_guard=True)` renders `(owners, samples)` mono float64 audio at 48 kHz.
- Use `soundbench.scripts.models.guitar_release.finish(events, at)` to damp open tails cleanly at phrase ends.
