# Oud playing contract

Six fretless courses, numbered high to low:
- `default` (Egyptian/Arabic): **1 C4 (60), 2 G3 (55), 3 D3 (50), 4 A2 (45), 5 F2 (41), 6 C2 (36)**
- `istanbul` (Turkish/Istanbul): **1 D4 (62), 2 A3 (57), 3 E3 (52), 4 B2 (47), 5 F#2 (42), 6 C#2 (37)**

Courses 1–5 are paired double courses with subtle unison detuning, risha crossing stagger, and reversed down/up crossing order; course 6 is a single bass course.
Stopped notes damp against the fretless ebony fingerboard, and weak sympathetic coupling across the bridge rings unplucked open courses.
Playable range extends from open course through fret 19 (Egyptian MIDI **36–79**, Istanbul MIDI **37–81**), with up to 2.5 semitones of negative microtonal bend slack below open courses.
All pitches are sounding MIDI pitches.

```toml
[instruments]
oud = { model = "oud", gain_db = 0, pan = 0 }

[oud_strings]
lead = 1                           # optional track-to-course pin (1..6)

[oud_model]
preset = "default"                 # default (Egyptian) or istanbul
tuning = "egyptian"                # egyptian, arabic, syrian, iraqi, turkish, istanbul, or six MIDI opens
maqam = "bayati"                   # optional maqam from soundbench.scripts.models.maqam
tonic = "D"                        # tonic note name or pitch class 0..11
nuance = "24tet"                   # 24tet (50c quarter tones) or traditional
bend_range = 2.0                   # pitchwheel range in semitones (+/-200c for +/-8192)
auto_alternate = false             # alternate down/up risha strokes on fast passages (<160 ms)
```

## Microtonal tuning and pitchwheel

Standard MIDI pitchwheel spans **±200 cents** for ±8192 (`bend_range = 2.0`; `-2048` = `-50` cents, matching LilyPond `\include "arabic.ly"`).
Per-channel pitchwheel state persists across consecutive notes until updated; a reset landing at `note_off` applies to the following note rather than pulling the releasing tail off pitch.
`maqam`, `tonic`, `nuance`, `tuning_cents`, and MIDI pitchwheel compose additively.
Mid-note pitchwheel messages form piecewise-linear continuous fretless slides across both ordinary notes and `rash` tremolo; emit a zero wheel anchor at the slide onset for a delayed slide.

## MIDI controls

CCs are per channel inside each note-bearing track and latch at `note_on`.

| Gesture | Control |
|---|---|
| Single note / double stop | `CC23 = 0..42`, `CC24 = 0`. `CC25 = 0..63` downstroke (`sadda`), `CC25 = 64..127` upstroke (`radda`). |
| Risha tremolo (`rash`) | `CC23 = 43..95` (canonical `64`) on a held note. `CC20` sets rate `5 + 15*v/127` strokes/s (default 55 → 11.5/s), `CC21` sets evenness `v/127` (default 112), `CC22` sets downstroke accent `1 + 0.45*v/127` (default 34). |
| Muted strike (`katm`) | `CC23 = 96..127` (canonical `127`) applies a 22 ms arrest choke after attack. |
| Hammer-on / pull-off | `CC24 = 1` (hammer up) or `CC24 = 2` (pull down) into an overlapping note on the same track; reuses the sounding course automatically or honors `oud_strings` pins. |
| Grace slide (`zahfa`) | `CC24 = 3` slides smoothly up into the target pitch from up to one semitone below (clamped to the open course). |
| Pluck position (`sul tasto` / bridge) | `CC26 = 0` uses the preset nominal position; `1..127` maps linearly from `0.08` (near bridge) to `0.40` (over rosette/neck). |
| Sustain (`CC64`) | `CC64 >= 64` holds note-offs until `CC64 < 64` and lets open courses ring naturally. |

## Generator API

Import `load_config`, `configure`, `assign_course`, `note`, `slide`, `rash`, `katm`, and `render` from `soundbench.scripts.models.oud`.
Times are in seconds, course numbers are `1..6`, and note tokens must be unique across a performance.
Use `soundbench.scripts.models.guitar_release.finish(events, at)` to add deliberate end-of-phrase damping to standalone renders.
