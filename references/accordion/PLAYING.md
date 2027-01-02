# Egyptian Quarter-Tone Accordion (`accordion`): playing sheet

Use `model = "accordion"`; MIDI **28–103 (E1–G7)**, full chromatic compass covering bass and treble manuals.
Give every note a note-off; CC64 does **nothing** on this bellows instrument.
Velocity 1–127 scales initial bellows pressure, loudness, upper-harmonic brightness, even-harmonic aperture bloom, reed speech speed, and subtle low-register aerodynamic pitch droop.
Continuous bellows dynamics come from `CC11` (expression) and `CC2` (breath/bellows pressure), with bellows shake/tremolo on `CC1`.

Quarter-tone Arabic maqamat work out of the box via **both** standard MIDI `pitchwheel` (default `bend_range = 2.0` semitones = ±200 cents for ±8192, matching LilyPond `\include "arabic.ly"` where `-2048 = -50c` half-flat and `+2048 = +50c` half-sharp) **and** static polyphonic `[accordion_model]` maqam tuning (`maqam`, `tonic`, `tuning_cents`, `nuance`), which lets simultaneous chords combine neutral thirds with unaltered fifths on one channel.

```toml
[instruments]
akordiyon = { model = "accordion", gain_db = 0, pan = 0 }

[accordion_model]
preset = "default"
maqam = "bayati"
tonic = "D"
bend_range = 2.0

[[controls]]
track = "akordiyon"
bar = 3
beat = 1
control = 11
value = 112
```

Each MIDI channel keeps its own independent persistent `pitchwheel` state and bellows/expression controllers; channels on the same track sum into the stereo stem.
A `pitchwheel` event arriving at or before `note_on` persists across consecutive notes on that channel until changed; a reset landing at `note_off` leaves the releasing note's tail on pitch.

| Gesture | MIDI request | Behavior |
| --- | --- | --- |
| Bellows expression | CC11 0–127; default 127 | Continuous bellows pressure (18 ms smoothing), scaling loudness, even-harmonic brightness, pitch droop and air whoosh. |
| Direct bellows push | CC2 0–127; optional (100 = 1.0) | When present, drives physical bellows pressure directly alongside CC11 (values above 100 push into fortissimo reed bite). |
| Bellows shake / tremolo | CC1 0–127; default 0 | Scales alternating bellows-shake pressure modulation (modulates loudness, brightness, pitch droop and air simultaneously). |
| Bellows shake speed | CC76 0–127; default ~54 (~6 Hz) | Sets bellows-shake frequency smoothly from 3.0 to 10.0 Hz. |
| Legato / crisp Cairo ornaments | CC68 ≥64 / <64 (or <85 ms gap) | Keeps bellows pre-pressurized for faster reed speech on rapid grace notes, mordents and slurs. |
| Quarter-tone / microtonal bend | MIDI `pitchwheel` (-8192..8191) | Persistent per-channel pitch offset (`±200 c` default; `-2048 = -50 c`, `+2048 = +50 c`) with 4 ms click-free mid-note glide smoothing. |

## Presets

| Preset | Reeds & Chamber | Use |
| --- | --- | --- |
| `default` | 2-reed MM open-grille (~13 c Cairo warm musette, register-tapered) | Iconic Cairo *akordiyon* (Mohamed Mounir, Farouk Salama, Hany Shenouda): singing shimmer with bright grille projection and full `pp`→`ff` reed bloom. |
| `dry` | Single 8′ open-grille reed (0 c detune) | Crisp clarinet register fitted to TinySOL open-grille notes; cuts cleanly in fast unison lines with *kamanja* or *nay*. |
| `cassotto` | Single 8′ recessed wooden tone-chamber reed | Warm, dark recessed chamber fitted to TinySOL cassotto notes; intimate *taqsim* ballads and soft accompaniment beds. |
| `musette` | 2-reed MM wide wet musette (~21 c at A4, register-tapered) | Wide acoustic beating fitted directly to FreePats Button Accordion HN; festive folk/baladi and French/Mediterranean color. |

## Useful writing

- Keep solo Cairo melodies mainly in **D4–G5 (MIDI 62–79)** with left-hand accompaniment dyads or drones in **C3–D4 (MIDI 48–62)** on a second MIDI channel so left-hand chords can breathe independently of right-hand `pitchwheel` bends.
- Shape long sustained cadence notes with gentle `CC11` bellows swells and a touch of `CC1` (45–85) bellows shake on the second half of the note.
- For fast Egyptian *bayati* / *hijaz* grace notes and mordents, keep adjacent notes overlapping or within 80 ms (or engage `CC68 ≥ 64`) so reeds speak crisply under pressurized bellows.
- Same-key rapid re-strikes cleanly damp the previous pallet over 5 ms rather than doubling the reed voice.
