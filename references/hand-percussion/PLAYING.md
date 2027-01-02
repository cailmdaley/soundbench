# Hand percussion: playing sheet

```toml
[instruments]
percussion = { model = "hand-percussion", gain_db = 0, pan = 0.15 }

[hand_percussion_model]
preset = "default"
# seed = 7            # picks the small variations between strokes
# output_gain = 0.12  # lower it if the renderer refuses a clipping stem
```

Bongos, congas, claves, cowbell and guiro, one stroke to a key.
Every stroke's modes, noise and growth with force are measured from recordings.
There are no keyswitches, pitch bends or CCs; keys outside the table fail.

| MIDI | Stroke | Rings until |
| --- | --- | --- |
| 56, 57 | Cowbell at the mouth (low, open); near the neck (higher, drier) | the next bell stroke |
| 58, 59 | High bongo, low bongo: finger resting on the skin | the next stroke on that drum |
| 60, 61 | High bongo, low bongo: open | the next stroke on that drum |
| 62, 65 | Quinto, conga: muffled (heel and toe strokes at low velocity) | the next conga stroke |
| 63, 64 | Quinto, conga: open tone | the next conga stroke |
| 66 | Tumba: open tone | the next tumba stroke |
| 67 | Conga slap | the next conga stroke |
| 73 | Guiro scrape, as long as the note | the end of the note |
| 75 | Claves | it dies away |

Velocities 30 to 60 are ghost strokes, 80 to 115 accents.
The slap is the high bongo's muffled stroke tuned down, because the measured conga set has no slap.
The guiro crosses fourteen ridges in a stroke of 130 ms or longer, so a long stroke is slower as well as longer.
Maracas and a bright metal scrape are the `maraca` and `cabasa` presets of `shaker`.

## Cairo and Nubia kit (`cairo`, `tar`, `darbuka`)

```toml
[hand_percussion_model]
preset = "cairo"   # full kit; "tar" and "darbuka" keep the same map with solo track balance
```

Every stroke is fitted to recorded frame drums, goblet drums and cast-brass finger cymbals (`hand_percussion_jax_fit.py`).
Each instrument has its own choke group with asymmetric fade times: sharp slaps and choked cymbals mute rapidly (9–14 ms), while open re-strikes overlap gently (28–65 ms).
Keys 39 (`tar_roll`) and 52 (`darbuka_roll`) sustain alternating finger rolls for the held duration of the note.

| MIDI | Stroke | Choke group | Behavior |
| --- | --- | --- | --- |
| 36 | `tar_dum` | `tar` | Deep Nubian tar goatskin center heartbeat (~85 Hz) |
| 37 | `tar_tak` | `tar` | Crisp rim stroke on Nubian tar |
| 38 | `tar_slap` | `tar` | Muted palm/finger slap on Nubian tar (14 ms choke) |
| 39 | `tar_roll` | `tar` | Held alternating finger roll (`tar_tak` / `tar_slap`) |
| 40 | `duff_dum` | `duff` | Large deep Egyptian frame drum open dum (~62 Hz) |
| 41 | `duff_tak` | `duff` | Crisp bendir/duff rim tak |
| 43 | `dohola_dum` | `dohola` | Bass goblet drum resonant dum (~90 Hz) |
| 44 | `dohola_tak` | `dohola` | Bass goblet drum rim tak |
| 45 | `dohola_slap` | `dohola` | Bass goblet drum sharp slap (12 ms choke) |
| 48 | `darbuka_dum` | `darbuka` | Egyptian darbuka / tabla baladi open dum (~133 Hz) |
| 49 | `darbuka_tak` | `darbuka` | Darbuka crisp dominant-hand edge tak |
| 50 | `darbuka_ka` | `darbuka` | Darbuka secondary-hand light edge ka |
| 51 | `darbuka_slap` | `darbuka` | Darbuka sharp muted sak slap (11 ms choke) |
| 52 | `darbuka_roll` | `darbuka` | Held rapid alternating finger roll (`darbuka_tak` / `darbuka_ka`) |
| 53 | `darbuka_pop` | `darbuka` | Darbuka short closed pop |
| 54 | `sagat_ring` | `sagat` | Egyptian cast-brass finger cymbals, an unequal pair that beats; rings while the note is held, fingers close at note-off |
| 55 | `sagat_choke` | `sagat` | Cast-brass finger cymbals struck and damped together (9 ms choke) |
