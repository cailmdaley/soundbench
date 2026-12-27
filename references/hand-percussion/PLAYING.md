# Hand percussion: playing sheet

```toml
[instruments]
percussion = { model = "hand-percussion", gain_db = 0, pan = 0.15 }

[hand-percussion_model]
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
