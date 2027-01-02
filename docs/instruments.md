# Instruments

Each instrument is one physical model with a `default` preset and sometimes named ones; a preset is a setting of the model, set by hand or fitted to recordings.
[The fitting guide](fitting.md) shows how to fit a preset of your own.

```sh
uv run soundbench presets banjo                                   # default, membrane, steel
uv run soundbench play banjo --preset steel --out build/steel.wav
uv run soundbench play banjo --preset my-banjo.toml --out build/mine.wav
```

From Python, `render("banjo", notes, preset="steel")`; in a settings file, `preset = "steel"` under `[banjo_model]`.
Presets live in `soundbench/presets/<instrument>/`.
A preset of your own can begin with `inherits = "banjo/steel"` and hold only what it changes.

Run an instrument's probe as `uv run soundbench play MODEL --pitch PITCH --out build/probe.wav`: one note at three velocities with its decay.
The playing sheet under `references/` documents each instrument's controls and playable range.
“Approved” records a listening approval of a sound, not of every pitch, preset or articulation; “on *Era*” means it plays on the album *Era* in the preset named and was found listenable there.

| Instrument | Probe | Presets | Status and limits |
|---|---:|---|---|
| `piano` | 60 | `default`: modal grand fitted to Salamander recordings; `close`: close-recorded and darker | Approved; both on Era. Plays none of the recordings' samples. |
| `banjo` | 60 | `default`: gut strings; `steel`: steel strings; `membrane`: the hand-set design with a modal head, where fits start | Gut approved and on Era; steel and membrane unreviewed. |
| `guitar` | 60 | `default`: steel strings, picked, fitted; `nylon`: nylon strings | `default` strings, pick and body fitted to six players' solos on one steel-string guitar (GuitarSet): 6.6 dB per partial on held-out pitches, 7.3 dB on a held-out player; averaged over notes, within about 2 dB of the recordings from 160 Hz to 8 kHz. No listening approval recorded. |
| `electric-guitar` | 62 | `default`: clean jangle (bridge, as-fitted); `bright`: top-boost bright jangle; `hollow`: Gretsch Anniversary hollow-body (bridge pickup, itself warm), whose plucks all differ, fitted; `tremolo`: tremolo & spring lead; `ostrich`: all-D drone tuning; `twelve-string`: paired unison/octave courses | `hollow` strings, pick and pickup fitted to direct Gretsch recordings (on held-out pitches its loudness, by band and time and summed over the notes, is 18% off the recordings', against 26% for a plain string whose plucks are all alike; its wound strings are too bright from 1.5 to 4 kHz at medium strength), the others to EGFxSet Clean Bridge; `combo-10-presence` adapts the Guitar-TECHS P1 DI→amp speaker transfer-function fit; other speakers, bright top-boost, valve, spring, tremolo, body and pick-crossing settings are physical priors; the tuning and balance of the `twelve-string` courses are measured on a recorded one; no listening approval recorded. |
| `bass` | 43 | `default`: gut upright; `steel`: steel upright | No listening approval recorded. |
| `electric-bass` | 43 | `default`: Jazz Bass with roundwounds and both pickups, whose strings strike their frets and whose plucks all differ, fitted to direct recordings; `round`: the same bass through a brighter amp; `warm`: the same bass on its neck pickup with the tone rolled off and a small driven amp; `flatwound`: hollow-body with flatwounds, fitted; `waveguide`: the Jazz Bass with a plain string and every pluck alike, where fits of another bass from its partials start | On held-out pitches the loudness of `default`, by band and time and summed over the notes, is 28% off the recordings', against 39% for `waveguide`; above 1.5 kHz neighboring cycles correlate 0.61 in the recordings, 0.75 in `default` and 0.93 in `waveguide`. A soft low F sharp is too bright. No listening approval recorded. |
| `fiddle` | 69 | `default`: old-time fiddle; `modern`: brighter, untilted body | On Era with `tuning = "ADAE"`. Some exposed tones are shrill; the bowing is approximate. |
| `viola` | 62 | `default`: fitted to Philharmonia viola arco and pizzicato notes (24-mode wooden corpus, fleshy pluck, post-bridge bow-ribbon smoothing); `drone`: steel strings, 2.05 kHz magnetic pickup and hollow-warm 12-inch valve combo for held open-string drones, grit on CC12 | The fiddle's model a fifth lower. No listening approval recorded. |
| `cello` | 50 | `default`: fitted to Philharmonia arco and Iowa pizzicato notes (viscoelastic string damping, dynamic bow-ribbon rounding, 24-mode wooden corpus, full-compass GPU corridors) | The fiddle's model on cello strings. No listening approval recorded. |
| `mandolin` | 67 | `default` | On Era. Paired courses beat against each other; strings, pick and body fitted to a recorded solo. |
| `dobro` | 62 | `default` | Approved before its strings, body and pick were fitted to two recorded resonator guitars; steel-bar noise is unverified. |
| `organ` | 60 | `default`, `clean`, `gospel`, `hollow`, `jazz`: drawbar registrations; `flute`: flute drawbars with no leakage, key click or Leslie; `band`: a console organ through a tube amplifier; `combo`: a transistor combo organ; `harmonium`: a two-reed harmonium | For the drawbar presets, the slow Leslie, wheel wobble and leakage, contacts and drive are fitted to recordings of single keys of real Hammonds. `harmonium` is fitted to a recording of every key of one instrument. `band` and `combo` are set by hand. |
| `pipe-organ` | 60 | `default`, with stops chosen by `registration`: `flutes`, two stopped ranks measured from a Renaissance organ; `principal`, `plenum`, `pedal`, set by design | Unreviewed. |
| `electric-piano` | 55 | `default`: a 1977 Rhodes; `bark`: struck harder, with more bell; `tremolo`: with amplitude tremolo | Thirteen keys measured from recordings at up to five strengths. |
| `flabiol` | 84 | `default`; `d`, `g`: just scales on D and G; `recorder`: soprano recorder in equal temperament, C5 to D7, fitted | On Era. The flabiol's tuning is constructed and its jet calibrated on a tin whistle, not a flabiol. `recorder` is unreviewed: tone, breath, speech, loudness along the compass and waver are fitted to a recorded soprano recorder, vibrato to an alto. |
| `xeremia` | 60 | `default`; `d`, `g`: D4 and G4 chanters | On Era. Calibrated on Galician gaita recordings with constructed tuning; rests don't silence the chanter. |
| `trumpet` | 70 | `default`: open B-flat trumpet fitted to one player's sustained notes (VSCO 2 CE); `anechoic`: fitted to Iowa anechoic notes, brighter at every dynamic; `flugelhorn`: rounder and darker, fitted to one player's flugelhorn beside their trumpet; `harmon`: harmon-muted, mute fitted to VSCO 2 CE sustains | Unreviewed. Lip valve on an equivalent-cone bore; the mute is a radiation filter. |
| `french-horn` | 60 | `default`: double horn, hand in the bell | Unreviewed. Fitted to VSCO 2 CE sustains. |
| `trombone` | 53 | `default`: tenor trombone | Unreviewed. Fitted to VSCO 2 CE sustains; extrapolated above F4. |
| `clarinet` | 60 | `default`: B-flat clarinet in a room; `anechoic`: the same model fitted to anechoic notes | Unreviewed. Beating reed, cylinder and register hole; no altissimo above C6. |
| `flute` | 72 | `default`: concert flute fitted to Iowa anechoic notes | Unreviewed. Jet-driven open pipe that overblows its first-octave fingerings. |
| `skinpipe` | 60 | `default` | Invented: a reed pipe whose bell is a drum skin, with sympathetic string courses. Approved, on Era. |
| `tambori` | 36 | `default` | Approved, on Era. An unfitted physical tabor. |
| `castanyoles` | 60 | `default`: fitted to orchestral castanets | Approved, on Era. Mallorcan construction is not established. |
| `ximbomba` | 48 | `default`: fitted to a Mallorcan ximbomba; `austria`: an Austrian friction drum whose hand lifts between strokes | On Era (`default`). Local authenticity isn't established. |
| `drums` | 36 | `default`: modelled kit; `open`: a jazz kit with an open kick, its drums measured from recorded strokes; `rock`: fitted to a recorded rock kit; `tucker`: mallets on an unmuffled kick, floor tom and loose snare, no cymbals, each measured from recorded strokes and tuned near Maureen Tucker's drums | Brushes and cymbals approximate; no listening approval recorded. |
| `tambourine` | 60 | `default`: brass jingles with dry friction and post-stroke hand arrest, plus a damped modal head, fitted to recordings | Not yet heard; checked by measurement against recordings. Shake, palm, roll and fingertip tap; the tap isn't fitted. |
| `shaker` | 60 | `default`: a small bead shaker, fitted to recordings, whose pull lands softer and later than its push; `maraca`, `cabasa`: fitted to a recorded maraca and cabasa | Not yet heard; checked by measurement against recordings. Shake and roll only. |
| `handclaps` | 60 | `default`: a small group, fitted to solo and group claps; `clappers` and `timing_ms` set the group | Not yet heard; checked by measurement against recordings. Quiet at default gain; one clap style. |
| `hand-percussion` | 60 | `default`: bongos, congas, claves, cowbell and guiro, each stroke measured from recordings; `cairo`: Egyptian and Nubian kit (Nubian tar, duff, dohola, darbuka, brass sagat) with held finger rolls and asymmetric choke damping, fitted via JAX GPU optimization; `tar`, `darbuka`: solo track balances inheriting `cairo` with the same MIDI map 36–55 | Not yet heard; checked by measurement against recordings. In `default`, the conga slap is a retuned bongo stroke and claves, bells and guiro rest on two or three strokes each. In `cairo`, held-out 1/3-octave RMSE averages 4.5 dB across the six showcase strokes (5.6 dB across all 15); relative kit balance, roll profiles and choke fades are musical priors. |
| `glockenspiel` | 84 | `default`: hard plastic mallets, fitted to recorded notes | Not yet heard; checked by measurement against recordings. MIDI 72–112; no dampers; one plastic mallet, whose softer strokes are duller as well as quieter. |
| `celesta` | 72 | `default`: fitted to a sampled celesta | Not yet heard; checked by measurement against recordings. MIDI 60–108; dampers with CC64 sustain. |
| `tr808`, `tr808-bass` | 36 | `default`, with per-voice knobs (see the drum-machine sheet) | On Era. Circuit-inspired with fitted hit parameters. |
| `tr909` | 36 | `default` | Built from the circuit description more than fitted; no listening approval recorded. |
| `linn` | 36 | `default` | A procedural approximation of the LM-1 hits, not a ROM or sample set. |
| `chimera` | 60 | singers `bass`, `baritone`, `tenor`, `alto`, `soprano` and their characters, in a `[singing]` block | An articulatory singer (branched airway, aerodynamic glottis) from the CHIMERA fork in `vendor/chimera`; build it with Cargo first. Bodies are provisional, not fitted singers. |

The room, microphone, reverb-send and tape stage (`soundbench.scripts.models.nagra`, settings in `soundbench/rooms/nagra.toml`, control sheet in `references/recording-chains/PLAYING.md`) provides mono presets `stage` and `basement` (approved, on Era) and stereo studio presets `four-track`, `closet` and `hall` (reference-informed settings anchored to whole-record proxies of 1966–1996 indie/rock recordings; unreviewed).
Its geometry, transport wow/flutter and internal plate/spring dispersion are documented priors; it ships no recorded impulse response (and synthesizes a diffused room tail when no IR is supplied).
The shared valve amplifier, loudspeaker cabinet, optical tremolo and dispersive spring tank (`soundbench.scripts.models.amplifier`, settings in `soundbench/rooms/amplifier.toml`) serves electric instruments without bundled impulse responses.
