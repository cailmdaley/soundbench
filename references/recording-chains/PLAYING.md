# Recording chains: rooms, microphones, sends and tape

`soundbench.scripts.models.nagra` (settings in `soundbench/rooms/nagra.toml`) models the room, microphones, optional reverb send and tape machine that sit after the instruments.

## Presets

| Preset | Channels | Character | Reference anchor | Listening status |
|---|---:|---|---|---|
| `default` | 1 (mono) | Quarter-inch Nagra, one room mic, raw room IR | Field/documentary Nagra priors | Approved, on Era |
| `stage` | 1 (mono) | One room mic, ~1.1 s stage room, -9 dB wet | Dialogue-release decay proxy | Approved, on Era |
| `basement` | 1 (mono) | Closer mono mic (1.5 m), ~0.5 s dry room, -12 dB wet | Tuning/rehearsal room proxy | Approved, on Era |
| `four-track` | 2 (stereo) | Narrow 1966 four-track room, mono/narrow steel plate send, pushed tape & console leveling | *The Velvet Underground & Nico* (1966) | Unreviewed (reference-informed settings anchored to 5 stereo + 5 mono tracks) |
| `closet` | 2 (stereo) | Close, dry mics, wide L/R separation, dark warm HF rolloff, quiet tape, no default send | *The Velvet Underground* (1969 Closet Mix) | Unreviewed (reference-informed settings anchored to 6 tracks) |
| `hall` | 2 (stereo) | Band in a damped church hall (~1.15 s RT60, fast HF absorption), moderate stereo width, subtle spring send, open tape | *Tigermilk* & *If You're Feeling Sinister* (1996) | Unreviewed (reference-informed settings anchored to 10 tracks) |

`stage`, `basement` and `default` are mono (`channels = 1`); passing `transfer = true` adds the fitted complementary delayed lowpass stereo layer. `four-track`, `closet` and `hall` are native stereo (`channels = 2`) and reject `transfer = true`.

## Playing a chain from a score or manifest

In a performance sidecar `[tape]` table (or a `render_tape.py` JSON manifest):

```toml
[tape]
preset = "hall"     # "stage", "basement", "four-track", "closet", or "hall"

[tape.rolls.A]
distances = { lead = 0.8, guitar = 1.2, drums = 2.0 }
pans = { guitar = -0.35, pianoUpper = 0.25, bass = 0.0 }
room_sends = { bass = 0.20, violin = 0.65 }
send_levels = { guitar = 0.65, lead = 0.50, bass = 0.0 }
```

Each roll can also override any flat sub-table (`[mic]`, `[room]`, `[send]`, `[tape]`, `[wow]`, `[flutter]`, `[transport]`).

### Key controls (stereo chains)

- **`mic.default_distance_m`**: default source-to-mic distance (inverse-distance direct level and distance-dependent air lowpass).
- **`mic.pan_spread`**: multiplier on stem pans (`0.72` narrows mixes on `four-track`; `1.70` widens dry separation on `closet`; `0.90` keeps `hall` cohesive).
- **`mic.low_mono_hz`**: first-order highpass on the stereo Side channel so low frequencies stay centered without altering Mid.
- **`mic.presence_hz / presence_db / presence_q`**: capsule/preamp upper-mid contour.
- **`room.rt60_s`, `room.hf_damping_hz`, `room.hf_rt60_ratio`**: time-scales the supplied room IR (2-channel stereo, 4-channel B-format decoded to cardioid L/R, or mono decorrelated) with faster high-frequency decay when `hf_rt60_ratio < 1`. Passing `ir = None` synthesizes a deterministic diffused room tail so the preset runs sample-free.
- **`room.wet_db`, `room.stereo_width`, `room.pan_coupling`**: room return level, stereo width, and directional feed coupling.
- **`send.kind`**: `"none"`, `"plate"` (dispersive steel plate, narrow stereo return), or `"spring"` (three-spring dispersive tank). Controlled by `send.rt60_s`, `send.predelay_ms`, `send.wet_db`, `send.width`, `send.hp_hz`, `send.lp_hz`, `send.default_level`.
- **`tape.operating_level_dbfs`, `tape.drive`, `tape.asymmetry`, `tape.comp_ratio`, `tape.comp_threshold_db`**: linked stereo RMS console leveling followed by pre-emphasised soft tape saturation and `crosstalk_db` head bleed.
- **`tape.head_bump_hz / db / q`, `tape.lowpass_hz`, `tape.hiss_dbfs`**: playback head contour, bandwidth rolloff, and independent L/R tape hiss.

## Reference-informed settings vs priors

Whole-record measurements confound arrangement, instrument release, mixing, recording chain and mastering; they do not uniquely identify individual mic, tape or room parameters.

- **Anchored to whole-record diagnostic proxies**: 6-band spectral balance and bass weight (`head_bump_db`, `presence_db`, `lowpass_hz`), broadband and low-end stereo `Side/Mid` (`pan_spread`, `low_mono_hz`, `room.stereo_width`), loudness range and peak-rounding proxies (`operating_level_dbfs`, `drive`, `comp_ratio`, `comp_threshold_db`), stop-release decay proxies (`rt60_s`, `hf_rt60_ratio`), and quiet-block noise floor/colour proxies (`tone_dbfs`, `hiss_dbfs`).
- **Documented physical/design priors**: microphone distances (`default_distance_m`), room `pan_coupling`, plate/spring tank dispersion and echo spacing, tape `asymmetry`, `crosstalk_db`, and `wow`/`flutter` depth and wander rates.

## Album mix targets

`soundbench/rooms/sunlit-targets.toml` holds the target bands for spectrum, stereo width, LRA, PLR and saturation derived from the 26-track reference survey. Check any master with:

```sh
uv run python -m soundbench.scripts.mix_targets path/to/master.wav --preset hall
```
