# Fit an instrument to recordings

The banjo fitter shares physical parameters across isolated notes and can factor out a microphone/room/background/codec chain.
It uses a differentiable model during optimization and exports parameters for the runtime instrument.
Identifiability is limited: an excitation tilt, microphone colour and room decay can explain overlapping features.
A lower recording-match loss doesn't by itself establish a better dry instrument.

## Inputs

Install the fitting extra:

```sh
uv sync --extra fit
uv run soundbench fit-banjo --help
```

Supply recordings you have permission to analyze in a local directory.
A notes JSON is a list of objects with `path`, `pitch` (MIDI) and an assumed physical `string` (1–5).
The audio loader records file hashes and measured tuning; inspect its onset alignment and the string assignments before fitting.
Paths in the list must point to your local files.

```json
[
  {"path": "references/audio/note-D3.wav", "pitch": 50, "string": 4},
  {"path": "references/audio/note-G3.wav", "pitch": 55, "string": 3}
]
```

These names illustrate the schema, not bundled recordings.
Use several registers and reserve notes/seeds for validation rather than fitting every available observation.

## Fit and inspect

```sh
uv run soundbench fit-banjo --notes notes.json --out build/my-fit --steps 200
```

The fitter writes the aligned inputs, optimization metrics, source hashes and diagnostic report under the output directory, and the fitted preset as `preset.toml`.
Play it with `uv run soundbench play banjo --preset build/my-fit/preset.toml --out build/my-fit.wav`.
A fit starts from the banjo's hand-set `membrane` preset.
For a native-MP3 recording-chain fit, read `--chain`, `--native-mp3` and the stage-ablation options in the help.
For a runtime-aligned fit, inspect `--deployable` and the report's export limitations.
No external reference recording is fetched by the fit command.

Compare held-out notes through the same estimated recording chain.
Inspect the attack, isolated upper-partial decay, pitch, body ringing, and residual spectrum separately.
Then compare the dry instruments at matched integrated loudness and ask a human listener.
A fitted parameter pinned to a bound can be a model mismatch rather than a measured physical fact.

The lower-level `soundbench.scripts.models.banjo_fit` modules expose the differentiable twin, spectral/envelope losses, audio alignment and recording-chain model.
Shared JAX GPU fitting primitives live in `soundbench.scripts.models.jax_fit` (reusable DSP blocks, `jax.lax.scan` nonlinear oscillator twins for chamber winds and bowed strings, multi-scale A-weighted STFT and slow-modulation losses, batched `vmap` Sobol/DE/CMA-ES and Optax gradient drivers, and loudness-matched reporting), with instrument adapters in `chamber_fit/gpu_fit.py`, `bowed_gpu.py`, and `trajectory_fit.py` (see `soundbench/scripts/models/jax_fit/README.md`).
Plucked strings can also be fitted on a CPU from their measured partials: `soundbench.scripts.models.string_fit` reads pitch, stiffness, level and decay from each recorded note, then fits the string, finger and pickups (`string_fit/bass.py`, `guitar.py`, `acoustic.py`, `mandolin.py` and `dobro.py` are the electric-bass, hollow-body, steel-string, mandolin and resonator adapters, and `courses.py` measures how a twelve-string's courses are tuned and balanced).
An electric bass or guitar whose strings strike their frets is then fitted to the sound of its notes rather than to their partials: `soundbench.scripts.models.string_fit.fretted` plays each candidate through the instrument, compares loudness by band and time (`string_fit/hearing.py`), and fits how much one pluck differs from the next in a second stage.
It hears the model under the hiss of each recording, so a noisy tail does not read as missing highs.
`hearing.likeness` measures what loudness leaves out: how alike neighboring cycles are in each octave.
An organ rank is measured pipe by pipe from single-key recordings: `soundbench.scripts.models.pipe_organ_fit` writes it as a `[family]` table for `pipe-organ`.
A free-reed organ is fitted from a chromatic run of keys: `soundbench.scripts.models.reed_organ_fit` writes its reeds, chest resonances, speech and bellows.
The Hammond's Leslie is fitted to one held key by `soundbench.scripts.models.leslie_fit`.
An electric piano is measured key by key at several strengths: `soundbench.scripts.models.electric_piano_fit` writes its `[keys]` table, touch and voicing.
A drum is measured from its strokes, soft to loud: `soundbench.scripts.models.drum_fit` writes its modes, noise bands and growth as a `[measured]` table for `drums`.
The duct flute's `recorder` preset is fitted by `chamber_fit/recorder_fit.py`, which steers away from settings whose notes slide or jump at any pitch or loudness.
Brass and clarinet are fitted by `chamber_fit/wind_fit.py`, which renders whole batches of candidate notes on the CPU.
The flugelhorn is fitted by `chamber_fit/flugelhorn_fit.py`, from what separates one player's flugelhorn from their trumpet in the same room.
Piano calibration utilities are under `soundbench.scripts.models.piano_fit` and related modules; they expect an explicit local sample-package installation and don't bundle it.

## Rights

Record a source's creator, licence, URL, checksum, analysis windows and any assumed fingering.
Keep those with every exported parameter set.
Source audio, aligned crops and figures derived from it are local outputs, not automatically redistributable artifacts.
See `soundbench/presets/PROVENANCE.toml` before publishing a fit.
