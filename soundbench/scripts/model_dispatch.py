"""Isolated build dispatch; the physical-model dependencies live in a uv process.

Each model has its own stem renderer, run once per build on all of that
model's tracks, with a JSON manifest beside the stems.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys

from soundbench.scripts.instrumentation import INSTRUMENT_SPECS, matching_tracks

ROOT = Path(__file__).resolve().parents[1]
# model name -> (renderer, manifest suffix)
RENDERERS = {
    name: (ROOT / "scripts" / spec.renderer, spec.suffix or name)
    for name, spec in INSTRUMENT_SPECS.items()
    if spec.renderer is not None
}
# Models that sing a [singing] block; its marks are routed to each by part.
SINGERS = {name for name, spec in INSTRUMENT_SPECS.items() if spec.singer}


def renderer_command(renderer):
    """The command that runs one renderer script on a manifest path.

    A host project that runs renderers in their own environments rebinds this.
    """
    return [sys.executable, "-m", "soundbench.scripts." + renderer.stem]


def vocal_marks(marks, bindings, names, model):
    """Route shared score marks to their selected singer model, without mutation.

    A mark's part is matched among the sung parts only (every SINGERS model, in
    track order), so a numeric part counts singers.
    """
    sung = [i for i in sorted(bindings) if bindings[i].model in SINGERS]
    selected = []
    for mark in marks:
        matches = matching_tracks(mark["part"], sung, names)
        if len(matches) != 1:
            raise ValueError("a singing mark's part must select one sung part")
        if bindings[matches[0]].model == model:
            model_tracks = [i for i in sorted(bindings) if bindings[i].model == model]
            selected.append({**mark, "part": str(model_tracks.index(matches[0]) + 1)})
    return selected


def render_model_stems(performed_midi, score_midi, settings, bindings, output_dir, piece, workers=1):
    """Render every model's tracks, each model's renderer in its own process.

    Up to `workers` renderers run at once, and each manifest offers the renderer
    `workers` processes of its own (the piano renders spans of time across them).
    """
    import mido
    tracks = mido.MidiFile(performed_midi).tracks
    jobs = {}
    for ordinal, (index, binding) in enumerate(sorted(bindings.items()), 1):
        if binding.model is None:
            continue
        slug = re.sub(r"[^a-z0-9_-]+", "-", tracks[index].name.casefold()).strip("-") or "track"
        jobs.setdefault(binding.model, []).append(
            {"index": index, "output": str(output_dir / f"{piece}.stem.{ordinal:02d}-{slug}.raw.wav")})

    def run(model):
        renderer, suffix = RENDERERS[model]
        manifest = output_dir / f"{piece}.{suffix}.json"
        model_settings = settings
        if model in SINGERS and settings.get("singing", {}).get("marks"):
            names = {i: tracks[i].name for i in bindings}
            model_settings = {**model_settings, "singing": {**settings["singing"],
                "marks": vocal_marks(settings["singing"]["marks"], bindings, names, model)}}
        manifest.write_text(json.dumps({"performed_midi": str(performed_midi),
                                        "score_midi": str(score_midi), "settings": model_settings,
                                        "jobs": jobs[model], "workers": workers}, indent=2) + "\n")
        process = subprocess.run([*renderer_command(renderer), str(manifest)],
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return manifest, process

    # Schedule the heaviest multi-worker renderers first so short stems fill the shadow.
    ordered = sorted(jobs, key=lambda m: 0 if m == "piano" else (1 if m == "drums" else 2))
    with ThreadPoolExecutor(workers) as pool:
        runs = dict(zip(ordered, pool.map(run, ordered)))
    stems = {}
    for model, (manifest, process) in runs.items():
        if process.returncode:
            raise ValueError(f"{model} model render failed:\n{process.stdout}{process.stderr}")
        print(process.stdout, end="")
        stems.update(json.loads(manifest.with_suffix(".metrics.json").read_text())["stems"])
    return stems
