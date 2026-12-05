"""Real against model for held-out notes: figures, loudness-matched pairs and a table.

    uv run python -m soundbench.scripts.models.chamber_fit.report trumpet \\
        --notes references/audio/fit/iowa/trumpet/notes.json --preset build/chamber-fit/trumpet/preset.toml \\
        --out build/chamber-fit/trumpet/report --pitches 56 62 68 74 80

For each named pitch and dynamic: a figure of the real note's spectrogram, the
model's, their steady harmonic levels and their level envelopes; and a WAV of
the real note, half a second of silence, then the model's, each at -23 LUFS.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import pyloudnorm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.chamber_fit.features import note_features, envelope_db
from soundbench.scripts.models.chamber_fit.fit import VELOCITY

SR = 48000


def a_weight(f):
    f2 = np.asarray(f, float)**2
    ra = 12194**2*f2**2/((f2+20.6**2)*np.sqrt((f2+107.7**2)*(f2+737.9**2))*(f2+12194**2))
    return 20*np.log10(np.maximum(ra, 1e-12)) + 2.0


def spectrogram(ax, x, title):
    n, hop = 2048, 256
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]*np.hanning(n)
    s = 20*np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)
    f = np.fft.rfftfreq(n, 1/SR)
    s = s + a_weight(f)
    s -= s.max()
    ax.imshow(s.T, origin="lower", aspect="auto", vmin=-80, vmax=0, cmap="magma",
              extent=[0, len(x)/SR, 0, SR/2])
    ax.set_ylim(0, 8000); ax.set_title(title, fontsize=9); ax.set_xlabel("s"); ax.set_ylabel("Hz (A-weighted)")


def matched(x, meter):
    return x * 10**((-23 - meter.integrated_loudness(x))/20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instrument")
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--preset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pitches", type=int, nargs="+", required=True)
    args = ap.parse_args()
    c = cw.load_config(args.instrument, args.preset)
    notes = json.loads(args.notes.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    meter = pyloudnorm.Meter(SR)
    rows = []
    for note in notes:
        if note["pitch"] not in args.pitches:
            continue
        real, _ = sf.read(args.notes.parent/note["path"])
        length = min(note["duration_s"], 2.5)
        model = cw.render([dict(time=.05, off=.05+length, pitch=note["pitch"], velocity=VELOCITY[note["dynamic"]])],
                          length+.6, c, args.instrument)
        hz = 440*2**((note["pitch"]-69)/12)
        fr, fm = note_features(real, SR, hz), note_features(model, SR, hz)
        on = np.flatnonzero(envelope_db(real) > envelope_db(real).max()-40)[0]*480
        real = real[max(0, on-2400):max(0, on-2400)+len(model)]
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
        spectrogram(ax[0], real, f"recorded {note['pitch']} {note['dynamic']}")
        spectrogram(ax[1], model, f"model v{VELOCITY[note['dynamic']]}")
        n = min(len(fr["harmonics"]), len(fm["harmonics"]))
        ax[2].plot(range(1, n+1), fr["harmonics"][:n], "o-", label="recorded")
        ax[2].plot(range(1, n+1), fm["harmonics"][:n], "s-", label="model")
        ax[2].set_ylim(-70, 2); ax[2].set_xlabel("harmonic"); ax[2].set_ylabel("dB re total"); ax[2].legend(fontsize=8)
        ax[2].set_title(f"steady harmonics; model {fm['cents']:+.0f} c", fontsize=9)
        for x, label in ((real, "recorded"), (model, "model")):
            e = envelope_db(x)
            ax[3].plot(np.arange(len(e))*.01, e - e.max(), label=label)
        ax[3].set_ylim(-60, 3); ax[3].set_xlabel("s"); ax[3].set_ylabel("dB re peak"); ax[3].legend(fontsize=8)
        ra = f"{fr['attack_s']*1000:.0f}" if fr["attack_s"] is not None else "?"
        ma = f"{fm['attack_s']*1000:.0f}" if fm["attack_s"] is not None else "?"
        ax[3].set_title(f"envelope; attack {ra} vs {ma} ms", fontsize=9)
        fig.tight_layout()
        stem = f"{args.instrument}-{note['pitch']}-{note['dynamic']}"
        fig.savefig(args.out/f"{stem}.png", dpi=90); plt.close(fig)
        pair = np.concatenate([matched(real, meter), np.zeros(SR//2), matched(model, meter)])
        sf.write(args.out/f"{stem}-real-then-model.wav", (pair*.9/max(1, np.abs(pair).max())).astype(np.float32), SR, subtype="FLOAT")
        rows.append(dict(pitch=note["pitch"], dynamic=note["dynamic"], recorded=fr, model=fm))
    (args.out/"report.json").write_text(json.dumps(rows, indent=1)+"\n")
    print(f"{len(rows)} held-out notes -> {args.out}")


if __name__ == "__main__":
    main()
