"""ASR intelligibility evaluation harness for singing voices on CUDA/CPU.

Runs two complementary English recognizers with zero language-model temperature:
  - whisper:  faster-whisper `large-v3-turbo` (CUDA float16 when available),
              language="en", temperature=0.0, condition_on_previous_text=False.
  - parakeet: onnx-asr `nemo-parakeet-tdt-0.6b-v2` (weak-prior TDT transducer;
              stricter judge of sung consonant/vowel clarity).

Reuses the exact text normalisation, Levenshtein alignment, and WER scoring from
`folk-variations/scripts/asr_gate.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
DEFAULT_WHISPER_MODEL = os.environ.get("ASR_WHISPER_MODEL", "large-v3-turbo")
DEFAULT_PARAKEET_MODEL = os.environ.get("ASR_PARAKEET_MODEL", "nemo-parakeet-tdt-0.6b-v2")

# ---------------------------------------------------------------------------
# Normalisation and WER (exact logic from folk-variations/scripts/asr_gate.py)
# ---------------------------------------------------------------------------

COMPOUNDS = {
    "goodnight": "good night",
    "goodbye": "good bye",
    "wineglass": "wine glass",
    "alright": "all right",
    "lowdown": "low down",
    "wildflower": "wild flower",
    "harbour": "harbor",
}

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """Spell 0-999 in words; larger numbers are left as digits."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def normalise(text: str) -> list[str]:
    """Lower-case word list matching folk-variations/scripts/asr_gate.py."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = re.sub(r"[-\u2010-\u2015/]", " ", text)
    text = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    words: list[str] = []
    for w in text.split():
        w = w.strip("'") if not w.endswith("in'") else w.lstrip("'")
        if w:
            words += COMPOUNDS.get(w, w).split()
    return words


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment as a list of (op, ref_word, hyp_word), op in ok/sub/del/ins."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
            )
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Word error rate of hypothesis against reference after normalise()."""
    ref, hyp = normalise(reference), normalise(hypothesis)
    ops = align(ref, hyp)
    count = {k: sum(o[0] == k for o in ops) for k in ("sub", "del", "ins")}
    errors = count["sub"] + count["del"] + count["ins"]
    return {
        "wer": float(errors / max(len(ref), 1)),
        "n_ref": len(ref),
        **count,
        "errors": [list(o) for o in ops if o[0] != "ok"],
    }


# ---------------------------------------------------------------------------
# Audio loading (mono 16 kHz float32, peak-scaled to 0.9)
# ---------------------------------------------------------------------------

def load_audio_16k(
    source: str | Path | tuple[np.ndarray, int],
    start: float | None = None,
    end: float | None = None,
) -> np.ndarray:
    """Load mono float32 audio at 16 kHz from a file path or (array, sr) pair."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            info = sf.info(str(path))
            sr = info.samplerate
            a = int(round((start or 0.0) * sr))
            frames = -1 if end is None else max(0, int(round(end * sr)) - a)
            audio, sr = sf.read(str(path), start=a, frames=frames, dtype="float64", always_2d=True)
            audio = audio.mean(axis=1)
        except Exception:
            cmd = ["ffmpeg", "-nostdin", "-v", "error"]
            if start is not None:
                cmd += ["-ss", f"{start:.3f}"]
            if end is not None:
                cmd += ["-to", f"{end:.3f}"] if start is None else ["-t", f"{end - start:.3f}"]
            cmd += ["-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
            return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()
    else:
        audio, sr = source
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim > 1:
            audio = audio.mean(axis=0 if audio.shape[0] < audio.shape[1] else 1)
        a = int(round((start or 0.0) * sr))
        b = len(audio) if end is None else int(round(end * sr))
        audio = audio[a:b]

    if sr != SR and len(audio) > 0:
        g = gcd(int(sr), SR)
        audio = resample_poly(audio, SR // g, int(sr) // g)
    return np.asarray(audio, dtype=np.float32)


# ---------------------------------------------------------------------------
# Lazy model cache & backends
# ---------------------------------------------------------------------------

_MODELS: dict[str, Any] = {}


_CU12_PRELOADED = False


def _preload_cu12_libs() -> None:
    """Preload pip-installed NVIDIA cuBLAS 12 / cuDNN 9 libs so ctranslate2 works on CUDA 13 hosts."""
    global _CU12_PRELOADED
    if _CU12_PRELOADED:
        return
    import ctypes
    import glob
    import sysconfig

    roots = {
        Path(sysconfig.get_paths().get("purelib", "")),
        Path(sysconfig.get_paths().get("platlib", "")),
    }
    for root in roots:
        if not root.exists():
            continue
        for sub in ("nvidia/cublas/lib/libcublas*.so.12", "nvidia/cudnn/lib/libcudnn*.so.9"):
            for p in sorted(glob.glob(str(root / sub))):
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    _CU12_PRELOADED = True


def _get_whisper(model_name: str = DEFAULT_WHISPER_MODEL, device: str | None = None):
    key = ("whisper", model_name, device)
    if key not in _MODELS:
        _preload_cu12_libs()
        import ctranslate2
        from faster_whisper import WhisperModel

        use_cuda = (device == "cuda") or (device is None and ctranslate2.get_cuda_device_count() > 0)
        dev = "cuda" if use_cuda else "cpu"
        compute_type = "float16" if use_cuda else "int8"
        _MODELS[key] = WhisperModel(model_name, device=dev, compute_type=compute_type)
    return _MODELS[key]


def _get_parakeet(model_name: str = DEFAULT_PARAKEET_MODEL):
    key = ("parakeet", model_name)
    if key not in _MODELS:
        import onnx_asr
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        try:
            model = onnx_asr.load_model(model_name, providers=providers)
        except Exception:
            model = onnx_asr.load_model(model_name, providers=["CPUExecutionProvider"])
        _MODELS[key] = model
    return _MODELS[key]


def clear_model_cache() -> None:
    """Release loaded ASR models and GPU/CPU buffers."""
    _MODELS.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_whisper(
    audio: np.ndarray,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    word_timestamps: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    model = _get_whisper(model_name, device=device)
    segments, info = model.transcribe(
        audio,
        language="en",
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=word_timestamps,
        beam_size=5,
        vad_filter=False,
    )
    texts: list[str] = []
    words: list[dict[str, Any]] = []
    for seg in segments:
        if seg.text:
            texts.append(seg.text.strip())
        if word_timestamps and seg.words:
            for w in seg.words:
                tok = w.word.strip()
                if tok:
                    words.append(
                        {
                            "word": tok,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "p": round(float(w.probability), 4),
                        }
                    )
    return {
        "text": " ".join(texts).strip(),
        "words": words,
        "language": getattr(info, "language", "en"),
        "model_id": model_name,
    }


def _run_parakeet(
    audio: np.ndarray,
    *,
    model_name: str = DEFAULT_PARAKEET_MODEL,
    word_timestamps: bool = True,
) -> dict[str, Any]:
    model = _get_parakeet(model_name)
    words: list[dict[str, Any]] = []
    if word_timestamps and hasattr(model, "with_timestamps"):
        res = model.with_timestamps().recognize(audio, sample_rate=SR)
        text = (getattr(res, "text", None) or "").strip()
        tokens = getattr(res, "tokens", None) or []
        timestamps = getattr(res, "timestamps", None) or []
        for idx, tok in enumerate(tokens):
            t_start = float(timestamps[idx]) if idx < len(timestamps) else 0.0
            t_end = float(timestamps[idx + 1]) if idx + 1 < len(timestamps) else t_start
            if not words or tok.startswith(" "):
                words.append({"word": tok.strip(), "start": round(t_start, 3), "end": round(t_end, 3)})
            else:
                words[-1]["word"] += tok
                words[-1]["end"] = round(t_end, 3)
        words = [w for w in words if w["word"]]
    else:
        res = model.recognize(audio, sample_rate=SR)
        text = res.strip() if isinstance(res, str) else (getattr(res, "text", "") or "").strip()
    return {
        "text": text,
        "words": words,
        "model_id": model_name,
    }


def transcribe(
    source: str | Path | tuple[np.ndarray, int],
    model: str = "whisper",
    *,
    start: float | None = None,
    end: float | None = None,
    word_timestamps: bool = True,
) -> dict[str, Any]:
    """Transcribe a file path or (array, sr) pair with 'whisper' or 'parakeet'."""
    audio = load_audio_16k(source, start=start, end=end)
    if len(audio) < SR // 10:
        return {"text": "", "words": [], "model": model}
    peak = float(np.abs(audio).max())
    if peak > 0:
        audio = (audio / peak * 0.9).astype(np.float32)
    if model == "whisper":
        out = _run_whisper(audio, word_timestamps=word_timestamps)
    elif model == "parakeet":
        out = _run_parakeet(audio, word_timestamps=word_timestamps)
    else:
        raise ValueError(f"Unknown ASR model {model!r}; expected 'whisper' or 'parakeet'")
    return {"model": model, **out}


def evaluate_asr_items(
    items: list[dict[str, Any]],
    *,
    models: tuple[str, ...] = ("whisper", "parakeet"),
    word_timestamps: bool = False,
) -> dict[str, Any]:
    """Evaluate a list of {'item_id', 'path', 'reference', ...} dicts across recognizers."""
    rows: list[dict[str, Any]] = []
    for m in models:
        for it in items:
            hyp = transcribe(
                it["path"],
                model=m,
                start=it.get("start"),
                end=it.get("end"),
                word_timestamps=word_timestamps,
            )
            sc = wer(it["reference"], hyp["text"])
            row = {
                "item_id": it.get("item_id", str(it["path"])),
                "corpus": it.get("corpus", "unknown"),
                "split": it.get("split", "unknown"),
                "singer": it.get("singer", "unknown"),
                "voice_class": it.get("voice_class", "unknown"),
                "technique": it.get("technique", "unknown"),
                "model": m,
                "reference": it["reference"],
                "hypothesis": hyp["text"],
                "wer": round(sc["wer"], 4),
                "n_ref": sc["n_ref"],
                "sub": sc["sub"],
                "del": sc["del"],
                "ins": sc["ins"],
                "errors": sc["errors"],
            }
            if word_timestamps:
                row["words"] = hyp["words"]
            rows.append(row)

    summary: dict[str, Any] = {}
    for m in models:
        m_rows = [r for r in rows if r["model"] == m]
        groups: dict[str, list[float]] = {"all": [r["wer"] for r in m_rows]}
        for r in m_rows:
            groups.setdefault(f"{r['corpus']}/{r['split']}", []).append(r["wer"])
            groups.setdefault(f"{r['corpus']}/all", []).append(r["wer"])
            if r.get("technique") and r["technique"] != "unknown":
                groups.setdefault(f"{r['corpus']}/tech/{r['technique']}", []).append(r["wer"])
            if r.get("voice_class") and r["voice_class"] != "unknown":
                groups.setdefault(f"{r['corpus']}/{r['split']}/{r['voice_class']}", []).append(r["wer"])
        summary[m] = {}
        for gname, vals in sorted(groups.items()):
            arr = np.asarray(vals, dtype=float)
            q1, med, q3 = np.percentile(arr, [25, 50, 75]) if len(arr) else (np.nan, np.nan, np.nan)
            summary[m][gname] = {
                "n": int(len(arr)),
                "mean_wer": round(float(arr.mean()), 4) if len(arr) else None,
                "median_wer": round(float(med), 4) if len(arr) else None,
                "q1": round(float(q1), 4) if len(arr) else None,
                "q3": round(float(q3), 4) if len(arr) else None,
                "min": round(float(arr.min()), 4) if len(arr) else None,
                "max": round(float(arr.max()), 4) if len(arr) else None,
            }
    return {"models": list(models), "summary": summary, "results": rows}


DEFAULT_TRAIN_BASELINE_SINGERS = (
    "male1",
    "male4",
    "male8",
    "female1",
    "female5",
    "female7",
)


def _is_english_language(lang: str | None) -> bool:
    s = (lang or "").strip().lower()
    if not s:
        return False
    tokens = [tok for tok in re.split(r"[^a-z]+", s) if tok]
    return any(tok in ("en", "eng", "english") for tok in tokens)


def build_human_baseline_pairs(
    corpus_index: dict[str, Any],
    *,
    train_singers: tuple[str, ...] = DEFAULT_TRAIN_BASELINE_SINGERS,
    include_all_sung_row: bool = True,
) -> list[dict[str, Any]]:
    """Build real-human ASR baseline pairs from corpus_index.json.

    Selects:
      - VocalSet `row` excerpts for all heldout (male11, female4), all val (male9, female8),
        and 6 balanced train singers (3 male, 3 female), excluding `row:spoken`.
      - All English `vocadito` solo singing clips that have non-empty lyrics.
    """
    keep_train = set(train_singers)
    pairs: list[dict[str, Any]] = []
    for it in corpus_index.get("items", []):
        corpus = it.get("corpus")
        if corpus == "vocalset":
            tech = it.get("technique") or ""
            if not tech.startswith("row:") or tech == "row:spoken":
                continue
            if not include_all_sung_row and tech not in ("row:straight", "row:vibrato"):
                continue
            if it["split"] not in ("heldout", "val") and it["singer"] not in keep_train:
                continue
            ref = it.get("lyrics")
            if not ref:
                continue
            pairs.append(
                {
                    "item_id": it["item_id"],
                    "corpus": "vocalset",
                    "split": it["split"],
                    "singer": it["singer"],
                    "voice_class": it["voice_class"],
                    "technique": tech,
                    "path": it["path"],
                    "reference": ref,
                }
            )
        elif corpus == "vocadito":
            if not _is_english_language(it.get("language")):
                continue
            ref = (it.get("lyrics") or "").strip()
            if not ref:
                continue
            pairs.append(
                {
                    "item_id": it["item_id"],
                    "corpus": "vocadito",
                    "split": it["split"],
                    "singer": it["singer"],
                    "voice_class": it["voice_class"],
                    "technique": it.get("technique", "solo_en"),
                    "path": it["path"],
                    "reference": ref,
                }
            )
    return pairs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score sung audio intelligibility with Whisper + Parakeet")
    p.add_argument("files", nargs="*", help="Audio file paths")
    p.add_argument("--text", help="Reference lyric text for all files")
    p.add_argument("--pairs", type=Path, help="JSON list of {item_id, path, reference, ...} objects")
    p.add_argument(
        "--from-corpus-index",
        type=Path,
        help="Build and score real-human baseline directly from corpus_index.json",
    )
    p.add_argument("--model", choices=["whisper", "parakeet", "both"], default="both")
    p.add_argument("--word-timestamps", action="store_true")
    p.add_argument("--json", type=Path, help="Write JSON report")
    args = p.parse_args(argv)

    models = ("whisper", "parakeet") if args.model == "both" else (args.model,)
    if args.from_corpus_index:
        corpus_idx = json.loads(args.from_corpus_index.read_text())
        items = build_human_baseline_pairs(corpus_idx)
        print(f"Loaded {len(items)} real-human ASR baseline clips from {args.from_corpus_index}", flush=True)
    elif args.pairs:
        items = json.loads(args.pairs.read_text())
    else:
        if not args.text or not args.files:
            p.error("Provide --from-corpus-index, --pairs JSON, or both FILES and --text")
        items = [{"item_id": Path(f).stem, "path": f, "reference": args.text} for f in args.files]

    report = evaluate_asr_items(items, models=models, word_timestamps=args.word_timestamps)
    for r in report["results"]:
        print(
            f"[{r['model']:8s}] {r['item_id']:36s} WER={r['wer']:.3f} "
            f"(S{r['sub']} D{r['del']} I{r['ins']}/{r['n_ref']})  {r['hypothesis'][:70]}",
            flush=True,
        )
    print("\nSummary:")
    print(json.dumps(report["summary"], indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
