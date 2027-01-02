"""Frozen evaluation suite & Human-to-Human Cloud Yardstick (H-units).

Builds:
  1. `frozen_eval_manifest.json`:
     Balanced, strictly speaker-disjoint evaluation suite spanning:
       - VocalSet held-out singers (`male11`, `female4`) + all 18 train/val singers on the
         exact same tasks:
           * `long_straight_low`  (5 vowels /a,e,i,o,u/, lowest sustained note window)
           * `long_straight_high` (5 vowels /a,e,i,o,u/, upper sustained note window)
           * `long_forte`         (5 vowels, core sustained note window)
           * `long_pp`            (5 vowels, core sustained note window)
           * `long_messa`         (5 vowels for m11, 4 for f4 — fixed-pitch crescendo-decrescendo sweep)
           * `scale_vibrato`      (5 vowels, vibrato singing)
           * `scale_breathy`      (5 vowels, breathy singing)
           * `scale_belt`         (5 vowels, belted singing)
           * `excerpt_row_straight` & `excerpt_row_vibrato` (sung English words)
       - vocadito (CC BY 4.0) held-out singers (`S7, S9, S12, S13, S16, S29`, 10 tracks)
         + train/val singers (23 singers, 30 tracks) with ground-truth F0 and lyrics.
  2. `real_singer_features.json`:
     Compact physical feature summary extracted once for every task in the frozen manifest.
  3. `human_cloud_yardstick.json`:
     - Pairwise human-to-human distances across all pairs of distinct real singers of the
       same voice class singing the exact same task (calibrated strictly on the 18
       non-heldout VocalSet singers, NEVER using `male11` or `female4`!).
     - Leave-one-singer-out (LOSO) distances for each real singer against all other
       same-voice-class singers (both crowd median and nearest-neighbor).
     - Composite distance $D$ in **Human Units (H-units)** calibrated so that
       `1.00 H` == exact median pairwise distance between two real human singers of the
       same voice class on the exact same task.
     - Unseen-human sanity check verifying where held-out `male11` and `female4` land
       inside the Human Cloud.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from soundbench.voice_loop.corpus import (
    VOCALSET_HELDOUT_SINGERS,
    VOWELS,
    build_corpus_index,
)
from soundbench.voice_loop.eval_harness import (
    BAND_NAMES,
    compare_acoustic_features,
    extract_acoustic_features,
    held_note_spans,
    load_f0_csv,
    load_mono,
    track_pitch,
)

# ---------------------------------------------------------------------------
# Composite H-unit metric definitions & balanced physical group weights
# ---------------------------------------------------------------------------
# Groups sum to equal domain weight so no redundant family dominates:
#   Spectral & Balance (0.30): spectral_envelope_mae_db (0.12), band_balance_mae_db (0.10), harmonic_envelope_mae_db (0.08)
#   Glottal & Ring     (0.25): h1_h2_err_db (0.07), h1_re_total_err_db (0.06), alpha_ratio_err_db (0.06), harmonic_unevenness_err_db (0.06)
#   Inter-partial Noise(0.15): valley_snr_mae_db (0.10), praat_hnr_err_db (0.05)
#   Dynamics & Motion  (0.20): alpha_slope_err_db_per_db (0.05), vibrato_extent_err_cents (0.04), am_vib_err_db (0.03), partial_mod_err_db (0.04), cycle_lag16_err (0.04)
#   Harshness          (0.10): sharpness_din_p95_err (0.06), purity_p95_err_db (0.04)

COMPOSITE_WEIGHTS: dict[str, float] = {
    "spectral_envelope_mae_db": 0.12,
    "band_balance_mae_db": 0.10,
    "harmonic_envelope_mae_db": 0.08,
    "h1_h2_err_db": 0.07,
    "h1_re_total_err_db": 0.06,
    "alpha_ratio_err_db": 0.06,
    "harmonic_unevenness_err_db": 0.06,
    "valley_snr_mae_db": 0.10,
    "praat_hnr_err_db": 0.05,
    "alpha_slope_err_db_per_db": 0.05,
    "vibrato_extent_err_cents": 0.04,
    "am_vib_err_db": 0.03,
    "partial_mod_err_db": 0.04,
    "cycle_lag16_err": 0.04,
    "sharpness_din_p95_err": 0.06,
    "purity_p95_err_db": 0.04,
}

REPORTED_SUBMETRICS: tuple[str, ...] = (
    "spectral_envelope_mae_db",
    "mel_1024_mae_db",
    "mel_4096_mae_db",
    "logf_2048_mae_db",
    "band_balance_mae_db",
    "harmonic_envelope_mae_db",
    "h1_h2_err_db",
    "h1_re_total_err_db",
    "alpha_ratio_err_db",
    "singers_formant_peak_err_db",
    "harmonic_unevenness_err_db",
    "valley_snr_mae_db",
    "inter_partial_noise_mae_db",
    "praat_hnr_err_db",
    "alpha_slope_err_db_per_db",
    "dynamic_range_err_db",
    "vibrato_extent_err_cents",
    "vibrato_rate_err_hz",
    "am_vib_err_db",
    "partial_mod_err_db",
    "onset_attack_err_db",
    "cycle_lag16_err",
    "cycle_decorr_drop_err",
    "sharpness_din_p95_err",
    "purity_p95_err_db",
)


def _dist_stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None, "p10": None, "p90": None, "mean": None}
    p10, q1, med, q3, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(len(arr)),
        "median": round(float(med), 4),
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "p10": round(float(p10), 4),
        "p90": round(float(p90), 4),
        "mean": round(float(arr.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Note window detection for VocalSet multi-pitch long_tones files
# ---------------------------------------------------------------------------

def _find_long_tone_windows(job: tuple[str, str, str]) -> tuple[str, list[dict[str, float]]]:
    """Detect distinct sustained pitch spans inside a VocalSet long_tones WAV file."""
    item_id, path, voice_class = job
    try:
        y, sr = load_mono(path)
        t, f0, _, _ = track_pitch(y, sr, voice_class=voice_class)
        spans = held_note_spans(f0, min_dur_s=0.55, max_semi=1.6)
        notes = []
        for a, b in spans:
            f_seg = f0[a:b]
            f_seg = f_seg[f_seg > 0]
            if len(f_seg) == 0:
                continue
            notes.append(
                {
                    "start_s": round(max(0.0, float(t[a]) - 0.12), 3),
                    "end_s": round(min(len(y) / sr, float(t[b - 1]) + 0.12), 3),
                    "dur_s": round(float(t[b - 1] - t[a]), 3),
                    "median_f0_hz": round(float(np.median(f_seg)), 2),
                }
            )
        # Merge duplicate-pitch fragments separated by < 0.35s (e.g. pp breath break)
        merged: list[dict[str, float]] = []
        for note in notes:
            if (
                merged
                and note["start_s"] - merged[-1]["end_s"] < 0.40
                and abs(12.0 * np.log2(note["median_f0_hz"] / merged[-1]["median_f0_hz"])) < 1.5
            ):
                merged[-1]["end_s"] = note["end_s"]
                merged[-1]["dur_s"] = round(merged[-1]["end_s"] - merged[-1]["start_s"], 3)
                merged[-1]["median_f0_hz"] = round(0.5 * (merged[-1]["median_f0_hz"] + note["median_f0_hz"]), 2)
            else:
                merged.append(note)
        return item_id, merged
    except Exception:
        return item_id, []


def build_frozen_eval_manifest(
    corpus_index: dict[str, Any],
    *,
    out_path: Path | None = None,
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Build the frozen, balanced evaluation manifest across all VocalSet singers + vocadito."""
    items = corpus_index["items"]
    vs_items = [it for it in items if it["corpus"] == "vocalset"]
    voc_items = [it for it in items if it["corpus"] == "vocadito"]

    # Detect pitch spans in all VocalSet long_tones files we use (straight, forte, pp, messa)
    lt_wanted = [
        it
        for it in vs_items
        if it["category"] == "long_tones"
        and it["technique"] in ("straight", "forte", "pp", "messa")
        and it["vowel"] in VOWELS
    ]
    workers = n_workers or max(1, min(8, os.cpu_count() or 4))
    jobs = [(it["item_id"], it["path"], it["voice_class"]) for it in lt_wanted]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        lt_windows = dict(ex.map(_find_long_tone_windows, jobs, chunksize=8))

    eval_tasks: list[dict[str, Any]] = []

    def _add_task(
        base: dict[str, Any],
        *,
        task_group: str,
        task_key: str,
        start_s: float | None = None,
        end_s: float | None = None,
        note_f0_hz: float | None = None,
    ) -> None:
        tid = f"{base['corpus']}:{base['singer']}:{task_key}"
        eval_tasks.append(
            {
                "eval_id": tid,
                "corpus": base["corpus"],
                "split": base["split"],
                "singer": base["singer"],
                "voice_class": base["voice_class"],
                "task_group": task_group,
                "task_key": task_key,
                "category": base["category"],
                "technique": base["technique"],
                "vowel": base["vowel"],
                "path": base["path"],
                "rel_path": base["rel_path"],
                "start_s": start_s,
                "end_s": end_s,
                "expected_f0_hz": note_f0_hz,
                "duration_s": round((end_s - start_s) if (start_s is not None and end_s is not None) else base["duration_s"], 3),
                "language": base.get("language", "en"),
                "lyrics": base.get("lyrics"),
                "f0_annotation_path": base.get("f0_annotation_path"),
                "license": base.get("license", "CC BY 4.0"),
            }
        )

    # Deduplicate VocalSet items by (singer, category, technique, vowel), picking longest clean file
    vs_by_key: dict[tuple[str, str, str, str | None], dict[str, Any]] = {}
    for it in vs_items:
        key = (it["singer"], it["category"], it["technique"], it["vowel"])
        if key not in vs_by_key or it["duration_s"] > vs_by_key[key]["duration_s"]:
            vs_by_key[key] = it

    singers = sorted({it["singer"] for it in vs_items})
    for singer in singers:
        # 1) long_tones/straight -> split into low pitch (lowest note) and high pitch (middle/upper note)
        for v in VOWELS:
            base = vs_by_key.get((singer, "long_tones", "straight", v))
            if base is None:
                continue
            notes = sorted(lt_windows.get(base["item_id"], []), key=lambda x: x["median_f0_hz"])
            if len(notes) >= 2:
                lo_n = notes[0]
                # Pick the middle note when 3 notes exist (~C4 male / C5 female), else the highest note
                hi_n = notes[1] if len(notes) >= 3 else notes[-1]
                _add_task(
                    base,
                    task_group="held_vowel_straight_low",
                    task_key=f"long_straight_low:{v}",
                    start_s=lo_n["start_s"],
                    end_s=lo_n["end_s"],
                    note_f0_hz=lo_n["median_f0_hz"],
                )
                _add_task(
                    base,
                    task_group="held_vowel_straight_high",
                    task_key=f"long_straight_high:{v}",
                    start_s=hi_n["start_s"],
                    end_s=hi_n["end_s"],
                    note_f0_hz=hi_n["median_f0_hz"],
                )
            elif len(notes) == 1:
                n0 = notes[0]
                _add_task(
                    base,
                    task_group="held_vowel_straight_low",
                    task_key=f"long_straight_low:{v}",
                    start_s=n0["start_s"],
                    end_s=n0["end_s"],
                    note_f0_hz=n0["median_f0_hz"],
                )
            else:
                _add_task(base, task_group="held_vowel_straight_low", task_key=f"long_straight_low:{v}")

        # 2) long_tones/forte & long_tones/pp -> pick the comfortable middle/chest note (2nd note if >=3 else 1st)
        for tech, group in (("forte", "held_vowel_forte"), ("pp", "held_vowel_pp")):
            for v in VOWELS:
                base = vs_by_key.get((singer, "long_tones", tech, v))
                if base is None:
                    continue
                notes = sorted(lt_windows.get(base["item_id"], []), key=lambda x: x["median_f0_hz"])
                if notes:
                    chosen = notes[1] if len(notes) >= 3 else notes[0]
                    _add_task(
                        base,
                        task_group=group,
                        task_key=f"long_{tech}:{v}",
                        start_s=chosen["start_s"],
                        end_s=chosen["end_s"],
                        note_f0_hz=chosen["median_f0_hz"],
                    )
                else:
                    _add_task(base, task_group=group, task_key=f"long_{tech}:{v}")

        # 3) long_tones/messa -> pick the longest clean fixed-pitch messa di voce swell
        for v in VOWELS:
            base = vs_by_key.get((singer, "long_tones", "messa", v))
            if base is None:
                continue
            notes = lt_windows.get(base["item_id"], [])
            if notes:
                # Prefer middle-pitch long sweep (>= 2s), else longest sweep
                long_n = [n for n in notes if n["dur_s"] >= 2.0]
                chosen = max(long_n or notes, key=lambda x: x["dur_s"])
                _add_task(
                    base,
                    task_group="messa_di_voce",
                    task_key=f"long_messa:{v}",
                    start_s=chosen["start_s"],
                    end_s=chosen["end_s"],
                    note_f0_hz=chosen["median_f0_hz"],
                )
            else:
                _add_task(base, task_group="messa_di_voce", task_key=f"long_messa:{v}")

        # 4) vibrato, breathy, belt across all 5 vowels (from VocalSet scales, with arpeggios fallback)
        for tech, group in (("vibrato", "technique_vibrato"), ("breathy", "technique_breathy"), ("belt", "technique_belt")):
            for v in VOWELS:
                base = vs_by_key.get((singer, "scales", tech, v)) or vs_by_key.get((singer, "arpeggios", tech, v))
                if base is None:
                    continue
                _add_task(base, task_group=group, task_key=f"{tech}:{v}")

        # 5) Sung English words: row:straight and row:vibrato
        for tech in ("row:straight", "row:vibrato"):
            base = vs_by_key.get((singer, "excerpts", tech, None))
            if base is not None:
                _add_task(base, task_group="sung_words_row", task_key=f"excerpt_{tech.replace(':', '_')}")

    # 6) Second CC BY 4.0 corpus: all vocadito solo singing excerpts (heldout + train/val)
    for it in voc_items:
        _add_task(
            it,
            task_group="vocadito_solo",
            task_key=f"vocadito_{it['language'].split('/')[0].replace('+', '_')}",
            note_f0_hz=round(440.0 * 2.0 ** ((it["average_pitch_midi"] - 69.0) / 12.0), 2)
            if it.get("average_pitch_midi") is not None
            else None,
        )

    # Strict leakage guard on VocalSet heldout singers
    for t in eval_tasks:
        if t["corpus"] == "vocalset" and t["singer"] in VOCALSET_HELDOUT_SINGERS:
            assert t["split"] == "heldout"

    counts_by_split: dict[str, int] = {}
    counts_by_group_split: dict[str, dict[str, int]] = {}
    for t in eval_tasks:
        counts_by_split[t["split"]] = counts_by_split.get(t["split"], 0) + 1
        g = counts_by_group_split.setdefault(t["task_group"], {})
        g[t["split"]] = g.get(t["split"], 0) + 1

    manifest = {
        "schema_version": "voice_loop_frozen_eval_manifest_v1",
        "license_policy": "CC BY 4.0 only (VocalSet Zenodo 1193957 + vocadito Zenodo 5557945)",
        "non_negotiable_heldout_singers": {
            "vocalset": sorted(VOCALSET_HELDOUT_SINGERS),
            "vocadito": sorted({t["singer"] for t in eval_tasks if t["corpus"] == "vocadito" and t["split"] == "heldout"}),
        },
        "counts_by_split": counts_by_split,
        "counts_by_group_split": dict(sorted(counts_by_group_split.items())),
        "n_tasks": len(eval_tasks),
        "tasks": eval_tasks,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Feature extraction across the frozen manifest (parallelized across CPU cores)
# ---------------------------------------------------------------------------

def _extract_one_task(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    f0_track = None
    if task.get("f0_annotation_path") and Path(task["f0_annotation_path"]).exists():
        try:
            f0_track = load_f0_csv(task["f0_annotation_path"])
        except Exception:
            f0_track = None
    feat = extract_acoustic_features(
        task["path"],
        voice_class=task["voice_class"],
        start_s=task.get("start_s"),
        end_s=task.get("end_s"),
        target_f0_track=f0_track,
        compute_repeat=True,
        compute_sharpness=True,
    )
    return task["eval_id"], feat


def extract_manifest_features(
    manifest: dict[str, Any],
    *,
    out_path: Path | None = None,
    n_workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract acoustic features for all tasks in the frozen eval manifest."""
    tasks = manifest["tasks"]
    workers = n_workers or max(1, min(8, os.cpu_count() or 4))
    features: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (eid, feat) in enumerate(ex.map(_extract_one_task, tasks, chunksize=4), 1):
            features[eid] = feat
            if i % 100 == 0 or i == len(tasks):
                print(f"  extracted features: {i}/{len(tasks)}", flush=True)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "voice_loop_real_singer_features_v1",
            "n_tasks": len(features),
            "n_valid": sum(1 for f in features.values() if f.get("valid")),
            "features": features,
        }
        out_path.write_text(json.dumps(payload, indent=1) + "\n")
    return features


# ---------------------------------------------------------------------------
# Human-to-Human Cloud Yardstick (calibrated strictly on non-heldout singers)
# ---------------------------------------------------------------------------

def raw_composite_distance(
    comp: dict[str, Any],
    metric_scales: dict[str, float],
    weights: dict[str, float] = COMPOSITE_WEIGHTS,
) -> float | None:
    """Weighted average of (sub-metric error / human-pair median scale) across finite metrics."""
    num = 0.0
    den = 0.0
    for m, w in weights.items():
        val = comp.get(m)
        scale = metric_scales.get(m)
        if val is not None and scale is not None and np.isfinite(val) and scale > 1e-9:
            # Cap extreme single-metric outliers at 10x human median only? No — keep raw linear
            # so catastrophic physical failures (e.g. +20 dB harshness or dead silence) show up!
            num += w * (val / scale)
            den += w
    if den <= 0.0:
        return None
    return float(num / den)


def score_comparison_in_h_units(
    comp: dict[str, Any],
    yardstick: dict[str, Any],
) -> dict[str, Any]:
    """Convert a `compare_acoustic_features` dict into calibrated H-units + per-metric H-ratios."""
    scales = yardstick["h_unit_calibration"]["metric_median_scales"]
    weights = yardstick["h_unit_calibration"]["metric_weights"]
    cal_factor = yardstick["h_unit_calibration"]["composite_calibration_factor"]

    raw = raw_composite_distance(comp, scales, weights)
    comp_h = round(float(raw / cal_factor), 4) if (raw is not None and cal_factor > 0) else None
    per_metric_h = {}
    for m in REPORTED_SUBMETRICS:
        v = comp.get(m)
        s = scales.get(m)
        if v is not None and s is not None and s > 1e-9:
            per_metric_h[m] = round(float(v / s), 3)
        else:
            per_metric_h[m] = None
    return {
        "composite_H": comp_h,
        "per_metric_H": per_metric_h,
        "per_metric_physical": comp,
    }


def _summarize_raw_features(tasks: list[dict[str, Any]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize real-human physical feature distributions by voice class and task group."""
    scalar_paths = {
        "median_f0_hz": ("pitch", "median_f0_hz"),
        "pitch_error_median_cents": ("pitch", "pitch_error_median_cents"),
        "h1_h2_db": ("harmonic_bands", "h1_h2_db"),
        "h1_re_total_db": ("harmonic_bands", "h1_re_total_db"),
        "alpha_ratio_db": ("harmonic_bands", "alpha_ratio_db"),
        "singers_formant_peak_db": ("harmonic_bands", "singers_formant_peak_db"),
        "harmonic_unevenness_db": ("harmonic_bands", "harmonic_unevenness_db"),
        "valley_to_harmonic_snr_1k_6k_db": ("harmonic_bands", "valley_to_harmonic_snr_1k_6k_db"),
        "praat_hnr_db": ("voice_quality", "praat_hnr_db"),
        "praat_jitter_pct": ("voice_quality", "praat_jitter_pct"),
        "praat_shimmer_pct": ("voice_quality", "praat_shimmer_pct"),
        "dynamic_range_db": ("dynamics", "dynamic_range_db"),
        "alpha_vs_level_slope": ("dynamics", "alpha_vs_level_slope"),
        "h1_h2_vs_level_slope": ("dynamics", "h1_h2_vs_level_slope"),
        "ring_vs_level_slope": ("dynamics", "ring_vs_level_slope"),
        "vibrato_extent_cents": ("temporal", "vibrato_extent_cents"),
        "vibrato_rate_hz": ("temporal", "vibrato_rate_hz"),
        "am_vib_db": ("temporal", "am_vib_db"),
        "partial_mod_db": ("temporal", "partial_mod_db"),
        "onset_attack_db": ("temporal", "onset_attack_db"),
        "onset_swell_db": ("temporal", "onset_swell_db"),
        "cycle_corr_lag1_mean": ("repeat", "cycle_corr_lag1_mean"),
        "cycle_corr_lag16_mean": ("repeat", "cycle_corr_lag16_mean"),
        "cycle_decorr_drop_0_to_35c": ("repeat", "cycle_decorr_drop_0_to_35c"),
        "sharpness_din_p95": ("harshness", "sharpness_din_p95"),
        "presence_db_p95": ("harshness", "presence_db_p95"),
        "glare_db_p95": ("harshness", "glare_db_p95"),
        "purity_db_p95": ("harshness", "purity_db_p95"),
    }

    def _agg(sub_tasks: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_valid": len(sub_tasks)}
        for name, (sec, key) in scalar_paths.items():
            vals = []
            for t in sub_tasks:
                v = (features[t["eval_id"]].get(sec) or {}).get(key)
                if v is not None and np.isfinite(v):
                    vals.append(float(v))
            out[name] = _dist_stats(vals)
        # 6-band balance & valley SNR medians
        bb_med, vsnr_med = {}, {}
        for bn in BAND_NAMES:
            bvals = [
                (features[t["eval_id"]].get("harmonic_bands") or {}).get("band_balance_db", {}).get(bn)
                for t in sub_tasks
            ]
            vvals = [
                (features[t["eval_id"]].get("harmonic_bands") or {}).get("valley_to_harmonic_snr_db", {}).get(bn)
                for t in sub_tasks
            ]
            bb_med[bn] = _dist_stats([x for x in bvals if x is not None])
            vsnr_med[bn] = _dist_stats([x for x in vvals if x is not None])
        out["band_balance_db"] = bb_med
        out["valley_to_harmonic_snr_db"] = vsnr_med
        return out

    valid_tasks = [t for t in tasks if features.get(t["eval_id"], {}).get("valid")]
    res: dict[str, Any] = {}
    for vc in ("male", "female"):
        sub = [t for t in valid_tasks if t["corpus"] == "vocalset" and t["split"] != "heldout" and t["voice_class"] == vc]
        res[f"vocalset_{vc}_all_nonheldout"] = _agg(sub)
        for grp in sorted({t["task_group"] for t in sub}):
            res[f"vocalset_{vc}_{grp}"] = _agg([t for t in sub if t["task_group"] == grp])
    voc_valid = [t for t in valid_tasks if t["corpus"] == "vocadito"]
    res["vocadito_all"] = _agg(voc_valid)
    res["vocadito_heldout"] = _agg([t for t in voc_valid if t["split"] == "heldout"])
    return res


def build_human_cloud_yardstick(
    manifest: dict[str, Any],
    features: dict[str, dict[str, Any]],
    *,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compute the Human-to-Human Cloud Yardstick calibrated strictly on non-heldout singers."""
    tasks = manifest["tasks"]
    valid_vs_cal = [
        t
        for t in tasks
        if t["corpus"] == "vocalset"
        and t["split"] in ("train", "val")
        and features.get(t["eval_id"], {}).get("valid")
    ]
    valid_vs_heldout = [
        t
        for t in tasks
        if t["corpus"] == "vocalset"
        and t["split"] == "heldout"
        and features.get(t["eval_id"], {}).get("valid")
    ]

    # Group calibration tasks by (voice_class, task_key) so every pair matches gender/voice_class,
    # vowel, AND exact technique!
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for t in valid_vs_cal:
        buckets.setdefault((t["voice_class"], t["task_key"]), []).append(t)

    # 1) All same-voice-class same-task human-to-human pairs (strictly on 18 train+val singers)
    pair_records: list[dict[str, Any]] = []
    for (vc, tkey), grp in sorted(buckets.items()):
        tgroup = grp[0]["task_group"]
        for ta, tb in combinations(grp, 2):
            if ta["singer"] == tb["singer"]:
                continue
            comp = compare_acoustic_features(features[ta["eval_id"]], features[tb["eval_id"]])
            pair_records.append(
                {
                    "voice_class": vc,
                    "task_group": tgroup,
                    "task_key": tkey,
                    "singer_a": ta["singer"],
                    "singer_b": tb["singer"],
                    "comp": comp,
                }
            )

    # Per-metric pairwise human-to-human cloud statistics
    pairwise_by_metric: dict[str, Any] = {}
    metric_median_scales: dict[str, float] = {}
    for m in REPORTED_SUBMETRICS:
        vals = [r["comp"][m] for r in pair_records if r["comp"].get(m) is not None]
        st = _dist_stats(vals)
        pairwise_by_metric[m] = st
        if st["median"] is not None and st["median"] > 0:
            metric_median_scales[m] = float(st["median"])

    # Compute raw composite on every calibration human pair -> exact calibration constant for 1.00 H
    raw_pair_scores: list[float] = []
    for r in pair_records:
        rc = raw_composite_distance(r["comp"], metric_median_scales, COMPOSITE_WEIGHTS)
        r["raw_composite"] = rc
        if rc is not None:
            raw_pair_scores.append(rc)
    cal_factor = float(np.median(raw_pair_scores))
    for r in pair_records:
        r["H"] = (r["raw_composite"] / cal_factor) if r["raw_composite"] is not None else None

    # Verify exact calibration: median H across calibration pairs == 1.0000
    pair_H_all = [r["H"] for r in pair_records if r["H"] is not None]

    # Breakdown by voice class and by task group
    by_voice_class: dict[str, Any] = {}
    for vc in ("male", "female"):
        sub = [r for r in pair_records if r["voice_class"] == vc]
        by_voice_class[vc] = {
            "n_pairs": len(sub),
            "composite_H": _dist_stats([r["H"] for r in sub if r["H"] is not None]),
            "submetrics": {
                m: _dist_stats([r["comp"][m] for r in sub if r["comp"].get(m) is not None])
                for m in REPORTED_SUBMETRICS
            },
        }

    by_task_group: dict[str, Any] = {}
    for tg in sorted({r["task_group"] for r in pair_records}):
        sub = [r for r in pair_records if r["task_group"] == tg]
        by_task_group[tg] = {
            "n_pairs": len(sub),
            "composite_H": _dist_stats([r["H"] for r in sub if r["H"] is not None]),
            "submetrics": {
                m: _dist_stats([r["comp"][m] for r in sub if r["comp"].get(m) is not None])
                for m in REPORTED_SUBMETRICS
            },
        }

    # 2) Leave-one-singer-out (LOSO) cloud distances on the 18 calibration singers
    loso_crowd_H: list[float] = []
    loso_nn_H: list[float] = []
    loso_by_singer: dict[str, Any] = {}
    cal_singers = sorted({t["singer"] for t in valid_vs_cal})
    for singer in cal_singers:
        s_crowd, s_nn = [], []
        for (vc, tkey), grp in buckets.items():
            mine = [t for t in grp if t["singer"] == singer]
            others = [t for t in grp if t["singer"] != singer]
            if not mine or not others:
                continue
            f_me = features[mine[0]["eval_id"]]
            hs = []
            for ot in others:
                c = compare_acoustic_features(f_me, features[ot["eval_id"]])
                rc = raw_composite_distance(c, metric_median_scales, COMPOSITE_WEIGHTS)
                if rc is not None:
                    hs.append(rc / cal_factor)
            if hs:
                s_crowd.append(float(np.median(hs)))
                s_nn.append(float(np.min(hs)))
        loso_crowd_H.extend(s_crowd)
        loso_nn_H.extend(s_nn)
        loso_by_singer[singer] = {
            "n_tasks": len(s_crowd),
            "median_to_crowd_H": _dist_stats(s_crowd),
            "nearest_human_H": _dist_stats(s_nn),
        }

    # 3) Unseen held-out human sanity check: how far are real `male11` and `female4` from the 18-singer cloud?
    heldout_sanity: dict[str, Any] = {}
    for singer in sorted(VOCALSET_HELDOUT_SINGERS):
        s_tasks = [t for t in valid_vs_heldout if t["singer"] == singer]
        crowd_h, nn_h, pair_h = [], [], []
        sub_vals: dict[str, list[float]] = {m: [] for m in REPORTED_SUBMETRICS}
        for t in s_tasks:
            peers = buckets.get((t["voice_class"], t["task_key"]), [])
            if not peers:
                continue
            f_ho = features[t["eval_id"]]
            hs = []
            for peer in peers:
                c = compare_acoustic_features(f_ho, features[peer["eval_id"]])
                rc = raw_composite_distance(c, metric_median_scales, COMPOSITE_WEIGHTS)
                if rc is not None:
                    h_val = rc / cal_factor
                    hs.append(h_val)
                    pair_h.append(h_val)
                for m in REPORTED_SUBMETRICS:
                    if c.get(m) is not None:
                        sub_vals[m].append(c[m])
            if hs:
                crowd_h.append(float(np.median(hs)))
                nn_h.append(float(np.min(hs)))
        heldout_sanity[singer] = {
            "n_tasks": len(crowd_h),
            "pairwise_to_train_val_H": _dist_stats(pair_h),
            "median_to_crowd_H": _dist_stats(crowd_h),
            "nearest_human_H": _dist_stats(nn_h),
            "submetrics_vs_peers": {m: _dist_stats(v) for m, v in sub_vals.items()},
        }

    # 4) vocadito same-register pairwise human-to-human distances (secondary cross-corpus check)
    voc_valid = [
        t
        for t in tasks
        if t["corpus"] == "vocadito"
        and t["split"] in ("train", "val")
        and features.get(t["eval_id"], {}).get("valid")
    ]
    voc_pairs_h = []
    voc_sub: dict[str, list[float]] = {m: [] for m in REPORTED_SUBMETRICS}
    for ta, tb in combinations(voc_valid, 2):
        if ta["singer"] == tb["singer"] or ta["voice_class"] != tb["voice_class"]:
            continue
        c = compare_acoustic_features(features[ta["eval_id"]], features[tb["eval_id"]])
        rc = raw_composite_distance(c, metric_median_scales, COMPOSITE_WEIGHTS)
        if rc is not None:
            voc_pairs_h.append(rc / cal_factor)
        for m in REPORTED_SUBMETRICS:
            if c.get(m) is not None:
                voc_sub[m].append(c[m])

    yardstick = {
        "schema_version": "voice_loop_human_cloud_yardstick_v1",
        "definition": (
            "1.00 H = exact median composite acoustic distance between two distinct real human singers "
            "of the same voice class performing the exact same vowel and technique, calibrated strictly "
            "on the 18 non-heldout VocalSet singers (train+val; male11 and female4 excluded)."
        ),
        "h_unit_calibration": {
            "calibration_singers_n": len(cal_singers),
            "calibration_singers": cal_singers,
            "excluded_heldout_singers": sorted(VOCALSET_HELDOUT_SINGERS),
            "n_calibration_pairs": len(pair_records),
            "metric_median_scales": {k: round(v, 5) for k, v in metric_median_scales.items()},
            "metric_weights": COMPOSITE_WEIGHTS,
            "composite_calibration_factor": round(cal_factor, 6),
        },
        "human_cloud_pairwise": {
            "composite_H": _dist_stats(pair_H_all),
            "submetrics": pairwise_by_metric,
            "by_voice_class": by_voice_class,
            "by_task_group": by_task_group,
        },
        "human_cloud_loso": {
            "median_to_crowd_H": _dist_stats(loso_crowd_H),
            "nearest_human_H": _dist_stats(loso_nn_H),
            "by_singer": loso_by_singer,
        },
        "heldout_human_sanity_check": heldout_sanity,
        "vocadito_cross_corpus_cloud": {
            "n_pairs": len(voc_pairs_h),
            "composite_H": _dist_stats(voc_pairs_h),
            "submetrics": {m: _dist_stats(v) for m, v in voc_sub.items()},
        },
        "real_singer_feature_distributions": _summarize_raw_features(tasks, features),
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(yardstick, indent=2) + "\n")
    return yardstick


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build frozen eval manifest and Human-to-Human Cloud Yardstick")
    p.add_argument("--data-dir", type=Path, default=Path("/content/voice-loop/data"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/voice-loop/artifacts/corpus"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("1) Indexing corpora...", flush=True)
    corpus_idx = build_corpus_index(args.data_dir, args.out_dir / "corpus_index.json")

    print("2) Building frozen evaluation manifest...", flush=True)
    manifest = build_frozen_eval_manifest(
        corpus_idx, out_path=args.out_dir / "frozen_eval_manifest.json", n_workers=args.workers
    )
    print(f"   Manifest tasks: {manifest['n_tasks']} | splits={manifest['counts_by_split']}", flush=True)

    print("3) Extracting acoustic features across all manifest tasks...", flush=True)
    features = extract_manifest_features(
        manifest, out_path=args.out_dir / "real_singer_features.json", n_workers=args.workers
    )

    print("4) Computing Human-to-Human Cloud Yardstick...", flush=True)
    yardstick = build_human_cloud_yardstick(
        manifest, features, out_path=args.out_dir / "human_cloud_yardstick.json"
    )
    pw = yardstick["human_cloud_pairwise"]["composite_H"]
    loso = yardstick["human_cloud_loso"]["median_to_crowd_H"]
    nn = yardstick["human_cloud_loso"]["nearest_human_H"]
    print(
        f"DONE! Pairwise H={pw['median']:.3f} [IQR {pw['q1']:.3f}-{pw['q3']:.3f}] (n={pw['n']}) | "
        f"LOSO crowd={loso['median']:.3f} | LOSO NN={nn['median']:.3f}",
        flush=True,
    )
    for ho_s, info in yardstick["heldout_human_sanity_check"].items():
        h_st = info["median_to_crowd_H"]
        nn_st = info["nearest_human_H"]
        print(
            f"   Heldout sanity {ho_s}: crowd={h_st['median']:.3f} H [IQR {h_st['q1']:.3f}-{h_st['q3']:.3f}], "
            f"NN={nn_st['median']:.3f} H (n={info['n_tasks']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
