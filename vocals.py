"""Two-take vocal alignment: coarse offset + constrained DTW anchors -> .bwmcp or WAV."""

from __future__ import annotations

import math
from pathlib import Path

from bitwig_core_mcp.paths import atomic_write_json

from common import (
    WORK_DIR,
    clamp,
    ensure_dir,
    is_temporary_path,
    make_id,
    persistent_reference,
    project_tempo,
    read_json,
    resolve_audio_path,
    resolve_output_path,
    round2,
    round4,
    samples_dir,
    write_json,
)


def _load_highpassed(path: Path, sr: int = 22050):
    import librosa
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    y, _ = librosa.load(str(path), sr=sr, mono=True)
    sos = butter(4, 100.0 / (sr / 2.0), btype="highpass", output="sos")
    yh = sosfiltfilt(sos, y).astype(np.float32)
    return yh, sr


def _active_fraction(y, sr: int) -> float:
    import librosa

    if len(y) == 0:
        return 0.0
    intervals = librosa.effects.split(y, top_db=35)
    active = sum(int(end - start) for start, end in intervals)
    return clamp(active / len(y), 0.0, 1.0)


def _vad_intervals(y, sr: int, top_db: float = 35.0) -> list[tuple[float, float]]:
    import librosa

    if len(y) == 0:
        return []
    out: list[tuple[float, float]] = []
    for start, end in librosa.effects.split(y, top_db=top_db):
        a = float(start) / sr
        b = float(end) / sr
        if b > a:
            out.append((a, b))
    return out


def _shared_vad_regions(
    guide_intervals: list[tuple[float, float]],
    dub_intervals: list[tuple[float, float]],
    offset_sec: float,
    guide_dur: float,
    pad_sec: float,
) -> list[tuple[float, float]]:
    """Intersect guide VAD with coarse-shifted dub VAD, then pad/merge phrases."""
    if not guide_intervals or not dub_intervals:
        return []
    raw = []
    for g0, g1 in guide_intervals:
        for d0, d1 in dub_intervals:
            s0 = max(g0, d0 - offset_sec)
            s1 = min(g1, d1 - offset_sec)
            if s1 > s0 + 0.05:
                raw.append((s0, s1))
    if not raw:
        return []
    raw.sort()
    merged = []
    for s0, s1 in raw:
        if merged and s0 <= merged[-1][1] + 0.08:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))
    padded = []
    for s0, s1 in merged:
        a = max(0.0, s0 - pad_sec)
        b = min(guide_dur, s1 + pad_sec)
        if b <= a:
            continue
        if padded and a <= padded[-1][1] + 1e-6:
            padded[-1] = (padded[-1][0], max(padded[-1][1], b))
        else:
            padded.append((a, b))
    return padded


def _dtw_paths_by_region(
    fg,
    fd,
    sr: int,
    hop_feat: int,
    regions: list[tuple[float, float]],
    offset_sec: float,
    dub_dur: float,
    max_local_drift_ms: float,
) -> tuple[list[float] | None, list[float] | None, int]:
    """Run constrained DTW inside each shared VAD phrase only."""
    import librosa
    import numpy as np

    ng = fg.shape[1]
    nd = fd.shape[1]
    g_times = []
    d_times = []
    used_regions = 0
    for g0, g1 in regions:
        if g1 - g0 < 0.1:
            continue
        gf0 = max(0, int(round(g0 * sr / hop_feat)))
        gf1 = min(ng, int(round(g1 * sr / hop_feat)))
        df0 = max(0, int(round((g0 + offset_sec) * sr / hop_feat)))
        df1 = min(nd, int(round((g1 + offset_sec) * sr / hop_feat)))
        if gf1 - gf0 < 4 or df1 - df0 < 4:
            continue
        X = fg[:, gf0:gf1]
        Y = fd[:, df0:df1]
        # Band radius ~ max allowed local drift (seconds) / region length.
        band = (max_local_drift_ms / 1000.0 + 0.1) / max(0.1, g1 - g0)
        band = min(0.5, max(0.005, band))
        try:
            _, wp = librosa.sequence.dtw(
                X=X,
                Y=Y,
                metric="cosine",
                band_rad=band,
                global_constraints=True,
                backtrack=True,
            )
        except Exception:
            continue
        wp = np.asarray(wp)
        if wp.size == 0:
            continue
        gt = (gf0 + wp[:, 0]) * hop_feat / sr
        dt = (df0 + wp[:, 1]) * hop_feat / sr
        order = np.argsort(gt)
        g_times.append(gt[order])
        d_times.append(dt[order])
        used_regions += 1
    if not g_times:
        return None, None, 0
    g_time = np.concatenate(g_times)
    d_time = np.concatenate(d_times)
    order = np.argsort(g_time)
    g_time = g_time[order]
    d_time = d_time[order]
    if len(g_time) > 1:
        keep = np.concatenate(([True], np.diff(g_time) > 1e-9))
        g_time = g_time[keep]
        d_time = d_time[keep]
    return [float(x) for x in g_time], [float(x) for x in d_time], used_regions


def _filter_anchors(
    anchors: list[dict],
    coarse_offset_ms: float,
    anchor_step_sec: float,
    guide_dur: float,
    dub_dur: float,
    max_local_drift_ms: float,
    min_stretch_ratio: float,
    max_stretch_ratio: float,
    min_anchor_spacing_sec: float,
) -> tuple[list[dict], list[dict], dict]:
    """Drop locally divergent anchors and return merged skipped regions."""
    skipped_raw: list[dict] = []
    kept: list[dict] = []
    dropped_drift = 0
    dropped_stretch = 0
    dropped_spacing = 0
    half = max(0.15, float(anchor_step_sec) * 0.5)

    for a in sorted(anchors, key=lambda x: float(x["guideSec"])):
        g = float(a["guideSec"])
        d = float(a["dubSec"])
        local_ms = (d - g) * 1000.0
        if abs(local_ms - coarse_offset_ms) > max_local_drift_ms:
            dropped_drift += 1
            skipped_raw.append(
                {
                    "start_sec": round2(max(0.0, g - half)),
                    "end_sec": round2(min(guide_dur, g + half)),
                    "reason": (
                        f"local drift {local_ms:.0f} ms vs coarse {coarse_offset_ms:.0f} ms "
                        f"exceeds ±{max_local_drift_ms:.0f} ms"
                    ),
                }
            )
            continue
        if kept:
            pg = float(kept[-1]["guideSec"])
            pd = float(kept[-1]["dubSec"])
            if g - pg < min_anchor_spacing_sec:
                dropped_spacing += 1
                continue
            dg = g - pg
            dd = d - pd
            if dg > 1e-6:
                ratio = dd / dg
                if ratio < min_stretch_ratio or ratio > max_stretch_ratio:
                    dropped_stretch += 1
                    skipped_raw.append(
                        {
                            "start_sec": round2(max(0.0, pg)),
                            "end_sec": round2(min(guide_dur, g)),
                            "reason": (
                                f"stretch ratio {ratio:.3f} outside "
                                f"[{min_stretch_ratio:.2f}, {max_stretch_ratio:.2f}]"
                            ),
                        }
                    )
                    continue
        kept.append({"guideSec": round4(g), "dubSec": round4(d)})

    if len(kept) < 2:
        off = coarse_offset_ms / 1000.0
        kept = [
            {"guideSec": 0.0, "dubSec": round4(clamp(off, 0.0, dub_dur))},
            {
                "guideSec": round4(guide_dur),
                "dubSec": round4(clamp(guide_dur + off, 0.0, dub_dur)),
            },
        ]

    # Merge skipped intervals with overlapping/nearby ones.
    skipped_raw.sort(key=lambda r: (r["start_sec"], r["end_sec"]))
    merged: list[dict] = []
    for r in skipped_raw:
        if merged and r["start_sec"] <= merged[-1]["end_sec"] + 0.1:
            merged[-1]["end_sec"] = round2(max(merged[-1]["end_sec"], r["end_sec"]))
            if r["reason"] not in merged[-1]["reason"]:
                merged[-1]["reason"] = merged[-1]["reason"] + "; " + r["reason"]
        else:
            merged.append(dict(r))

    stats = {
        "inputAnchors": len(anchors),
        "keptAnchors": len(kept),
        "droppedByDrift": dropped_drift,
        "droppedByStretch": dropped_stretch,
        "droppedBySpacing": dropped_spacing,
    }
    return kept, merged, stats


def _coarse_offset(env_g, env_d, hop: int, sr: int, max_shift_ms: float) -> dict:
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import correlate, correlation_lags

    # Smooth (~45 ms) so slight syllable timing differences still line up and
    # repetitive phrases don't alias to a negative lag one bar away.
    a = gaussian_filter1d(env_g.astype(float), 4)
    b = gaussian_filter1d(env_d.astype(float), 4)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    norms = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norms <= 1e-9:
        return {"lagFrames": 0, "offsetMs": 0.0, "correlation": 0.0}
    corr = correlate(b, a, mode="full", method="fft")
    lags = correlation_lags(len(b), len(a), mode="full")
    max_lag = max(1, int(max_shift_ms / 1000.0 * sr / hop))
    mask = np.abs(lags) <= max_lag
    corr_m = corr[mask]
    lags_m = lags[mask]
    idx = int(np.argmax(corr_m))
    lag_frames = int(lags_m[idx])
    return {
        "lagFrames": lag_frames,
        "offsetMs": lag_frames * hop * 1000.0 / sr,
        "correlation": clamp(float(corr_m[idx]) / norms, -1.0, 1.0),
    }


def _sample_anchors(g_time, d_time, onset_times, anchor_step_sec: float) -> list[dict]:
    import numpy as np

    if len(g_time) == 0:
        return []
    guide_dur = float(g_time[-1])
    targets = list(np.arange(float(g_time[0]), guide_dur + 1e-9, max(0.05, anchor_step_sec)))
    if not targets or abs(targets[-1] - guide_dur) > 1e-6:
        targets.append(guide_dur)

    onset_times = np.asarray(onset_times, dtype=float) if len(onset_times) else np.array([])
    chosen = []
    used_idx = set()
    for target in targets:
        t_use = float(target)
        if len(onset_times):
            near = onset_times[np.abs(onset_times - target) <= max(0.06, anchor_step_sec * 0.5)]
            if len(near):
                # Prefer the closest onset to the desired grid time.
                t_use = float(near[np.argmin(np.abs(near - target))])
        idx = int(np.argmin(np.abs(g_time - t_use)))
        if abs(float(g_time[idx]) - t_use) > max(0.2, float(anchor_step_sec) * 0.75):
            continue
        if idx in used_idx:
            continue
        used_idx.add(idx)
        chosen.append({"guideSec": round4(float(g_time[idx])), "dubSec": round4(float(d_time[idx]))})

    # Always include exact endpoints.
    endpoints = [
        {"guideSec": round4(float(g_time[0])), "dubSec": round4(float(d_time[0]))},
        {"guideSec": round4(float(g_time[-1])), "dubSec": round4(float(d_time[-1]))},
    ]
    merged = {a["guideSec"]: a for a in chosen}
    for a in endpoints:
        merged.setdefault(a["guideSec"], a)
    anchors = sorted(merged.values(), key=lambda a: a["guideSec"])
    # Deduplicate the same guide time (rounded) keeping first.
    out = []
    for a in anchors:
        if out and abs(a["guideSec"] - out[-1]["guideSec"]) < 1e-4:
            continue
        out.append(a)
    return out


def _build_warps(
    anchors: list[dict],
    guide_duration: float,
    dub_duration: float,
    offset_median_sec: float,
    tightness: float,
    bpm: float,
    beat_offset_sec: float,
) -> tuple[list[dict], float]:
    import numpy as np

    q = clamp(float(tightness), 0.0, 1.0)
    adjusted = []
    for a in anchors:
        g = float(a["guideSec"])
        d = float(a["dubSec"])
        linear = g + offset_median_sec
        d_adj = linear + q * (d - linear)
        adjusted.append((g, clamp(d_adj, 0.0, dub_duration)))
    if not adjusted:
        raise ValueError("No alignment anchors available.")
    adjusted.sort(key=lambda x: x[0])

    # Ensure endpoints span the guide timeline.
    gs = [a[0] for a in adjusted]
    ds = np.array([a[1] for a in adjusted], dtype=float)
    if adjusted[0][0] > 0.0:
        d0 = clamp(0.0 + offset_median_sec, 0.0, dub_duration)
        adjusted.insert(0, (0.0, d0))
        gs = [a[0] for a in adjusted]
        ds = np.array([a[1] for a in adjusted], dtype=float)
    if adjusted[-1][0] < guide_duration - 1e-4:
        extrap = adjusted[-1][1] + (guide_duration - adjusted[-1][0])
        adjusted.append((guide_duration, clamp(extrap, 0.0, dub_duration)))

    gs = np.array([a[0] for a in adjusted], dtype=float)
    ds = np.array([a[1] for a in adjusted], dtype=float)

    def dub_at(t: float) -> float:
        if t <= gs[0]:
            return clamp(ds[0] + (t - gs[0]), 0.0, dub_duration)
        if t >= gs[-1]:
            return clamp(ds[-1] + (t - gs[-1]), 0.0, dub_duration)
        return clamp(float(np.interp(t, gs, ds)), 0.0, dub_duration)

    duration_beats = max(0.25, (guide_duration - beat_offset_sec) * bpm / 60.0)
    raw_warps = [{"beat": 0.0, "sec": dub_at(beat_offset_sec)}]
    for g, d in adjusted:
        if g < beat_offset_sec - 1e-6:
            continue
        beat = (g - beat_offset_sec) * bpm / 60.0
        if beat < 0:
            continue
        if beat > duration_beats + 1e-6:
            break
        raw_warps.append({"beat": beat, "sec": d})

    raw_warps.sort(key=lambda w: w["beat"])
    warps = []
    last_beat = -1.0
    last_sec = -1.0
    for w in raw_warps:
        beat = min(max(0.0, w["beat"]), duration_beats)
        sec = clamp(w["sec"], 0.0, dub_duration)
        sec = max(sec, last_sec)
        if beat <= last_beat + 1e-5:
            # Keep the later (more complete) sec for an identical beat.
            if warps:
                warps[-1]["sec"] = round4(max(warps[-1]["sec"], sec))
                last_sec = warps[-1]["sec"]
            continue
        warps.append({"beat": round4(beat), "sec": round4(sec)})
        last_beat = beat
        last_sec = sec

    if warps and warps[-1]["beat"] < duration_beats - 1e-4:
        end_sec = max(warps[-1]["sec"], dub_at(guide_duration))
        warps.append({"beat": round4(duration_beats), "sec": round4(clamp(end_sec, 0.0, dub_duration))})

    return warps, duration_beats


def analyze_vocal_offset(
    guide_wav: str | None = None,
    dub_wav: str | None = None,
    max_shift_ms: float = 1500.0,
    anchor_step_sec: float = 0.5,
    bpm: float | None = None,
    beat_offset_sec: float = 0.0,
    max_local_drift_ms: float = 350.0,
    min_stretch_ratio: float = 0.75,
    max_stretch_ratio: float = 1.33,
    min_anchor_spacing_sec: float = 0.2,
    vad_pad_sec: float = 0.3,
    vad_top_db: float = 35.0,
    guide_file_ref: str | None = None,
    dub_file_ref: str | None = None,
) -> dict:
    import librosa
    import numpy as np

    if not math.isfinite(float(max_local_drift_ms)) or float(max_local_drift_ms) < 0:
        raise ValueError("max_local_drift_ms must be a finite number >= 0")
    if not (0.0 < float(min_stretch_ratio) < float(max_stretch_ratio)):
        raise ValueError("require 0 < min_stretch_ratio < max_stretch_ratio")
    if not math.isfinite(float(min_anchor_spacing_sec)) or float(min_anchor_spacing_sec) < 0:
        raise ValueError("min_anchor_spacing_sec must be >= 0")
    if not math.isfinite(float(vad_pad_sec)) or float(vad_pad_sec) < 0:
        raise ValueError("vad_pad_sec must be >= 0")
    if not math.isfinite(float(vad_top_db)) or float(vad_top_db) <= 0:
        raise ValueError("vad_top_db must be > 0")

    guide_ref = guide_file_ref or guide_wav
    dub_ref = dub_file_ref or dub_wav
    if not guide_ref or not dub_ref:
        raise ValueError("Provide guide_wav/dub_wav or guide_file_ref/dub_file_ref")
    guide_path = resolve_audio_path(guide_ref)
    dub_path = resolve_audio_path(dub_ref)
    yg, sr = _load_highpassed(guide_path)
    yd, _ = _load_highpassed(dub_path)
    if len(yg) < sr // 4 or len(yd) < sr // 4:
        raise ValueError("Guide and dub files must both be longer than 0.25 s.")

    hop_env = 256
    # Amplitude (syllable) envelope is more robust than onset flux for a global
    # lag on vocals; the fine DTW below uses MFCC/onset detail.
    env_g = librosa.feature.rms(y=yg, frame_length=1024, hop_length=hop_env)[0]
    env_d = librosa.feature.rms(y=yd, frame_length=1024, hop_length=hop_env)[0]
    coarse = _coarse_offset(env_g, env_d, hop_env, sr, max_shift_ms)
    offset_sec = coarse["offsetMs"] / 1000.0

    guide_dur = len(yg) / sr
    dub_dur = len(yd) / sr

    hop_feat = 512
    mf_g = librosa.feature.mfcc(y=yg, sr=sr, n_mfcc=13, n_fft=1024, hop_length=hop_feat)
    mf_d = librosa.feature.mfcc(y=yd, sr=sr, n_mfcc=13, n_fft=1024, hop_length=hop_feat)

    def norm_feat(mf):
        delta = librosa.feature.delta(mf)
        f = np.vstack([mf, delta])
        mean = f.mean(axis=1, keepdims=True)
        std = f.std(axis=1, keepdims=True) + 1e-6
        return (f - mean) / std

    fg = norm_feat(mf_g)
    fd = norm_feat(mf_d)
    ng = fg.shape[1]
    nd = fd.shape[1]

    # Phrase-gate alignment with shared VAD regions; run constrained DTW inside each.
    g_vad = _vad_intervals(yg, sr, float(vad_top_db))
    d_vad = _vad_intervals(yd, sr, float(vad_top_db))
    shared_regions = _shared_vad_regions(
        g_vad, d_vad, offset_sec, guide_dur, float(vad_pad_sec)
    )
    g_time, d_time, used_regions = _dtw_paths_by_region(
        fg,
        fd,
        sr,
        hop_feat,
        shared_regions,
        offset_sec,
        dub_dur,
        float(max_local_drift_ms),
    )
    if g_time is None:
        # Fallback to the legacy full-overlap DTW when VAD regions are unavailable.
        lag = int(round(offset_sec * sr / hop_feat))
        i0 = max(0, -lag)
        i1 = min(ng, nd - lag)
        if i1 - i0 < 8:
            raise ValueError(
                f"Not enough overlapping audio after applying coarse offset {coarse['offsetMs']:.0f} ms; "
                "increase max_shift_ms or check the files."
            )
        X = fg[:, i0:i1]
        Y = fd[:, i0 + lag : i1 + lag]
        D, wp = librosa.sequence.dtw(
            X=X,
            Y=Y,
            metric="cosine",
            band_rad=0.2,
            global_constraints=True,
            backtrack=True,
        )
        wp = np.asarray(wp)
        gt = (i0 + wp[:, 0]) * hop_feat / sr
        dt = (i0 + lag + wp[:, 1]) * hop_feat / sr
        order = np.argsort(gt)
        g_time = gt[order]
        d_time = dt[order]
        used_regions = 1

    g_time = np.asarray(g_time, dtype=float)
    d_time = np.asarray(d_time, dtype=float)
    if len(g_time) == 0:
        raise ValueError("No overlapping voiced audio found for alignment.")

    # Active-region residual statistics (ignore silence frames).
    rms_frames = librosa.feature.rms(y=yg, frame_length=1024, hop_length=hop_feat)[0]
    rms_db = 20.0 * np.log10(rms_frames + 1e-9)
    active_threshold = (
        float(np.max(rms_db)) - float(vad_top_db) if len(rms_db) else -120.0
    )
    g_idx_int = (
        np.clip(np.round(g_time * sr / hop_feat).astype(int), 0, len(rms_db) - 1)
        if len(rms_db)
        else None
    )
    if g_idx_int is not None and len(g_idx_int):
        active_mask = rms_db[g_idx_int] >= active_threshold
    else:
        active_mask = np.zeros(len(g_time), dtype=bool)
    if not np.any(active_mask):
        active_mask = np.ones(len(g_time), dtype=bool)

    residual_sec = d_time - g_time
    active_res = residual_sec[active_mask]
    offset_median_ms = float(np.median(active_res)) * 1000.0
    drift_min_ms = float(np.min(active_res)) * 1000.0
    drift_max_ms = float(np.max(active_res)) * 1000.0
    drift_std_ms = float(np.std(active_res)) * 1000.0

    onset_g = librosa.onset.onset_detect(y=yg, sr=sr, hop_length=hop_feat, units="time", backtrack=False)
    anchors_raw = _sample_anchors(g_time, d_time, onset_g, anchor_step_sec)
    anchors, skipped_regions, filter_stats = _filter_anchors(
        anchors_raw,
        float(coarse["offsetMs"]),
        float(anchor_step_sec),
        guide_dur,
        dub_dur,
        float(max_local_drift_ms),
        float(min_stretch_ratio),
        float(max_stretch_ratio),
        float(min_anchor_spacing_sec),
    )

    if bpm is not None and bpm > 0:
        bpm = float(bpm)
        bpm_source = "argument"
    else:
        live_bpm = project_tempo()
        if live_bpm is not None:
            bpm = float(live_bpm)
            bpm_source = "bitwig_project"
        else:
            tempo_arr = librosa.feature.tempo(y=yg, sr=sr, hop_length=512)
            bpm = float(np.atleast_1d(tempo_arr)[0]) if len(np.atleast_1d(tempo_arr)) else 120.0
            if not (bpm > 0) or not math.isfinite(bpm):
                bpm = 120.0
            bpm_source = "librosa_estimate"

    offset_median_sec = offset_median_ms / 1000.0
    warps, duration_beats = _build_warps(
        anchors,
        guide_dur,
        dub_dur,
        offset_median_sec,
        tightness=1.0,
        bpm=float(bpm),
        beat_offset_sec=float(beat_offset_sec),
    )

    kept_offsets_ms = np.array(
        [(float(a["dubSec"]) - float(a["guideSec"])) * 1000.0 for a in anchors]
    )
    filtered_drift_ms = {
        "min": round2(float(np.min(kept_offsets_ms))),
        "max": round2(float(np.max(kept_offsets_ms))),
        "std": round2(float(np.std(kept_offsets_ms))),
        "range": round2(float(np.max(kept_offsets_ms) - np.min(kept_offsets_ms))),
    } if len(kept_offsets_ms) else {"min": 0.0, "max": 0.0, "std": 0.0, "range": 0.0}

    alignment_id = make_id("al", guide_path)
    result = {
        "schemaVersion": 2,
        "alignmentId": alignment_id,
        "guide": {"file": str(guide_path), "durationSec": round2(guide_dur)},
        "dub": {"file": str(dub_path), "durationSec": round2(dub_dur)},
        "sr": sr,
        "coarse": {
            "offsetMs": round2(coarse["offsetMs"]),
            "correlation": round4(coarse["correlation"]),
            "maxShiftMs": max_shift_ms,
        },
        "offsetMedianMs": round2(offset_median_ms),
        "driftMs": {
            "min": round2(drift_min_ms),
            "max": round2(drift_max_ms),
            "std": round2(drift_std_ms),
            "range": round2(drift_max_ms - drift_min_ms),
        },
        "driftMsAfterFilter": filtered_drift_ms,
        "activeFraction": round2(_active_fraction(yg, sr)),
        "confidence": round4(clamp(coarse["correlation"], 0.0, 1.0)),
        "bpm": round2(float(bpm)),
        "bpmSource": bpm_source,
        "beatOffsetSec": round2(float(beat_offset_sec)),
        "durationBeats": round2(duration_beats),
        "anchorStepSec": anchor_step_sec,
        "anchorCount": len(anchors),
        "anchorCountRaw": len(anchors_raw),
        "anchorFiltering": {
            "useVad": True,
            "vadTopDb": round2(float(vad_top_db)),
            "vadPadSec": round2(float(vad_pad_sec)),
            "sharedVadRegionCount": len(shared_regions),
            "dtwRegionCount": used_regions,
            "maxLocalDriftMs": round2(float(max_local_drift_ms)),
            "minStretchRatio": round2(float(min_stretch_ratio)),
            "maxStretchRatio": round2(float(max_stretch_ratio)),
            "minAnchorSpacingSec": round2(float(min_anchor_spacing_sec)),
            **filter_stats,
        },
        "skipped_divergent_regions": skipped_regions,
        "anchors": anchors,
        "warps": warps,
        "cachedArtifact": "",
    }
    out_path = ensure_dir(WORK_DIR / "alignment") / f"{alignment_id}.json"
    result["cachedArtifact"] = str(out_path)
    write_json(out_path, result)
    return result


def _summary_from_result(result: dict, include_anchors: bool = False) -> dict:
    summary = {
        "alignmentId": result["alignmentId"],
        "guide": result["guide"],
        "dub": result["dub"],
        "coarseOffsetMs": result["coarse"]["offsetMs"],
        "offsetMedianMs": result["offsetMedianMs"],
        "semantics": "Positive offset = dub arrives later than guide; aligning shifts dub earlier by this amount.",
        "driftMs": result["driftMs"],
        "correlation": result["coarse"]["correlation"],
        "confidence": result["confidence"],
        "activeFraction": result["activeFraction"],
        "bpm": result["bpm"],
        "bpmSource": result.get("bpmSource"),
        "beatOffsetSec": result["beatOffsetSec"],
        "durationBeats": result["durationBeats"],
        "anchorCount": result["anchorCount"],
        "anchorCountRaw": result.get("anchorCountRaw"),
        "anchorFiltering": result.get("anchorFiltering"),
        "skipped_divergent_regions": result.get("skipped_divergent_regions", []),
        "driftMsAfterFilter": result.get("driftMsAfterFilter"),
        "warpsPreview": result["warps"][:6],
        "cachedArtifact": result["cachedArtifact"],
        "advice": "Call align_vocal_track(..., alignment_id=..., tightness=1.0) for full lock, or tightness 0.5-0.75 for a natural feel. 'bwmcp' mode lets Bitwig render natively with formant preservation.",
    }
    if include_anchors:
        summary["anchors"] = result["anchors"]
        summary["warps"] = result["warps"]
    return summary


def align_vocal_track(
    guide_wav: str | None = None,
    dub_wav: str | None = None,
    mode: str = "bwmcp",
    output_path: str | None = None,
    tightness: float = 1.0,
    bpm: float | None = None,
    beat_offset_sec: float | None = None,
    max_shift_ms: float = 1500.0,
    anchor_step_sec: float = 0.5,
    max_local_drift_ms: float = 350.0,
    min_stretch_ratio: float = 0.75,
    max_stretch_ratio: float = 1.33,
    min_anchor_spacing_sec: float = 0.2,
    vad_pad_sec: float = 0.3,
    alignment_id: str | None = None,
    loop: bool = False,
    preserve_formants: bool = True,
    use_project_tempo: bool = True,
    overwrite: bool = False,
    guide_file_ref: str | None = None,
    dub_file_ref: str | None = None,
) -> dict:
    import numpy as np

    if mode not in ("bwmcp", "wav"):
        raise ValueError("mode must be 'bwmcp' or 'wav'")

    # Bitwig maps .bwmcp warp markers as (beat, sec) against the LIVE project tempo.
    # Fetch it from GET /v1/session by default so a 140 BPM project is not mapped at
    # an estimated/120 BPM grid.
    live_bpm = project_tempo() if (mode == "bwmcp" and use_project_tempo) else None

    if alignment_id:
        if "/" in alignment_id or ".." in alignment_id:
            raise ValueError("Invalid alignment_id")
        art = WORK_DIR / "alignment" / f"{alignment_id}.json"
        if not art.is_file():
            raise FileNotFoundError(f"Alignment '{alignment_id}' not found at {art}")
        result = read_json(art)
        if result.get("schemaVersion", 1) < 2:
            raw_anchors = result.get("anchors", [])
            kept, skipped, stats = _filter_anchors(
                raw_anchors,
                float((result.get("coarse") or {}).get("offsetMs", 0.0)),
                float(result.get("anchorStepSec", anchor_step_sec)),
                float(result["guide"]["durationSec"]),
                float(result["dub"]["durationSec"]),
                float(max_local_drift_ms),
                float(min_stretch_ratio),
                float(max_stretch_ratio),
                float(min_anchor_spacing_sec),
            )
            result["schemaVersion"] = 2
            result["anchorCountRaw"] = len(raw_anchors)
            result["anchors"] = kept
            result["anchorCount"] = len(kept)
            result["anchorFiltering"] = {
                "useVad": False,
                "migratedFromSchemaVersion": 1,
                "maxLocalDriftMs": round2(float(max_local_drift_ms)),
                "minStretchRatio": round2(float(min_stretch_ratio)),
                "maxStretchRatio": round2(float(max_stretch_ratio)),
                "minAnchorSpacingSec": round2(float(min_anchor_spacing_sec)),
                **stats,
            }
            result["skipped_divergent_regions"] = skipped
            write_json(art, result)
    else:
        result = analyze_vocal_offset(
            guide_file_ref=guide_file_ref or guide_wav,
            dub_file_ref=dub_file_ref or dub_wav,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            bpm=bpm if bpm is not None else live_bpm,
            beat_offset_sec=beat_offset_sec or 0.0,
            max_local_drift_ms=max_local_drift_ms,
            min_stretch_ratio=min_stretch_ratio,
            max_stretch_ratio=max_stretch_ratio,
            min_anchor_spacing_sec=min_anchor_spacing_sec,
            vad_pad_sec=vad_pad_sec,
        )

    if live_bpm is not None:
        use_bpm = float(live_bpm)
        tempo_source = "bitwig_project"
    elif bpm is not None and bpm > 0:
        use_bpm = float(bpm)
        tempo_source = "argument"
    elif result.get("bpm"):
        use_bpm = float(result["bpm"])
        tempo_source = result.get("bpmSource", "cached")
    else:
        use_bpm = 120.0
        tempo_source = "fallback_120"
    use_beat_offset = float(
        beat_offset_sec if beat_offset_sec is not None else result["beatOffsetSec"]
    )
    guide_dur = float(result["guide"]["durationSec"])
    dub_dur = float(result["dub"]["durationSec"])
    offset_median_sec = float(result["offsetMedianMs"]) / 1000.0
    q = clamp(float(tightness), 0.0, 1.0)

    warps, duration_beats = _build_warps(
        result["anchors"],
        guide_dur,
        dub_dur,
        offset_median_sec,
        tightness=q,
        bpm=use_bpm,
        beat_offset_sec=use_beat_offset,
    )

    dub_path = Path(result["dub"]["file"])
    guide_path = Path(result["guide"]["file"])
    if mode == "bwmcp":
        # Bitwig references samplePath directly. Emit an absolute realpath that is
        # persistent (never /tmp, because tmpfs contents vanish across reboots).
        sample_ref = persistent_reference(dub_path)
        if output_path:
            out_path = resolve_output_path(output_path, persistent=False)
        else:
            out_path = (
                ensure_dir(WORK_DIR / "alignment" / result["alignmentId"]) / "aligned_dub.bwmcp"
            ).resolve()
    else:
        # WAV imports are referenced by Bitwig via file path: never default into /tmp.
        persistent = samples_dir()
        if output_path:
            out_path = resolve_output_path(output_path, persistent=True)
        else:
            out_path = (
                ensure_dir(persistent)
                / f"{dub_path.stem}_aligned_{result['alignmentId']}.wav"
            ).resolve()
            if is_temporary_path(out_path):
                raise ValueError(
                    f"mode='wav' writes a WAV referenced by Bitwig; refusing temporary path {out_path}. "
                    f"Choose a persistent path under {persistent}."
                )

    summary = {
        "alignmentId": result["alignmentId"],
        "mode": mode,
        "tightness": round2(q),
        "bpm": round2(use_bpm),
        "tempoSource": tempo_source,
        "beatOffsetSec": round2(use_beat_offset),
        "durationBeats": round2(duration_beats),
        "offsetMedianMs": result["offsetMedianMs"],
        "driftMs": result["driftMs"],
        "driftMsAfterFilter": result.get("driftMsAfterFilter"),
        "anchorCount": result.get("anchorCount"),
        "anchorCountRaw": result.get("anchorCountRaw"),
        "anchorFiltering": result.get("anchorFiltering"),
        "skipped_divergent_regions": result.get("skipped_divergent_regions", []),
        "warpCount": len(warps),
        "warpsPreview": warps[:6],
        "guide": str(guide_path),
        "dub": str(dub_path),
        "outputFile": str(out_path),
    }
    if mode == "bwmcp":
        spec = {
            "schemaVersion": 1,
            "type": "audio",
            "name": f"Aligned Dub ({dub_path.stem})",
            "timeSignature": "4/4",
            "samplePath": str(sample_ref),
            "durationBeats": round2(duration_beats),
            "loopStartBeats": 0.0,
            "loopDurationBeats": round2(duration_beats),
            "loopEnabled": bool(loop),
            "warpMode": "ELASTIQUE",
            "preserveFormants": bool(preserve_formants),
            "warps": warps,
        }
        atomic_write_json(out_path, spec, overwrite=bool(overwrite))
        summary.update(
            {
                "outputFile": str(out_path),
                "next": "Import with a Bitwig MCP server (for example drum-mcp): import_clip(trackName='Audio 2', slot=N, path=outputFile). Bitwig renders the warps natively with Elastique + formant preservation.",
            }
        )
        return summary

    # WAV mode: time-varying WSOLA with pytsmod (pitch preserved, not formant-preserving).
    import soundfile as sf
    import pytsmod

    audio, sr_file = sf.read(str(dub_path), dtype="float32", always_2d=True)
    audio = audio.T  # (channels, samples)
    n_samples = audio.shape[1]
    if n_samples < 2:
        raise ValueError("Dub audio has no samples.")

    # Build adjusted (guideSec -> dubSec) anchors with endpoints 0..guide duration.
    adjusted = []
    for a in result["anchors"]:
        g = float(a["guideSec"])
        d = float(a["dubSec"])
        linear = g + offset_median_sec
        d_adj = linear + q * (d - linear)
        adjusted.append((g, clamp(d_adj, 0.0, dub_dur)))
    adjusted.sort(key=lambda x: x[0])
    if not adjusted:
        raise ValueError("No alignment anchors available.")
    gs = [a[0] for a in adjusted]
    ds = [a[1] for a in adjusted]
    if gs[0] > 0:
        gs.insert(0, 0.0)
        ds.insert(0, clamp(offset_median_sec, 0.0, dub_dur))
    if gs[-1] < guide_dur:
        gs.append(guide_dur)
        ds.append(clamp(ds[-1] + (guide_dur - gs[-2]), 0.0, dub_dur))

    # Evaluate adjusted mapping at output grid times (guide timeline).
    out_times = [0.0] + [g for g in gs if 0.0 < g < guide_dur] + [guide_dur]
    out_times = sorted(set(round(t, 6) for t in out_times))
    in_secs = [float(np.interp(t, np.array(gs), np.array(ds))) for t in out_times]

    in_samples = [clamp(int(round(s * sr_file)), 0, n_samples - 1) for s in in_secs]
    out_samples = [max(0, int(round(t * sr_file))) for t in out_times]

    # pytsmod requires strictly increasing input & output sample anchors.
    a_in = []
    a_out = []
    for i_s, o_s in zip(in_samples, out_samples):
        if not a_in:
            a_in.append(i_s)
            a_out.append(o_s)
            continue
        if i_s <= a_in[-1]:
            i_s = a_in[-1] + 1
        if o_s <= a_out[-1]:
            o_s = a_out[-1] + 1
        if i_s >= n_samples:
            break
        a_in.append(i_s)
        a_out.append(o_s)
    if len(a_in) < 2:
        raise ValueError("Not enough valid WSOLA anchor points.")
    anchors2 = np.vstack([np.array(a_in, dtype=float), np.array(a_out, dtype=float)])

    win_size = 2048 if sr_file >= 32000 else 1024
    stretched = pytsmod.wsola(
        audio,
        anchors2,
        win_type="hann",
        win_size=win_size,
        syn_hop_size=win_size // 2,
        tolerance=win_size // 2,
    )
    stretched = np.asarray(stretched, dtype=np.float32)
    out_audio = stretched.T  # back to (samples, channels)
    if out_audio.ndim == 1:
        out_audio = out_audio[:, None]
    if out_path.exists() and not overwrite:
        raise ValueError(
            f"Output file already exists: {out_path}. Pass overwrite=true to replace it."
        )
    tmp_out = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
    try:
        sf.write(str(tmp_out), out_audio, sr_file, subtype="FLOAT")
        tmp_out.replace(out_path)
    except BaseException:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    summary.update(
        {
            "outputFile": str(out_path),
            "persistentOutput": True,
            "sampleRate": int(sr_file),
            "outputDurationSec": round2(out_audio.shape[0] / sr_file),
            "method": "pytsmod WSOLA (pitch-preserving time-varying stretch; not formant-preserving). Prefer mode='bwmcp' for native Bitwig Elastique + formants.",
            "note": "Bitwig stores a file reference to this WAV; it is intentionally written outside /tmp.",
        }
    )
    return summary
