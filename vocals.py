"""Two-take vocal alignment: coarse offset + constrained DTW anchors -> .bwmcp or WAV."""

from __future__ import annotations

import math
from pathlib import Path

from common import (
    PERSISTENT_SAMPLES_DIR,
    WORK_DIR,
    clamp,
    ensure_dir,
    is_temporary_path,
    make_id,
    project_tempo,
    read_json,
    resolve_audio_path,
    resolve_output_path,
    round2,
    round4,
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
    guide_wav: str,
    dub_wav: str,
    max_shift_ms: float = 1500.0,
    anchor_step_sec: float = 0.5,
    bpm: float | None = None,
    beat_offset_sec: float = 0.0,
) -> dict:
    import librosa
    import numpy as np

    guide_path = resolve_audio_path(guide_wav)
    dub_path = resolve_audio_path(dub_wav)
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
    lag = int(round(offset_sec * sr / hop_feat))
    i0 = max(0, -lag)
    i1 = min(ng, nd - lag)
    if i1 - i0 < 8:
        raise ValueError(
            f"Not enough overlapping audio after applying coarse offset {coarse['offsetMs']:.0f} ms; "
            "increase max_shift_ms or check the files."
        )

    # Equal-length overlap after coarse shift; DTW captures the remaining local drift.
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
    g_frame = i0 + wp[:, 0]
    d_frame = i0 + lag + wp[:, 1]
    g_time = g_frame * hop_feat / sr
    d_time = d_frame * hop_feat / sr
    order = np.argsort(g_time)
    g_time = g_time[order]
    d_time = d_time[order]

    # Active-region residual statistics (ignore silence frames).
    rms_frames = librosa.feature.rms(y=yg, frame_length=1024, hop_length=hop_feat)[0]
    rms_db = 20.0 * np.log10(rms_frames + 1e-9)
    active_threshold = float(np.max(rms_db)) - 35.0 if len(rms_db) else -120.0
    g_idx_int = np.clip(g_frame[order], 0, len(rms_db) - 1) if len(rms_db) else None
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
    anchors = _sample_anchors(g_time, d_time, onset_g, anchor_step_sec)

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

    alignment_id = make_id("al", guide_path)
    result = {
        "schemaVersion": 1,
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
        "activeFraction": round2(_active_fraction(yg, sr)),
        "confidence": round4(clamp(coarse["correlation"], 0.0, 1.0)),
        "bpm": round2(float(bpm)),
        "bpmSource": bpm_source,
        "beatOffsetSec": round2(float(beat_offset_sec)),
        "durationBeats": round2(duration_beats),
        "anchorStepSec": anchor_step_sec,
        "anchorCount": len(anchors),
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
        "warpsPreview": result["warps"][:6],
        "cachedArtifact": result["cachedArtifact"],
        "advice": "Call align_vocal_track(..., alignment_id=..., tightness=1.0) for full lock, or tightness 0.5-0.75 for a natural feel. 'bwmcp' mode lets Bitwig render natively with formant preservation.",
    }
    if include_anchors:
        summary["anchors"] = result["anchors"]
        summary["warps"] = result["warps"]
    return summary


def align_vocal_track(
    guide_wav: str,
    dub_wav: str,
    mode: str = "bwmcp",
    output_path: str | None = None,
    tightness: float = 1.0,
    bpm: float | None = None,
    beat_offset_sec: float | None = None,
    max_shift_ms: float = 1500.0,
    anchor_step_sec: float = 0.5,
    alignment_id: str | None = None,
    loop: bool = False,
    preserve_formants: bool = True,
    use_project_tempo: bool = True,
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
    else:
        result = analyze_vocal_offset(
            guide_wav,
            dub_wav,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            bpm=bpm if bpm is not None else live_bpm,
            beat_offset_sec=beat_offset_sec or 0.0,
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
        if output_path:
            out_path = resolve_output_path(output_path)
        else:
            out_path = (
                ensure_dir(WORK_DIR / "alignment" / result["alignmentId"]) / "aligned_dub.bwmcp"
            ).resolve()
    else:
        # WAV imports are referenced by Bitwig via file path: never default into /tmp.
        if output_path:
            out_path = resolve_output_path(output_path)
            if is_temporary_path(out_path):
                raise ValueError(
                    f"mode='wav' writes a WAV referenced by Bitwig; refusing temporary path {out_path}. "
                    f"Choose a persistent path under {PERSISTENT_SAMPLES_DIR} (or omit output_path to use the default)."
                )
        else:
            out_path = (
                ensure_dir(PERSISTENT_SAMPLES_DIR)
                / f"{dub_path.stem}_aligned_{result['alignmentId']}.wav"
            ).resolve()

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
        "warpCount": len(warps),
        "warpsPreview": warps[:6],
        "guide": str(guide_path),
        "dub": str(dub_path),
        "outputFile": str(out_path),
    }
    if mode == "bwmcp" and is_temporary_path(dub_path):
        summary["warning"] = (
            "Dub source WAV is under /tmp; Bitwig references it by path. Copy it into the project before saving."
        )

    if mode == "bwmcp":
        spec = {
            "schemaVersion": 1,
            "type": "audio",
            "name": f"Aligned Dub ({dub_path.stem})",
            "timeSignature": "4/4",
            "samplePath": str(dub_path.resolve()),
            "durationBeats": round2(duration_beats),
            "loopStartBeats": 0.0,
            "loopDurationBeats": round2(duration_beats),
            "loopEnabled": bool(loop),
            "warpMode": "ELASTIQUE",
            "preserveFormants": bool(preserve_formants),
            "warps": warps,
        }
        write_json(out_path, spec)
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
    sf.write(str(out_path), out_audio, sr_file, subtype="FLOAT")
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
