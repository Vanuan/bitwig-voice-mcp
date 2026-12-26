"""Vocal comp split-point suggestions: silences, word/syllable endings, consonants.

Heuristic analysis of a vocal take (audio file or fileId handle) that returns
candidate split points with optional mapping from source seconds to project
beats. The beat mapping can use a Bitwig event warp list (``warps`` from
``inspect_comp_regions`` / ``inspect_audio_events``) or a plain BPM conversion.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path

from common import (
    bridge_request,
    project_tempo,
    resolve_audio_path,
    round2,
    round4,
    slice_audio,
)


def _as_original_warps(warps: list[dict] | None) -> list[tuple[float, float]]:
    """Normalize warp dicts to sorted (seconds, beat) pairs."""
    if not warps:
        return []
    pairs: list[tuple[float, float]] = []
    for i, item in enumerate(warps):
        if not isinstance(item, dict):
            raise ValueError(f"warps[{i}] must be an object with beat and seconds")
        beat = item.get("beat")
        sec = item.get("seconds", item.get("sec"))
        if isinstance(beat, bool) or not isinstance(beat, (int, float)):
            raise ValueError(f"warps[{i}].beat must be a number")
        if isinstance(sec, bool) or not isinstance(sec, (int, float)):
            raise ValueError(f"warps[{i}].seconds must be a number")
        beat_f = float(beat)
        sec_f = float(sec)
        if not math.isfinite(beat_f) or not math.isfinite(sec_f):
            raise ValueError(f"warps[{i}] must have finite beat/seconds")
        pairs.append((sec_f, beat_f))
    pairs.sort(key=lambda p: p[0])
    dedup: list[tuple[float, float]] = []
    for sec, beat in pairs:
        if dedup and abs(sec - dedup[-1][0]) < 1e-9:
            continue
        dedup.append((sec, beat))
    return dedup


def _make_sec_to_beat(
    warps: list[dict] | None,
    bpm: float | None,
    beat_offset_sec: float,
    beat_offset: float,
    bpm_source: str | None = None,
):
    """Return (sec_to_beat, mapping_info). Uses warps first, else BPM."""
    pairs = _as_original_warps(warps)
    if len(pairs) >= 2:
        secs = [p[0] for p in pairs]
        beats = [p[1] for p in pairs]

        def sec_to_beat(sec: float) -> float:
            if sec <= secs[0]:
                if len(secs) >= 2 and secs[1] != secs[0]:
                    return beats[0] + (sec - secs[0]) * (beats[1] - beats[0]) / (secs[1] - secs[0])
                return beats[0]
            if sec >= secs[-1]:
                if len(secs) >= 2 and secs[-1] != secs[-2]:
                    return beats[-1] + (sec - secs[-1]) * (beats[-1] - beats[-2]) / (secs[-1] - secs[-2])
                return beats[-1]
            hi = bisect.bisect_right(secs, sec)
            lo = hi - 1
            span = secs[hi] - secs[lo]
            if span <= 1e-12:
                return beats[lo]
            frac = (sec - secs[lo]) / span
            return beats[lo] + frac * (beats[hi] - beats[lo])

        info = {
            "source": "warps",
            "warpPoints": len(pairs),
            "secondsRange": [round4(secs[0]), round4(secs[-1])],
            "beatRange": [round4(min(beats)), round4(max(beats))],
        }
        return sec_to_beat, info

    if bpm is None:
        bpm = 120.0
        bpm_source = bpm_source or "default_120"
    bpm_f = float(bpm)
    if not math.isfinite(bpm_f) or bpm_f <= 0:
        raise ValueError("bpm must be a finite number > 0")
    if isinstance(beat_offset_sec, bool) or not math.isfinite(float(beat_offset_sec)):
        raise ValueError("beat_offset_sec must be finite")
    if isinstance(beat_offset, bool) or not math.isfinite(float(beat_offset)):
        raise ValueError("beat_offset must be finite")

    def sec_to_beat(sec: float) -> float:
        return float(beat_offset) + (float(sec) - float(beat_offset_sec)) * bpm_f / 60.0

    info = {
        "source": bpm_source or "bpm_argument",
        "bpm": round2(bpm_f),
        "beatOffsetSec": round4(float(beat_offset_sec)),
        "beatOffset": round4(float(beat_offset)),
    }
    return sec_to_beat, info


def _runs(mask):
    """Yield (start, end, value) runs for a 1-D boolean array."""
    import numpy as np

    out = []
    n = int(len(mask))
    if n == 0:
        return out
    start = 0
    value = bool(mask[0])
    for i in range(1, n + 1):
        if i == n or bool(mask[i]) != value:
            out.append((start, i, value))
            if i < n:
                start = i
                value = bool(mask[i])
    return out


def _round_candidate(c, beat_fn, clip_start_beat):
    out = {
        "timeSec": round4(c["timeSec"]),
        "type": c["type"],
        "confidence": round( max(0.0, min(1.0, float(c["confidence"]))), 3),
        "reason": c.get("reason", ""),
    }
    beat = beat_fn(c["timeSec"])
    out["beat"] = round4(beat)
    if clip_start_beat is not None:
        out["localBeat"] = round4(beat - float(clip_start_beat))
    for key in (
        "gapStartSec",
        "gapEndSec",
        "gapDurationSec",
        "depthDb",
        "dipDb",
        "onsetSec",
        "dipDurationSec",
        "onsetStrength",
        "highBandRatio",
        "spacingFromPrevOnsetSec",
        "edge",
    ):
        if key in c and c[key] is not None:
            value = c[key]
            if isinstance(value, bool):
                out[key] = value
            elif isinstance(value, (int, float)):
                out[key] = round4(float(value)) if key.endswith(("Sec", "Db")) else round(
                    float(value), 3
                )
            else:
                out[key] = value
    return out


def suggest_comp_split_points(
    wav_path: str | None = None,
    file_ref: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    bpm: float | None = None,
    beat_offset_sec: float = 0.0,
    beat_offset: float = 0.0,
    warps: list[dict] | None = None,
    clip_start_beat: float | None = None,
    vad_top_db: float = 35.0,
    min_silence_sec: float = 0.10,
    min_dip_db: float = 3.0,
    min_split_spacing_sec: float = 0.06,
    max_candidates: int = 60,
    include_phrases: bool = True,
) -> dict:
    """Suggest natural comp split points for a vocal take.

    Returns silence gaps, word/syllable ending valleys, consonant-boundary
    valleys and a time-sorted candidate list. When ``warps`` (a list of
    ``{"beat", "seconds"}`` points from a Bitwig event) is supplied, seconds are
    mapped through it; otherwise ``bpm`` (or the live project tempo) is used.
    ``clip_start_beat`` adds ``localBeat = beat - clip_start_beat`` for
    ``comp_split(local_beats=...)``.
    """
    import librosa
    import numpy as np
    from scipy.ndimage import binary_closing, gaussian_filter1d
    from scipy.signal import butter, find_peaks, sosfiltfilt

    if isinstance(vad_top_db, bool) or not math.isfinite(float(vad_top_db)) or float(vad_top_db) <= 0:
        raise ValueError("vad_top_db must be a finite number > 0")
    if (
        isinstance(min_silence_sec, bool)
        or not math.isfinite(float(min_silence_sec))
        or float(min_silence_sec) < 0
    ):
        raise ValueError("min_silence_sec must be a finite number >= 0")
    if isinstance(min_dip_db, bool) or not math.isfinite(float(min_dip_db)) or float(min_dip_db) < 0:
        raise ValueError("min_dip_db must be a finite number >= 0")
    if (
        isinstance(min_split_spacing_sec, bool)
        or not math.isfinite(float(min_split_spacing_sec))
        or float(min_split_spacing_sec) < 0
    ):
        raise ValueError("min_split_spacing_sec must be a finite number >= 0")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be an integer >= 1")
    if clip_start_beat is not None and (
        isinstance(clip_start_beat, bool) or not math.isfinite(float(clip_start_beat))
    ):
        raise ValueError("clip_start_beat must be finite")

    ref = file_ref or wav_path
    if not ref:
        raise ValueError("Provide wav_path or file_ref")
    path = resolve_audio_path(ref)
    effective_path, slice_start, slice_end = slice_audio(path, start_sec, end_sec)

    sr = 22050
    y, _ = librosa.load(str(effective_path), sr=sr, mono=True)
    total_duration = float(len(y)) / sr
    if len(y) < int(0.25 * sr):
        raise ValueError("Audio must be longer than 0.25 s")

    # Gentle high-pass to remove rumble; keep the vocal body intact.
    if len(y) > 32:
        sos = butter(4, 70.0 / (sr / 2.0), btype="highpass", output="sos")
        yh = sosfiltfilt(sos, y).astype(np.float32)
    else:
        yh = y.astype(np.float32)

    frame_length = 1024
    hop = max(1, int(round(sr * 0.010)))  # 10 ms
    rms = librosa.feature.rms(
        y=yh, frame_length=frame_length, hop_length=hop, center=True
    )[0]
    rms_db = 20.0 * np.log10(rms + 1e-9)
    n_frames = len(rms_db)
    frame_sec = hop / sr
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

    def t_at(idx: int) -> float:
        idx = max(0, min(n_frames - 1, int(idx)))
        return slice_start + float(times[idx])

    peak_db = float(np.percentile(rms_db, 99.5))
    threshold_db = peak_db - float(vad_top_db)
    active_raw = rms_db >= threshold_db
    min_gap_frames = max(1, int(round(float(min_silence_sec) / frame_sec)))
    # Close tiny inactive gaps (they are not usable silences).
    active = binary_closing(active_raw, structure=np.ones(min_gap_frames, dtype=bool))
    if not np.any(active):
        raise ValueError(
            "No active vocal audio found above the VAD threshold; lower vad_top_db "
            "or check the input file"
        )

    active_level_db = float(np.median(rms_db[active]))

    # Spectral bands for consonant / high-frequency classification.
    n_fft = 1024
    spec = np.abs(librosa.stft(yh, n_fft=n_fft, hop_length=hop, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power = spec * spec
    high_mask = (freqs >= 2500.0) & (freqs <= 9500.0)
    voice_mask = (freqs >= 80.0) & (freqs <= 1200.0)
    high_e = power[high_mask].sum(axis=0) if np.any(high_mask) else np.zeros(power.shape[1])
    voice_e = power[voice_mask].sum(axis=0) if np.any(voice_mask) else np.zeros(power.shape[1])
    high_ratio = high_e / (high_e + voice_e + 1e-12)
    spec_frames = min(n_frames, len(high_ratio))
    if spec_frames < n_frames:
        high_ratio = np.pad(high_ratio, (0, n_frames - spec_frames), mode="edge")
    else:
        high_ratio = high_ratio[:n_frames]
    high_avg = float(np.median(high_ratio[active])) if np.any(active) else 0.0

    onset_env = librosa.onset.onset_strength(
        y=yh, sr=sr, hop_length=hop, n_fft=n_fft
    )
    if len(onset_env) < n_frames:
        onset_env = np.pad(onset_env, (0, n_frames - len(onset_env)), mode="constant")
    else:
        onset_env = onset_env[:n_frames]
    onset_norm = onset_env / (float(np.percentile(onset_env, 95)) + 1e-9)
    onset_norm = np.clip(onset_norm, 0.0, 3.0)
    try:
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop,
            backtrack=True,
            units="frames",
        )
    except Exception:
        onset_frames = np.array([], dtype=int)
    onset_times = [t_at(int(f)) for f in onset_frames]

    candidates: list[dict] = []
    silences: list[dict] = []
    phrases: list[dict] = []

    # Active phrases + silence gaps (masked runs).
    runs = _runs(active)
    for start, end, is_active in runs:
        if is_active:
            if end > start:
                phrases.append(
                    {
                        "startSec": t_at(start),
                        "endSec": t_at(end - 1) + frame_sec,
                        "durationSec": (end - start) * frame_sec,
                    }
                )
            continue
        gap_duration = (end - start) * frame_sec
        if gap_duration < float(min_silence_sec) or end <= start:
            continue
        edge = start == 0 or end == n_frames
        best_idx = start + int(np.argmin(rms_db[start:end]))
        min_db = float(rms_db[best_idx])
        depth = max(0.0, active_level_db - min_db)
        gap_start = t_at(start)
        gap_end = t_at(end - 1) + frame_sec
        conf = 0.62 + 0.24 * min(gap_duration / 0.35, 1.0) + 0.14 * min(depth / 20.0, 1.0)
        if edge:
            conf *= 0.5
        sil = {
            "gapStartSec": gap_start,
            "gapEndSec": gap_end,
            "durationSec": gap_duration,
            "midpointSec": slice_start + float(times[min(n_frames - 1, (start + end) // 2)]),
            "bestSplitSec": t_at(best_idx),
            "depthDb": depth,
            "edge": edge,
        }
        silences.append(sil)
        candidates.append(
            {
                "timeSec": sil["bestSplitSec"],
                "type": "silence",
                "confidence": conf,
                "reason": (
                    f"{'edge ' if edge else ''}silent gap {round2(gap_duration * 1000)} ms, "
                    f"drop {round2(depth)} dB"
                ),
                "gapStartSec": gap_start,
                "gapEndSec": gap_end,
                "gapDurationSec": gap_duration,
                "depthDb": depth,
                "edge": edge,
            }
        )

    # Onset-before valleys: word / syllable endings and consonant boundaries.
    prev_onset = None
    onset_valley_times: list[float] = []
    for o_local in onset_times:
        o_abs = slice_start + float(o_local)
        if o_abs < 0.03 or o_abs > slice_start + total_duration - 0.03:
            prev_onset = o_abs
            continue
        o_idx = int(round((o_abs - slice_start) / frame_sec))
        o_idx = max(0, min(n_frames - 1, o_idx))
        # Valley just before the onset (look back up to 220 ms, strictly before onset).
        back_frames = max(1, int(round(0.22 / frame_sec)))
        start_idx = max(0, o_idx - back_frames)
        end_idx = min(n_frames, o_idx)
        if end_idx <= start_idx:
            prev_onset = o_abs
            continue
        valley_idx = start_idx + int(np.argmin(rms_db[start_idx:end_idx]))
        # Ignore valleys that are in a masked silence (already reported).
        if not bool(active[valley_idx]):
            prev_onset = o_abs
            continue
        ref_span = max(2, int(round(0.25 / frame_sec)))
        ref_slice = rms_db[
            max(0, valley_idx - ref_span) : min(n_frames, valley_idx + ref_span + 1)
        ]
        ref_db = float(np.percentile(ref_slice, 80)) if len(ref_slice) else active_level_db
        dip_db = max(0.0, ref_db - float(rms_db[valley_idx]))
        if dip_db < float(min_dip_db):
            prev_onset = o_abs
            continue
        valley_abs = t_at(valley_idx)
        # Avoid duplicate valley times from adjacent onsets.
        if onset_valley_times and abs(valley_abs - onset_valley_times[-1]) < 0.03:
            prev_onset = o_abs
            continue
        onset_valley_times.append(valley_abs)
        spacing = None if prev_onset is None else max(0.0, o_abs - prev_onset)
        # High-band energy around the onset (consonant indicator).
        h0 = max(0, o_idx - int(round(0.02 / frame_sec)))
        h1 = min(n_frames, o_idx + int(round(0.06 / frame_sec)) + 1)
        hr = float(np.mean(high_ratio[h0:h1])) if h1 > h0 else 0.0
        hr_valley = float(high_ratio[valley_idx])
        onset_strength = float(onset_norm[max(0, min(n_frames - 1, o_idx))])
        is_consonant = (
            hr >= max(0.25, high_avg * 2.0)
            and hr >= hr_valley + 0.05
        )
        if is_consonant:
            ctype = "consonant_boundary"
        elif spacing is not None and spacing < 0.30:
            ctype = "syllable_ending"
        else:
            ctype = "word_ending"
        conf = (
            0.38
            + 0.30 * min(dip_db / 12.0, 1.0)
            + 0.18 * min(onset_strength, 1.0)
            + (0.08 if is_consonant else 0.0)
        )
        candidates.append(
            {
                "timeSec": valley_abs,
                "type": ctype,
                "confidence": conf,
                "reason": (
                    f"energy dip {round2(dip_db)} dB before onset "
                    f"(high-band {round2(hr * 100)}%, dip-to-onset {round2((o_abs - valley_abs) * 1000)} ms)"
                ),
                "onsetSec": o_abs,
                "dipDb": dip_db,
                "dipDurationSec": max(0.0, o_abs - valley_abs),
                "onsetStrength": onset_strength,
                "highBandRatio": hr,
                "spacingFromPrevOnsetSec": spacing,
            }
        )
        prev_onset = o_abs

    # Additional RMS dips inside voiced regions (syllable/word endings without
    # a strong detected onset).
    smooth_db = gaussian_filter1d(rms_db.astype(float), sigma=1.5)
    min_peak_distance = max(1, int(round(float(min_split_spacing_sec) / frame_sec)))
    dip_indices, _props = find_peaks(
        -smooth_db, prominence=float(min_dip_db), distance=min_peak_distance
    )
    for idx in dip_indices:
        idx = int(idx)
        if idx <= 1 or idx >= n_frames - 2:
            continue
        if not bool(active[idx]):
            continue
        t_abs = t_at(idx)
        if any(abs(t_abs - c["timeSec"]) < 0.05 for c in candidates):
            continue
        # Dip relative to nearby envelope peaks.
        half = max(2, int(round(0.18 / frame_sec)))
        seg = smooth_db[max(0, idx - half) : min(n_frames, idx + half + 1)]
        dip_db = max(0.0, float(np.percentile(seg, 85)) - float(smooth_db[idx]))
        if dip_db < float(min_dip_db):
            continue
        prev_onset_spacing = None
        for o in onset_times:
            if o <= t_abs:
                prev_onset_spacing = t_abs - o
            else:
                break
        ctype = "syllable_ending" if (
            prev_onset_spacing is not None and prev_onset_spacing < 0.32
        ) else "word_ending"
        conf = 0.34 + 0.30 * min(dip_db / 12.0, 1.0)
        candidates.append(
            {
                "timeSec": t_abs,
                "type": ctype,
                "confidence": conf,
                "reason": f"local RMS dip {round2(dip_db)} dB",
                "dipDb": dip_db,
            }
        )

    # Deduplicate close candidates (keep best confidence / prefer silence).
    priority = {
        "silence": 0.12,
        "consonant_boundary": 0.04,
        "word_ending": 0.03,
        "syllable_ending": 0.02,
    }
    candidates.sort(key=lambda c: (c["timeSec"], -(c["confidence"] + priority.get(c["type"], 0.0))))
    kept: list[dict] = []
    for cand in candidates:
        if not kept:
            kept.append(cand)
            continue
        prev = kept[-1]
        if abs(cand["timeSec"] - prev["timeSec"]) <= float(min_split_spacing_sec):
            cand_score = cand["confidence"] + priority.get(cand["type"], 0.0)
            prev_score = prev["confidence"] + priority.get(prev["type"], 0.0)
            if cand_score > prev_score:
                kept[-1] = cand
            continue
        kept.append(cand)

    # Drop points too close to the slice edges.
    kept = [
        c for c in kept
        if 0.02 < c["timeSec"] < slice_start + total_duration - 0.02
    ]
    # Limit by confidence while keeping silence candidates favored, then restore time order.
    if len(kept) > max_candidates:
        ranked = sorted(
            kept,
            key=lambda c: -(c["confidence"] + priority.get(c["type"], 0.0)),
        )[:max_candidates]
        kept = sorted(ranked, key=lambda c: c["timeSec"])

    warp_pairs = _as_original_warps(warps)
    effective_bpm = bpm
    bpm_source = "bpm_argument" if bpm is not None else None
    if bpm is None and len(warp_pairs) < 2:
        live = project_tempo()
        if live is not None and live > 0 and math.isfinite(live):
            effective_bpm = float(live)
            bpm_source = "bitwig_project"
        else:
            try:
                tempo_arr = librosa.feature.tempo(y=yh, sr=sr)
                est = float(np.atleast_1d(tempo_arr)[0]) if len(np.atleast_1d(tempo_arr)) else 0.0
                if est > 0 and math.isfinite(est):
                    effective_bpm = est
                    bpm_source = "librosa_estimate"
            except Exception:
                pass
    sec_to_beat, mapping_info = _make_sec_to_beat(
        warps,
        effective_bpm,
        float(beat_offset_sec),
        float(beat_offset),
        bpm_source=bpm_source,
    )
    if clip_start_beat is not None:
        mapping_info["clipStartBeat"] = round4(float(clip_start_beat))
    mapping_info["frames"] = n_frames
    mapping_info["hopSec"] = round4(frame_sec)

    out_candidates = [_round_candidate(c, sec_to_beat, clip_start_beat) for c in kept]
    recommended = [c for c in out_candidates if not c.get("edge")]
    out_phrases = []
    if include_phrases:
        for p in phrases:
            row = {
                "startSec": round4(p["startSec"]),
                "endSec": round4(p["endSec"]),
                "durationSec": round4(p["durationSec"]),
                "startBeat": round4(sec_to_beat(p["startSec"])),
                "endBeat": round4(sec_to_beat(p["endSec"])),
            }
            if clip_start_beat is not None:
                row["startLocalBeat"] = round4(row["startBeat"] - float(clip_start_beat))
                row["endLocalBeat"] = round4(row["endBeat"] - float(clip_start_beat))
            out_phrases.append(row)
    out_silences = []
    for sil in silences:
        row = {
            "gapStartSec": round4(sil["gapStartSec"]),
            "gapEndSec": round4(sil["gapEndSec"]),
            "durationSec": round4(sil["durationSec"]),
            "midpointSec": round4(sil["midpointSec"]),
            "bestSplitSec": round4(sil["bestSplitSec"]),
            "depthDb": round4(sil["depthDb"]),
            "edge": bool(sil["edge"]),
            "startBeat": round4(sec_to_beat(sil["gapStartSec"])),
            "endBeat": round4(sec_to_beat(sil["gapEndSec"])),
            "bestSplitBeat": round4(sec_to_beat(sil["bestSplitSec"])),
        }
        if clip_start_beat is not None:
            row["bestSplitLocalBeat"] = round4(
                row["bestSplitBeat"] - float(clip_start_beat)
            )
        out_silences.append(row)

    recommended_beats = [c["beat"] for c in recommended]
    recommended_local = (
        [c["localBeat"] for c in recommended if "localBeat" in c]
        if clip_start_beat is not None
        else []
    )
    result = {
        "ok": True,
        "file": str(path),
        "analysisFile": str(effective_path),
        "durationSec": round2(total_duration),
        "slice": {
            "startSec": round4(slice_start),
            "endSec": round4(slice_end),
            "originalDurationSec": round2(float(slice_end - slice_start)),
        },
        "sr": sr,
        "mapping": mapping_info,
        "thresholds": {
            "vadTopDb": float(vad_top_db),
            "peakDb": round2(peak_db),
            "thresholdDb": round2(threshold_db),
            "minSilenceSec": float(min_silence_sec),
            "minDipDb": float(min_dip_db),
            "minSplitSpacingSec": float(min_split_spacing_sec),
        },
        "phraseCount": len(out_phrases),
        "silenceCount": len(out_silences),
        "silences": out_silences,
        "candidateCount": len(out_candidates),
        "candidates": out_candidates,
        "recommendedSplitCount": len(recommended),
        "recommendedSplits": recommended,
        "recommendedBeats": recommended_beats,
        "recommendedLocalBeats": recommended_local,
    }
    if include_phrases:
        result["phrases"] = out_phrases
    return result

def suggest_take_comp_splits(
    track_name: str | None = None,
    track_index: int | None = None,
    clip_index: int | None = None,
    arranger_selected: bool = False,
    take: str | None = None,
    take_index: int | None = None,
    take_list_index: int | None = None,
    region_index: int | None = None,
    event_index: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    bpm: float | None = None,
    beat_offset_sec: float = 0.0,
    beat_offset: float = 0.0,
    clip_start_beat: float | None = None,
    warps: list[dict] | None = None,
    vad_top_db: float = 35.0,
    min_silence_sec: float = 0.10,
    min_dip_db: float = 3.0,
    min_split_spacing_sec: float = 0.06,
    max_candidates: int = 60,
    include_phrases: bool = True,
) -> dict:
    """Bitwig-aware wrapper: inspect a take's event + warp map, then suggest splits.

    Resolves the clip via the bridge's comp-regions endpoint, picks a take by
    name/index/list index or the take currently used by ``region_index``, and
    uses its event ``sourceFilePath`` and ``warps`` for beat mapping. Returns
    the split-point analysis plus the selected take/event metadata; the
    ``recommendedLocalBeats`` are ready for ``comp_split(local_beats=...)``.
    """
    query: dict = {}
    if arranger_selected:
        if clip_index is not None:
            raise ValueError("arranger_selected cannot be combined with clip_index")
        query["arranger"] = "true"
    else:
        if clip_index is None:
            raise ValueError("clip_index or arranger_selected=True is required")
        query["clipIndex"] = int(clip_index)
        if track_index is not None:
            query["trackIndex"] = int(track_index)
        elif track_name is not None:
            query["trackName"] = track_name
        else:
            raise ValueError("track_name or track_index is required with clip_index")
    res = bridge_request(
        "GET",
        "/v1/5.2/arranger/clip/comp/regions",
        query={**query, "includeEvents": "true"},
        timeout=60,
    )
    takes = res.get("takes") or []
    regions = res.get("regions") or []
    want_name, want_index, want_list = take, take_index, take_list_index
    if want_name is None and want_index is None and want_list is None:
        if region_index is not None:
            if (
                isinstance(region_index, bool)
                or not isinstance(region_index, int)
                or region_index < 0
                or region_index >= len(regions)
            ):
                raise ValueError(
                    f"region_index must be 0..{max(0, len(regions) - 1)} for this clip"
                )
            reg = regions[region_index]
            want_name = reg.get("takeName")
            want_index = reg.get("takeIndex")
        elif len(takes) == 1:
            pass
        else:
            raise ValueError(
                "Provide take, take_index, take_list_index, or region_index to select a take"
            )
    matches = []
    for row in takes:
        if want_name is not None and row.get("name") != want_name:
            continue
        if want_index is not None and row.get("index") != want_index:
            continue
        if want_list is not None and row.get("listIndex") != want_list:
            continue
        matches.append(row)
    if not matches:
        raise ValueError(
            f"No take matches take={want_name!r}, take_index={want_index}, "
            f"take_list_index={want_list}; available: "
            + ", ".join(
                f"{t.get('name')}(index={t.get('index')},listIndex={t.get('listIndex')})"
                for t in takes
            )
        )
    if len(matches) > 1:
        raise ValueError(
            "Ambiguous take selector: matched "
            + ", ".join(
                f"{t.get('name')}(index={t.get('index')},listIndex={t.get('listIndex')})"
                for t in matches
            )
        )
    take_row = matches[0]
    events = take_row.get("events") or []
    if not events:
        raise ValueError(f"Take '{take_row.get('name')}' has no readable source events")
    if event_index is not None:
        if (
            isinstance(event_index, bool)
            or not isinstance(event_index, int)
            or event_index < 0
            or event_index >= len(events)
        ):
            raise ValueError(
                f"event_index must be 0..{max(0, len(events) - 1)} for take "
                f"'{take_row.get('name')}'"
            )
        event_row = events[event_index]
    else:
        event_row = next(
            (e for e in events if e.get("sourceFilePath")), events[0]
        )
        event_index = events.index(event_row)
    source = event_row.get("sourceFilePath")
    if not source:
        raise ValueError(
            f"Take '{take_row.get('name')}' event {event_index} has no sourceFilePath"
        )
    effective_warps = warps
    if effective_warps is None:
        event_warps = event_row.get("warps")
        if isinstance(event_warps, list) and len(event_warps) >= 2:
            effective_warps = event_warps
    effective_clip_start = (
        res.get("clipStartBeat") if clip_start_beat is None else clip_start_beat
    )
    result = suggest_comp_split_points(
        wav_path=source,
        start_sec=start_sec,
        end_sec=end_sec,
        bpm=bpm,
        beat_offset_sec=beat_offset_sec,
        beat_offset=beat_offset,
        warps=effective_warps,
        clip_start_beat=effective_clip_start,
        vad_top_db=vad_top_db,
        min_silence_sec=min_silence_sec,
        min_dip_db=min_dip_db,
        min_split_spacing_sec=min_split_spacing_sec,
        max_candidates=max_candidates,
        include_phrases=include_phrases,
    )
    result["bitwigTake"] = {
        "takeName": take_row.get("name"),
        "takeIndex": take_row.get("index"),
        "takeListIndex": take_row.get("listIndex"),
        "contentIndex": take_row.get("contentIndex"),
        "eventIndex": event_index,
        "sampleName": event_row.get("sampleName"),
        "sourceFilePath": source,
        "takeStartBeat": take_row.get("startBeat"),
        "takeLengthBeats": take_row.get("lengthBeats"),
        "clipStartBeat": res.get("clipStartBeat"),
        "clipEndBeat": res.get("clipEndBeat"),
    }
    result["compRegions"] = [
        {
            "takeName": r.get("takeName"),
            "takeIndex": r.get("takeIndex"),
            "startBeat": r.get("startBeat"),
            "endBeat": r.get("endBeat"),
            "offsetBeat": r.get("offsetBeat"),
            "gain": r.get("gain"),
        }
        for r in regions
    ]
    return result

