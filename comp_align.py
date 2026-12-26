"""Measure comp takes against a reference performance and suggest alignment offsets.

Bitwig-aware workflow helper for comping: reads the target clip's takes/regions via
the bridge (``GET /v1/5.2/arranger/clip/comp/regions``), maps each take's source
window for the clip (or a comp region) to source seconds with its event warp map,
maps a reference Arrangement clip (or WAV section) to the same timeline beats, and
measures the timing lag with the same VAD-gated envelope + MFCC DTW analysis used
by ``analyze_vocal_offset``. Returns per-take and per-region lag, confidence and
drift plus the absolute comp-region ``offset`` in beats needed to align the take.
It can also derive shared (reference-based) natural split points so every take
can be cut at the same semantic boundaries.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

from common import (
    bridge_request,
    bridge_track,
    project_tempo,
    resolve_audio_path,
    resolve_audio_source,
    round2,
    round4,
    slice_audio,
)
from splits import suggest_comp_split_points
from vocals import analyze_vocal_offset


def _warp_pairs(event: dict) -> list[tuple[float, float]]:
    """Return sorted (beat, seconds) pairs for an event's warp map."""
    warps = event.get("warps")
    pairs: list[tuple[float, float]] = []
    if isinstance(warps, list):
        for item in warps:
            if not isinstance(item, dict):
                continue
            beat = item.get("beat")
            sec = item.get("seconds", item.get("sec"))
            if isinstance(beat, bool) or not isinstance(beat, (int, float)):
                continue
            if isinstance(sec, bool) or not isinstance(sec, (int, float)):
                continue
            b, s = float(beat), float(sec)
            if math.isfinite(b) and math.isfinite(s):
                pairs.append((b, s))
    if len(pairs) >= 2:
        pairs.sort(key=lambda p: p[0])
        dedup: list[tuple[float, float]] = []
        for b, s in pairs:
            if dedup and abs(b - dedup[-1][0]) < 1e-9:
                continue
            dedup.append((b, s))
        if len(dedup) >= 2:
            return dedup
    # Fallback: two endpoints from the event content timing.
    cs = event.get("contentStartBeat")
    ce = event.get("contentEndBeat")
    ss = event.get("startSeconds")
    es = event.get("endSeconds")
    if all(isinstance(v, (int, float)) for v in (cs, ce, ss, es)):
        return [(float(cs), float(ss)), (float(ce), float(es))]
    return []


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        if len(xs) >= 2 and xs[1] != xs[0]:
            return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        return ys[0]
    if x >= xs[-1]:
        if len(xs) >= 2 and xs[-1] != xs[-2]:
            return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    span = xs[hi] - xs[lo]
    if span <= 1e-12:
        return ys[lo]
    return ys[lo] + (x - xs[lo]) * (ys[hi] - ys[lo]) / span


def _warp_beat_to_sec(event: dict, beat: float) -> float:
    pairs = _warp_pairs(event)
    if len(pairs) < 2:
        raise ValueError("event has no usable warp map")
    beats = [p[0] for p in pairs]
    secs = [p[1] for p in pairs]
    return _interp(beat, beats, secs)


def _warp_sec_to_beat(event: dict, sec: float) -> float:
    pairs = _warp_pairs(event)
    if len(pairs) < 2:
        raise ValueError("event has no usable warp map")
    secs = [p[1] for p in pairs]
    beats = [p[0] for p in pairs]
    return _interp(sec, secs, beats)


def _take_content_range(
    take_row: dict, event: dict, local_start: float, local_end: float
):
    """Map a clip-local beat span to effective local beats and take source beats.

    Bitwig places a take at ``take.startBeat`` (in Arrangement/content beats) and
    applies ``khoBeat`` as a leading trim; a comp region's natural (Offset=0)
    mapping is ``contentBeat = localBeat + startBeat - khoBeat``. Positive
    comp-region Offset plays earlier source content (delays the take), i.e.
    ``contentBeat = localBeat + startBeat - khoBeat - offset``.

    Returns ``(eff_local_start, eff_local_end, source_beat_start, source_beat_end)``
    clipped to the take event's source content, or None when empty.
    """
    start_beat = float(take_row.get("startBeat", 0.0) or 0.0)
    kho = float(take_row.get("khoBeat", 0.0) or 0.0)
    ev_cs = float(event.get("contentStartBeat", 0.0) or 0.0)
    ev_ce = event.get("contentEndBeat")
    if not isinstance(ev_ce, (int, float)):
        ev_ce = event.get("lengthBeats")
    if not isinstance(ev_ce, (int, float)):
        ev_ce = float("inf")
    raw_s = float(local_start) + start_beat - kho
    raw_e = float(local_end) + start_beat - kho
    s_clip = max(ev_cs, raw_s)
    e_clip = min(float(ev_ce), raw_e)
    if e_clip <= s_clip + 1e-6:
        return None
    eff_local_s = float(local_start) + (s_clip - raw_s)
    eff_local_e = float(local_end) - (raw_e - e_clip)
    if eff_local_e <= eff_local_s + 1e-6:
        return None
    return eff_local_s, eff_local_e, s_clip, e_clip


def _take_sec_at_source_beat(event: dict, source_beat: float) -> float:
    return _warp_beat_to_sec(event, float(source_beat))


def _event_global_to_sec(event: dict, global_beat: float) -> float:
    """Map an Arrangement global beat through an audio event's content/warps."""
    start = float(event.get("startBeat", 0.0) or 0.0)
    content_start = float(event.get("contentStartBeat", 0.0) or 0.0)
    source_beat = content_start + (global_beat - start)
    return _warp_beat_to_sec(event, source_beat)


def _reference_event_warps(event: dict) -> list[dict]:
    """Transform an event's warp map so seconds map to global Arrangement beats."""
    start = float(event.get("startBeat", 0.0) or 0.0)
    content_start = float(event.get("contentStartBeat", 0.0) or 0.0)
    pairs = _warp_pairs(event)
    out = []
    for beat, sec in pairs:
        out.append({"beat": start + (beat - content_start), "seconds": sec})
    return out


def _select_reference_event(events: list[dict], global_start: float, global_end: float):
    best = None
    best_index = -1
    best_overlap = 0.0
    for i, event in enumerate(events):
        if not event.get("sourceFilePath"):
            continue
        es = event.get("startBeat")
        ee = event.get("endBeat")
        if not isinstance(es, (int, float)) or not isinstance(ee, (int, float)):
            continue
        overlap = max(0.0, min(float(ee), global_end) - max(float(es), global_start))
        if overlap > best_overlap:
            best = event
            best_index = i
            best_overlap = overlap
    if best is None:
        raise ValueError(
            "no reference audio event overlaps the target clip beat range "
            f"[{round4(global_start)}, {round4(global_end)}]"
        )
    requested = max(1e-9, global_end - global_start)
    coverage = best_overlap / requested
    return best, best_index, coverage


def _envelope_lag_sec(guide_path: Path, dub_path: Path, max_shift_ms: float) -> float:
    """Fallback coarse lag (seconds, positive = dub later) via RMS-envelope correlation."""
    import librosa
    import numpy as np
    from scipy.signal import correlate

    sr = 22050
    hop = 256
    yg, _ = librosa.load(str(guide_path), sr=sr, mono=True)
    yd, _ = librosa.load(str(dub_path), sr=sr, mono=True)
    eg = librosa.feature.rms(y=yg, frame_length=1024, hop_length=hop)[0]
    ed = librosa.feature.rms(y=yd, frame_length=1024, hop_length=hop)[0]
    n = min(len(eg), len(ed))
    if n < 4:
        return 0.0
    g = eg[:n].astype(np.float64)
    d = ed[:n].astype(np.float64)
    g -= g.mean()
    d -= d.mean()
    corr = correlate(d, g, mode="full", method="fft")
    lags = np.arange(-n + 1, n)
    max_lag = int(max(0.0, max_shift_ms) / 1000.0 * sr / hop)
    mask = (lags >= -max_lag) & (lags <= max_lag)
    if not np.any(mask):
        return 0.0
    c = corr[mask]
    l = lags[mask]
    k = int(np.argmax(c))
    denom = math.sqrt(float(np.sum(g * g) * np.sum(d * d))) or 1.0
    # correlate(d, g) peaks at k = dub_later_hops; only trust a clear peak
    if float(c[k]) / denom < 0.12:
        return 0.0
    return float(l[k]) * (hop / sr)


def _segment_rms_db(path: Path, start_sec: float, end_sec: float, sr: int = 22050) -> float:
    import librosa
    import numpy as np

    dur = max(0.0, float(end_sec) - float(start_sec))
    if dur <= 0.0:
        return -120.0
    y, _ = librosa.load(str(path), sr=sr, mono=True, offset=float(start_sec), duration=dur)
    if len(y) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    return 20.0 * math.log10(rms + 1e-9)


def _level_hints(ref_db: float, take_db: float) -> dict:
    delta = take_db - ref_db
    gain_db = -delta
    # Desired rendered linear amplitude change to match the reference.
    gain_linear = 10.0 ** (gain_db / 20.0)
    # Bitwig comp-region "gain" is the cube-root-linear amplitude domain (0..2):
    # rendered linear amplitude = gain^3, and UI dB = 60*log10(gain).
    region_gain = max(0.0, min(2.0, gain_linear ** (1.0 / 3.0)))
    return {
        "refRmsDb": round2(ref_db),
        "takeRmsDb": round2(take_db),
        "levelDeltaDb": round2(delta),
        "suggestedGainDb": round2(gain_db),
        "suggestedGainLinear": round4(gain_linear),
        "suggestedRegionGain": round4(region_gain),
    }


def _rms_env_db(path: Path, sr: int = 22050, hop: int = 256):
    import librosa
    import numpy as np

    y, _ = librosa.load(str(path), sr=sr, mono=True)
    env = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    return 20.0 * np.log10(env + 1e-9), float(sr) / float(hop)


def _filter_active_anchors(
    anchors: list[dict], ref_path: Path, take_path: Path, margin_db: float = 25.0
) -> list[dict]:
    """Keep anchors where both slices are actually sounding near the anchor."""
    if not anchors:
        return []
    try:
        er, fr = _rms_env_db(ref_path)
        et, _ = _rms_env_db(take_path)
    except Exception:
        return list(anchors)
    if len(er) == 0 or len(et) == 0:
        return list(anchors)
    peak_r = float(er.max())
    peak_t = float(et.max())
    kept: list[dict] = []
    for anc in anchors:
        g = anc.get("guideSec")
        d = anc.get("dubSec")
        if not isinstance(g, (int, float)) or not isinstance(d, (int, float)):
            continue
        i = int(round(float(g) * fr))
        j = int(round(float(d) * fr))
        gr = float(er[max(0, i - 2): min(len(er), i + 3)].max())
        dr = float(et[max(0, j - 2): min(len(et), j + 3)].max())
        if gr >= peak_r - margin_db and dr >= peak_t - margin_db:
            kept.append(anc)
    return kept


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(ordered[n // 2])
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _measure_window(
    ref_path: Path,
    take_path: Path,
    ref_sec: tuple[float, float],
    take_sec: tuple[float, float],
    *,
    bpm: float,
    max_shift_ms: float,
    anchor_step_sec: float,
    max_local_drift_ms: float,
    min_stretch_ratio: float,
    max_stretch_ratio: float,
    vad_pad_sec: float,
    vad_top_db: float,
    include_anchors: bool,
) -> dict:
    ref_slice, _, _ = slice_audio(ref_path, ref_sec[0], ref_sec[1])
    take_slice, _, _ = slice_audio(take_path, take_sec[0], take_sec[1])
    level = _level_hints(
        _segment_rms_db(ref_path, ref_sec[0], ref_sec[1]),
        _segment_rms_db(take_path, take_sec[0], take_sec[1]),
    )
    try:
        res = analyze_vocal_offset(
            guide_wav=str(ref_slice),
            dub_wav=str(take_slice),
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            bpm=bpm,
            max_local_drift_ms=max_local_drift_ms,
            min_stretch_ratio=min_stretch_ratio,
            max_stretch_ratio=max_stretch_ratio,
            vad_pad_sec=vad_pad_sec,
            vad_top_db=vad_top_db,
        )
        anchors = res.get("anchors") or []
        active = _filter_active_anchors(anchors, ref_slice, take_slice)
        if len(active) >= 2:
            residuals = [
                float(a["dubSec"]) - float(a["guideSec"]) for a in active
            ]
            offset_ms = _median(residuals) * 1000.0
            drift = {
                "min": round2(min(residuals) * 1000.0),
                "max": round2(max(residuals) * 1000.0),
                "std": round2(float(statistics.pstdev(residuals)) * 1000.0),
                "range": round2((max(residuals) - min(residuals)) * 1000.0),
            }
            anchor_count = len(active)
            used_anchors = active
            anchor_source = "activity_filtered"
        else:
            offset_ms = float(res.get("offsetMedianMs", 0.0))
            drift = res.get("driftMs")
            anchor_count = int(res.get("anchorCount", 0))
            used_anchors = anchors
            anchor_source = "dtw_raw"
        out = {
            "offsetMs": round2(offset_ms),
            "offsetSec": round4(offset_ms / 1000.0),
            "confidence": round(float(res.get("confidence", 0.0)), 3),
            "coarseCorrelation": round(float((res.get("coarse") or {}).get("correlation", 0.0)), 3),
            "anchorCount": anchor_count,
            "anchorSource": anchor_source,
            "driftMs": drift,
            "driftMsAfterFilter": res.get("driftMsAfterFilter"),
            "vadTopDb": vad_top_db,
            "method": "dtw",
            **level,
        }
        if include_anchors:
            out["anchors"] = used_anchors
        return out
    except Exception:
        lag = _envelope_lag_sec(ref_slice, take_slice, max_shift_ms)
        return {
            "offsetMs": round2(lag * 1000.0),
            "offsetSec": round4(lag),
            "confidence": 0.0,
            "anchorCount": 0,
            "driftMs": None,
            "method": "envelope_fallback",
            **level,
        }


def measure_comp_takes(
    track_name: str | None = None,
    track_index: int | None = None,
    clip_index: int | None = None,
    arranger_selected: bool = False,
    reference_track_name: str | None = None,
    reference_track_index: int | None = None,
    reference_clip_index: int | None = None,
    reference_event_index: int | None = None,
    reference_wav: str | None = None,
    reference_file_ref: str | None = None,
    reference_start_sec: float | None = None,
    bpm: float | None = None,
    take: str | None = None,
    max_shift_ms: float = 2000.0,
    anchor_step_sec: float = 0.5,
    max_local_drift_ms: float = 400.0,
    min_stretch_ratio: float = 0.7,
    max_stretch_ratio: float = 1.4,
    vad_pad_sec: float = 0.2,
    vad_top_db: float = 25.0,
    include_regions: bool = True,
    include_splits: bool = True,
    include_anchors: bool = False,
    split_options: dict | None = None,
) -> dict:
    """Measure comp takes/regions against a reference clip or WAV.

    Target: ``track_name``/``track_index`` + ``clip_index`` or
    ``arranger_selected=True``. Reference: an Arrangement clip via
    ``reference_track_index``/``reference_track_name`` + ``reference_clip_index``
    (optionally ``reference_event_index``), or a WAV via ``reference_wav`` /
    ``reference_file_ref`` (with optional ``reference_start_sec``).

    Returns per-take measurements (``offsetMs`` positive = take content is late
    relative to the reference; ``suggestedOffsetBeats`` is the absolute comp-region
    ``offset`` to set), per-region measurements with ``offsetDeltaBeats`` relative
    to the region's current offset, and (with ``include_splits``) shared natural
    split points derived from the reference audio mapped to clip-local beats.
    """
    # --- resolve target comp clip ---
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
    state = bridge_request(
        "GET",
        "/v1/5.2/arranger/clip/comp/regions",
        query={**query, "includeEvents": "true"},
        timeout=60,
    )
    takes = state.get("takes") or []
    regions = state.get("regions") or []
    if not takes:
        raise ValueError("target clip has no takes (not a comping/take-lane clip?)")
    clip_start = float(state.get("clipStartBeat"))
    clip_length = float(state.get("lengthBeats"))
    clip_end = clip_start + clip_length

    if take is not None:
        takes = [t for t in takes if t.get("name") == take]
        if not takes:
            raise ValueError(f"take {take!r} not found in target clip")

    # --- resolve reference window + source ---
    ref_kind = None
    ref_source_path: Path
    ref_source_ref: str
    ref_window_sec: tuple[float, float]
    ref_warps_global: list[dict] | None = None
    ref_event_index: int | None = None
    ref_coverage = 1.0
    if reference_wav or reference_file_ref:
        ref_kind = "wav"
        ref_source_path, ref_source_ref = resolve_audio_source(
            reference_file_ref or reference_wav
        )
        if bpm is None:
            bpm = project_tempo()
        if bpm is None:
            # infer from the first take event tempo
            ev0 = (takes[0].get("events") or [{}])[0]
            bpm = float(ev0.get("tempo") or 120.0)
        bpm = float(bpm)
        dur_sec = clip_length * 60.0 / bpm
        start_sec = float(reference_start_sec or 0.0)
        ref_window_sec = (start_sec, start_sec + dur_sec)
        ref_warps_global = [
            {"beat": clip_start, "seconds": ref_window_sec[0]},
            {"beat": clip_end, "seconds": ref_window_sec[1]},
        ]
    else:
        if reference_clip_index is None:
            raise ValueError(
                "Provide reference_clip_index (+ reference_track_index/name) or "
                "reference_wav/reference_file_ref"
            )
        ref_kind = "clip"
        ref_track_index = reference_track_index
        if ref_track_index is None:
            if reference_track_name is None:
                raise ValueError(
                    "reference_track_index or reference_track_name is required with "
                    "reference_clip_index"
                )
            ref_track = bridge_track({"track_name": reference_track_name})
            ref_track_index = int(ref_track["index"])
        events_res = bridge_request(
            "GET",
            "/v1/5.2/clip/audio-events",
            query={"trackIndex": int(ref_track_index), "clipIndex": int(reference_clip_index)},
            timeout=30,
        )
        ref_events = events_res.get("before") or []
        if not ref_events:
            raise ValueError("reference Arrangement clip has no audio events")
        if reference_event_index is not None:
            if reference_event_index < 0 or reference_event_index >= len(ref_events):
                raise ValueError(
                    f"reference_event_index must be 0..{len(ref_events) - 1}"
                )
            ref_event = ref_events[reference_event_index]
            overlap = max(
                0.0,
                min(float(ref_event.get("endBeat", 0.0)), clip_end)
                - max(float(ref_event.get("startBeat", 0.0)), clip_start),
            )
            coverage = overlap / max(1e-9, clip_length)
            ref_event_index = reference_event_index
        else:
            ref_event, ref_event_index, coverage = _select_reference_event(
                ref_events, clip_start, clip_end
            )
        src = ref_event.get("sourceFilePath")
        if not src:
            raise ValueError("selected reference event has no sourceFilePath")
        ref_source_path, ref_source_ref = resolve_audio_source(src)
        t_start = _event_global_to_sec(ref_event, clip_start)
        t_end = _event_global_to_sec(ref_event, clip_end)
        if not (t_end > t_start):
            raise ValueError(
                "could not map the target clip beat range through the reference "
                "event warp map (non-positive source duration)"
            )
        ref_window_sec = (t_start, t_end)
        ref_warps_global = _reference_event_warps(ref_event)
        ref_coverage = coverage
        if bpm is None:
            bpm = float(ref_event.get("tempo") or 0.0) or None
    if bpm is None:
        bpm = project_tempo()
    if bpm is None:
        bpm = float(((takes[0].get("events") or [{}])[0]).get("tempo") or 120.0)
    bpm = float(bpm)

    # --- per-take (unique source/event) full-clip measurements ---
    measurement_cache: dict[tuple, dict | None] = {}

    def measure_take_event(take_row: dict, event: dict, local_start: float, local_end: float):
        source = event.get("sourceFilePath")
        if not source:
            return None
        mapped = _take_content_range(take_row, event, local_start, local_end)
        if mapped is None:
            return None
        eff_local_s, eff_local_e, src_beat_s, src_beat_e = mapped
        take_start_sec = _take_sec_at_source_beat(event, src_beat_s)
        take_end_sec = _take_sec_at_source_beat(event, src_beat_e)
        if not (take_end_sec > take_start_sec + 0.05):
            return None
        # Reference source window for the same clip-local beats (mapped through
        # the reference event's Arrangement-beat -> source-seconds warps).
        ref_start_local = _ref_sec_for_local(ref_warps_global, clip_start + eff_local_s)
        ref_end_local = _ref_sec_for_local(ref_warps_global, clip_start + eff_local_e)
        ref_sub = (ref_start_local, ref_end_local)
        if not (ref_sub[1] > ref_sub[0] + 0.05):
            return None
        key = (
            source,
            round(take_start_sec, 4),
            round(take_end_sec, 4),
            round(ref_sub[0], 4),
            round(ref_sub[1], 4),
        )
        if key in measurement_cache:
            return measurement_cache[key]
        try:
            m = _measure_window(
                ref_source_path,
                resolve_audio_source(source)[0],
                ref_sub,
                (take_start_sec, take_end_sec),
                bpm=bpm,
                max_shift_ms=max_shift_ms,
                anchor_step_sec=anchor_step_sec,
                max_local_drift_ms=max_local_drift_ms,
                min_stretch_ratio=min_stretch_ratio,
                max_stretch_ratio=max_stretch_ratio,
                vad_pad_sec=vad_pad_sec,
                vad_top_db=vad_top_db,
                include_anchors=True,
            )
        except Exception as exc:  # keep going per take
            m = {"error": f"{type(exc).__name__}: {exc}"}
        if "error" not in m:
            offset_sec = float(m["offsetSec"])
            # Positive offsetMs = take arrives late in the compared slices.
            # Positive Bitwig comp Offset delays the take content, so the
            # aligning offset is the negative of the lag in beats.
            lag_beats = offset_sec * bpm / 60.0
            m["suggestedOffsetBeats"] = round4(-lag_beats)
            m["lagBeats"] = round4(lag_beats)
            m["windowTakeSec"] = [round4(take_start_sec), round4(take_end_sec)]
            m["windowRefSec"] = [round4(ref_sub[0]), round4(ref_sub[1])]
            m["effectiveLocalBeats"] = [round4(eff_local_s), round4(eff_local_e)]
        measurement_cache[key] = m
        return m

    whole_by_take: dict[str, dict | None] = {}
    take_rows = []
    for row in takes:
        events = row.get("events") or []
        event = next((e for e in events if e.get("sourceFilePath")), events[0] if events else None)
        if event is None:
            take_rows.append({
                "takeName": row.get("name"),
                "takeIndex": row.get("index"),
                "takeListIndex": row.get("listIndex"),
                "error": "take has no readable source event",
            })
            continue
        m = measure_take_event(row, event, 0.0, clip_length)
        whole_by_take[row.get("name")] = m
        out_m = dict(m) if isinstance(m, dict) else m
        if isinstance(out_m, dict) and not include_anchors:
            out_m.pop("anchors", None)
        take_rows.append({
            "takeName": row.get("name"),
            "takeIndex": row.get("index"),
            "takeListIndex": row.get("listIndex"),
            "contentIndex": row.get("contentIndex"),
            "takeStartBeat": row.get("startBeat"),
            "takeLengthBeats": row.get("lengthBeats"),
            "khoBeat": row.get("khoBeat"),
            "sampleName": event.get("sampleName"),
            "sourceFilePath": event.get("sourceFilePath"),
            "measurement": out_m,
        })

    # --- per-region measurements ---
    region_rows = []
    if include_regions:
        for i, region in enumerate(regions):
            take_name = region.get("takeName")
            row = next((r for r in takes if r.get("name") == take_name), None)
            if row is None:
                region_rows.append({
                    "regionIndex": i,
                    "startBeat": region.get("startBeat"),
                    "endBeat": region.get("endBeat"),
                    "takeName": take_name,
                    "error": "take not found",
                })
                continue
            events = row.get("events") or []
            event = next((e for e in events if e.get("sourceFilePath")), events[0] if events else None)
            if event is None:
                region_rows.append({
                    "regionIndex": i,
                    "startBeat": region.get("startBeat"),
                    "endBeat": region.get("endBeat"),
                    "takeName": take_name,
                    "error": "take has no readable source event",
                })
                continue
            local_start = float(region.get("startBeat", 0.0))
            local_end = float(region.get("endBeat", clip_length))
            whole = whole_by_take.get(take_name)
            fallback = False
            m = None
            if isinstance(whole, dict) and "suggestedOffsetBeats" in whole:
                mapped = _take_content_range(row, event, local_start, local_end)
                anchors = whole.get("anchors") or []
                if mapped is not None and anchors:
                    eff_s, eff_e, src_beat_s, src_beat_e = mapped
                    ref_a = _ref_sec_for_local(ref_warps_global, clip_start + eff_s)
                    ref_b = _ref_sec_for_local(ref_warps_global, clip_start + eff_e)
                    whole_ref0 = float((whole.get("windowRefSec") or [ref_a])[0])
                    a = ref_a - whole_ref0
                    b = ref_b - whole_ref0
                    subset = [
                        anc for anc in anchors
                        if isinstance(anc.get("guideSec"), (int, float))
                        and isinstance(anc.get("dubSec"), (int, float))
                        and a - 1e-6 <= float(anc["guideSec"]) <= b + 1e-6
                    ]
                    if subset:
                        residuals = [
                            float(anc["dubSec"]) - float(anc["guideSec"])
                            for anc in subset
                        ]
                        med = float(sorted(residuals)[len(residuals) // 2]) if len(residuals) % 2 == 1 else 0.5 * (
                            sorted(residuals)[len(residuals) // 2 - 1]
                            + sorted(residuals)[len(residuals) // 2]
                        )
                        lag_beats = med * bpm / 60.0
                        take_a_sec = _take_sec_at_source_beat(event, src_beat_s)
                        take_b_sec = _take_sec_at_source_beat(event, src_beat_e)
                        level = _level_hints(
                            _segment_rms_db(ref_source_path, ref_a, ref_b),
                            _segment_rms_db(resolve_audio_source(event.get("sourceFilePath"))[0], take_a_sec, take_b_sec),
                        )
                        m = {
                            "offsetMs": round2(med * 1000.0),
                            "offsetSec": round4(med),
                            "lagBeats": round4(lag_beats),
                            "suggestedOffsetBeats": round4(-lag_beats),
                            "confidence": whole.get("confidence"),
                            "anchorCount": len(subset),
                            "driftMs": {
                                "min": round2(min(residuals) * 1000.0),
                                "max": round2(max(residuals) * 1000.0),
                                "std": round2(float(statistics.pstdev(residuals)) * 1000.0),
                                "range": round2((max(residuals) - min(residuals)) * 1000.0),
                            },
                            "method": "dtw_anchors_region_window",
                            "wholeClipOffsetMs": whole.get("offsetMs"),
                            "wholeClipSuggestedOffsetBeats": whole.get("suggestedOffsetBeats"),
                            "windowRefSec": [round4(ref_a), round4(ref_b)],
                            "windowTakeSec": [round4(take_a_sec), round4(take_b_sec)],
                            **level,
                        }
                if m is None:
                    m = dict(whole)
                    fallback = True
            if m is None:
                m = measure_take_event(row, event, local_start, local_end)
            if include_anchors and isinstance(m, dict) and not m.get("anchors"):
                subset_keys = ("offsetMs", "offsetSec", "lagBeats", "suggestedOffsetBeats")
                if isinstance(whole, dict) and whole.get("anchors"):
                    mapped2 = _take_content_range(row, event, local_start, local_end)
                    if mapped2 is not None:
                        eff_s, eff_e, _, _ = mapped2
                        ref_a = _ref_sec_for_local(ref_warps_global, clip_start + eff_s)
                        ref_b = _ref_sec_for_local(ref_warps_global, clip_start + eff_e)
                        whole_ref0 = float((whole.get("windowRefSec") or [ref_a])[0])
                        m["anchors"] = [
                            anc for anc in whole.get("anchors", [])
                            if isinstance(anc.get("guideSec"), (int, float))
                            and ref_a - whole_ref0 - 1e-6
                            <= float(anc["guideSec"])
                            <= ref_b - whole_ref0 + 1e-6
                        ]
            out_m = dict(m) if isinstance(m, dict) else m
            if isinstance(out_m, dict) and not include_anchors:
                out_m.pop("anchors", None)
            current_offset = float(region.get("offsetBeat", 0.0) or 0.0)
            entry = {
                "regionIndex": i,
                "startBeat": round4(local_start),
                "endBeat": round4(local_end),
                "lengthBeats": round4(local_end - local_start),
                "takeName": take_name,
                "takeIndex": region.get("takeIndex"),
                "offsetBeat": round4(current_offset),
                "gain": round4(float(region.get("gain", 1.0) or 1.0)),
                "measurement": out_m,
            }
            if isinstance(m, dict) and "suggestedOffsetBeats" in m:
                suggested = float(m["suggestedOffsetBeats"])
                entry["suggestedOffsetBeats"] = round4(suggested)
                entry["offsetDeltaBeats"] = round4(suggested - current_offset)
                if fallback:
                    entry["usedWholeClipFallback"] = True
            region_rows.append(entry)

    result: dict = {
        "schemaVersion": 1,
        "source": "measure_comp_takes",
        "target": {
            "targetSelector": {k: v for k, v in query.items()},
            "clipIndex": state.get("clipIndex"),
            "clipStartBeat": round4(clip_start),
            "clipEndBeat": round4(clip_end),
            "lengthBeats": round4(clip_length),
            "takeCount": len(takes),
            "regionCount": len(regions),
        },
        "reference": {
            "kind": ref_kind,
            "sourceFilePath": str(ref_source_path),
            "eventIndex": ref_event_index,
            "sourceStartSec": round4(ref_window_sec[0]),
            "sourceEndSec": round4(ref_window_sec[1]),
            "coverage": round(coverage, 4),
            "bpm": round2(bpm),
            "warpsGlobal": ref_warps_global,
        },
        "speedFactor": round2(bpm / 60.0),
        "gainConvention": (
            "Bitwig comp-region gain is the cube-root-linear amplitude domain 0..2 "
            "(rendered linear amplitude = gain^3, dB = 60*log10(gain); 1.0 = 0 dB, "
            "2.0 = +18.06 dB). Pass suggestedRegionGain as comp_edit_region(gain=...) "
            "or suggestedGainDb as gain_db=... ."
        ),
        "signConvention": (
            "offsetMs > 0 means the take arrives later than the reference; "
            "suggestedOffsetBeats is the absolute comp-region Offset to set "
            "(Bitwig's positive Offset plays earlier source content, i.e. delays the "
            "take, so a late take needs a negative offset); offsetDeltaBeats is "
            "relative to the region's current offsetBeat."
        ),
        "takes": take_rows,
        "regions": region_rows,
    }

    if include_splits:
        opts = dict(split_options or {})
        try:
            split_res = suggest_comp_split_points(
                file_ref=ref_source_ref,
                start_sec=ref_window_sec[0],
                end_sec=ref_window_sec[1],
                warps=ref_warps_global,
                clip_start_beat=clip_start,
                **opts,
            )
            result["splitSuggestions"] = {
                "recommendedLocalBeats": split_res.get("recommendedLocalBeats") or [],
                "recommendedSplits": split_res.get("recommendedSplits") or [],
                "candidateCount": len(split_res.get("candidates") or []),
                "candidates": split_res.get("candidates") or [],
                "phrases": split_res.get("phrases") or [],
                "silenceGaps": split_res.get("silenceGaps") or split_res.get("silences") or [],
                "basis": "reference_audio_mapped_to_target_clip_local_beats",
            }
        except Exception as exc:
            result["splitSuggestions"] = {"error": f"{type(exc).__name__}: {exc}"}

    return result


def _ref_sec_for_local(warps_global: list[dict] | None, global_beat: float) -> float:
    if not warps_global:
        raise ValueError("reference warp map unavailable")
    pairs = sorted(
        (float(w["beat"]), float(w["seconds"])) for w in warps_global
    )
    beats = [p[0] for p in pairs]
    secs = [p[1] for p in pairs]
    return _interp(float(global_beat), beats, secs)
