"""voice-mcp — Python FastMCP server for two-take vocal alignment."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Literal

# Ensure sibling modules import when launched as `python server.py`.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from bitwig_core_mcp import core as bitwig_core  # noqa: E402
from bitwig_core_mcp.core import get_project as _core_get_project  # noqa: E402
from bitwig_core_mcp.paths import PathResolutionError  # noqa: E402

import comp_align  # noqa: E402
import jobs  # noqa: E402
import splits  # noqa: E402
import vocals  # noqa: E402
from common import (  # noqa: E402
    BRIDGE_BASE,
    WORK_DIR,
    asset_roots,
    audio_root,
    audio_root_source,
    bridge_request,
    list_audio_files as _list_audio_files,
    project_samples_dir,
    project_snapshot,
    samples_dir,
)

mcp = FastMCP(
    "voice-mcp",
    instructions=(
        "MCP server for two-take vocal alignment: measure the global timing offset and phrase "
        "drift between a guide vocal and a dub vocal, then render a .bwmcp audio-warp clip "
        "(default; Bitwig renders Elastique + formant-preserving warps natively) or a "
        "pitch-preserving WSOLA WAV. Import .bwmcp output into Bitwig with a Bitwig MCP server's "
        "import_clip tool. Relative audio paths resolve live from the open project's recordings/"
        "samples directories or BITWIG_ASSET_ROOTS; there is no CWD fallback."
    ),
    log_level="WARNING",
)


def _pretty(result) -> str:
    return json.dumps(result, indent=2, default=str)


# ---------------------------------------------------------------------------
# DSP tools
# ---------------------------------------------------------------------------


@mcp.tool(
    title="DSP status",
    description="Report server paths, work dir, disk space, installed versions, and whether the Bitwig bridge is reachable.",
)
def dsp_status() -> str:
    try:
        import librosa
        import numpy
        import soundfile

        versions = {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "librosa": librosa.__version__,
            "soundfile": soundfile.__version__,
        }
        try:
            import pytsmod

            versions["pytsmod"] = getattr(pytsmod, "__version__", "installed")
        except Exception:
            versions["pytsmod"] = None
        try:
            bridge_info = bridge_request("GET", "/v1/health", timeout=4)
        except Exception as e:
            bridge_info = {"ok": False, "error": str(e)}
        root = audio_root()
        sdir = samples_dir()
        project = project_snapshot()
        psdir = project_samples_dir() if project else None
        usage_path = str(WORK_DIR) if WORK_DIR.exists() else tempfile.gettempdir()
        usage = shutil.disk_usage(usage_path)
        return _pretty(
            {
                "ok": True,
                "audioRoot": str(root) if root else None,
                "audioRootExists": bool(root and root.is_dir()),
                "audioRootSource": audio_root_source(),
                "project": project,
                "samplesDir": str(psdir) if psdir else None,
                "managedSamplesDir": str(sdir),
                "assetRoots": [str(p) for p in asset_roots()],
                "workDir": str(WORK_DIR),
                "workDirDiskFreeGb": round(usage.free / (1024**3), 2),
                "bridgeBase": BRIDGE_BASE,
                "bridge": bridge_info,
                "versions": versions,
            }
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Spec capabilities",
    description=(
        "Advertise implemented bitwig-mcp-core/v0 capabilities, extensions, and the media "
        "capability (get_project, list_audio_files, get_project audio handles)."
    ),
)
def capabilities() -> str:
    return _pretty(
        bitwig_core.capabilities_payload(
            server_name="voicemcp",
            server_version="1.0.0",
            profiles=[],
            extensions=[
                "bitwig-mcp-ext-dsp/v0",
                "bitwig-mcp-ext-async/v0",
                "bitwig-mcp-ext-audio-warp/v0",
                "bitwig-mcp-ext-verification/v0",
            ],
            capabilities=[*bitwig_core.CAPABILITY_TAGS, "media"],
            conformance="declared",
        )
    )


@mcp.tool(
    title="Current project",
    description=(
        "Return the currently opened Bitwig project: name from the host, modified flag, "
        "projectBinding (file|untitled|ambiguous|unknown), resolved .bwproject path, "
        "project directory, recordings directory, project samples directory, and managed "
        "samples directory. Read-only; same contract as bitwig-core-mcp get_project."
    ),
)
def get_project() -> str:
    try:
        return _pretty(_core_get_project(base_url=BRIDGE_BASE))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="List audio files",
    description=(
        "Enumerate audio files under scope='project', 'recordings', 'samples', or 'assets' "
        "(Bitwig-discovered library/sound-content roots, plus optional BITWIG_ASSET_ROOTS). "
        "Optional glob pattern, subdir (relative), recursive, sort, and limit. Returns short "
        "fileId handles (rec:/smp:/proj:/asset:) usable as file_ref by DSP tools; "
        "include_metadata reads headers with soundfile.info only. Read-only."
    ),
)
def list_audio_files(
    scope: Literal["project", "recordings", "samples", "assets"] = "recordings",
    pattern: str | None = None,
    sort: Literal["mtime_desc", "mtime", "name", "path", "duration"] = "mtime_desc",
    limit: int = 50,
    include_metadata: bool = True,
    subdir: str | None = None,
    recursive: bool = True,
    extensions: list[str] | None = None,
    name_contains: str | None = None,
) -> str:
    try:
        return _pretty(
            _list_audio_files(
                scope=scope,
                pattern=pattern,
                sort=sort,
                limit=limit,
                include_metadata=include_metadata,
                subdir=subdir,
                recursive=recursive,
                extensions=extensions,
                name_contains=name_contains,
            )
        )
    except PathResolutionError as e:
        payload = {"ok": False, "error": e.code, "message": str(e)}
        if e.details:
            payload["details"] = e.details
        raise ToolError(json.dumps(payload, indent=2))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Analyze vocal offset (guide vs dub)",
    description=(
        "Measure the global timing offset and phrase drift between a guide vocal and a dub vocal. "
        "High-pass filters both for analysis, cross-correlates smoothed amplitude envelopes for a "
        "coarse lag, then runs constrained MFCC DTW to extract sparse warp anchors. Positive offset "
        "means the dub arrives later than the guide. vad_top_db controls the activity gate (default "
        "35 dB; lower it for noisy takes/references). Returns an alignment_id usable by align_vocal_track."
    ),
)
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
    include_anchors: bool = False,
    guide_file_ref: str | None = None,
    dub_file_ref: str | None = None,
) -> str:
    try:
        result = vocals.analyze_vocal_offset(
            guide_wav=guide_wav,
            dub_wav=dub_wav,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
            max_local_drift_ms=max_local_drift_ms,
            min_stretch_ratio=min_stretch_ratio,
            max_stretch_ratio=max_stretch_ratio,
            min_anchor_spacing_sec=min_anchor_spacing_sec,
            vad_pad_sec=vad_pad_sec,
            vad_top_db=vad_top_db,
            guide_file_ref=guide_file_ref,
            dub_file_ref=dub_file_ref,
        )
        return _pretty(vocals._summary_from_result(result, include_anchors=include_anchors))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Align vocal track (guide + dub)",
    description=(
        "Align a dub vocal to a guide vocal. mode='bwmcp' (default) writes a .bwmcp audio warp clip "
        "referencing the untouched dub WAV with warp markers — import it into Bitwig for native "
        "Elastique rendering with formant preservation. mode='wav' renders a pitch-preserving WSOLA "
        "WAV in Python (not formant-preserving). tightness 1.0 = full DTW lock, 0.0 = only the global "
        "offset, intermediate values blend. Anchors are VAD phrase-gated and filtered by local drift "
        "and stretch ratio; divergent spans are reported in skipped_divergent_regions. Pass "
        "alignment_id to reuse a cached analysis."
    ),
)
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
) -> str:
    try:
        result = vocals.align_vocal_track(
            guide_wav=guide_wav,
            dub_wav=dub_wav,
            mode=mode,
            output_path=output_path,
            tightness=tightness,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            max_local_drift_ms=max_local_drift_ms,
            min_stretch_ratio=min_stretch_ratio,
            max_stretch_ratio=max_stretch_ratio,
            min_anchor_spacing_sec=min_anchor_spacing_sec,
            vad_pad_sec=vad_pad_sec,
            alignment_id=alignment_id,
            loop=loop,
            preserve_formants=preserve_formants,
            use_project_tempo=use_project_tempo,
            overwrite=overwrite,
            guide_file_ref=guide_file_ref,
            dub_file_ref=dub_file_ref,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Suggest comp split points (vocal take)",
    description=(
        "Analyze a vocal take for natural comp split points: silent gaps, energy-dip word and "
        "syllable endings, and consonant-boundary valleys before onsets. Accepts wav_path or "
        "file_ref (fileId handle), optional start_sec/end_sec, and returns time-sorted candidates "
        "with type/confidence/reason, phrases, silence gaps, and recommendedSplits. Map source "
        "seconds to project beats by passing warps=[{beat,seconds},...] from a Bitwig take event "
        "(inspect_comp_regions), or bpm/beat_offset_sec/beat_offset; pass clip_start_beat to also "
        "return localBeat for comp_split(local_beats=...)."
    ),
)
def suggest_comp_splits(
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
) -> str:
    try:
        result = splits.suggest_comp_split_points(
            wav_path=wav_path,
            file_ref=file_ref,
            start_sec=start_sec,
            end_sec=end_sec,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
            beat_offset=beat_offset,
            warps=warps,
            clip_start_beat=clip_start_beat,
            vad_top_db=vad_top_db,
            min_silence_sec=min_silence_sec,
            min_dip_db=min_dip_db,
            min_split_spacing_sec=min_split_spacing_sec,
            max_candidates=max_candidates,
            include_phrases=include_phrases,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Suggest comp split points for a Bitwig take",
    description=(
        "Bitwig-aware comp split analysis: reads the clip's comp map via the bridge "
        "(GET /v1/5.2/arranger/clip/comp/regions), selects a take by take/take_index/"
        "take_list_index or the current take of region_index, uses that take's source "
        "file and warp map, and returns split-point suggestions with clip-local beats "
        "ready for bitwig-core-mcp comp_split(local_beats=...). Target with track_name/"
        "track_index + clip_index or arranger_selected=true."
    ),
)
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
) -> str:
    try:
        result = splits.suggest_take_comp_splits(
            track_name=track_name,
            track_index=track_index,
            clip_index=clip_index,
            arranger_selected=arranger_selected,
            take=take,
            take_index=take_index,
            take_list_index=take_list_index,
            region_index=region_index,
            event_index=event_index,
            start_sec=start_sec,
            end_sec=end_sec,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
            beat_offset=beat_offset,
            clip_start_beat=clip_start_beat,
            warps=warps,
            vad_top_db=vad_top_db,
            min_silence_sec=min_silence_sec,
            min_dip_db=min_dip_db,
            min_split_spacing_sec=min_split_spacing_sec,
            max_candidates=max_candidates,
            include_phrases=include_phrases,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Measure comp takes against a reference",
    description=(
        "Bitwig comping measurement workflow: compare every take (and optionally each current "
        "comp region) of an Arrangement comp clip against a reference performance, then report "
        "the timing offset (positive = take arrives late) and the absolute comp-region Offset "
        "in beats needed to align it. Target with track_name/track_index + clip_index or "
        "arranger_selected=true. Reference with reference_track_index/reference_track_name + "
        "reference_clip_index (an Arrangement audio clip; optionally reference_event_index) or "
        "reference_wav/reference_file_ref (+ reference_start_sec). Sources and warp maps are read "
        "from the live Bitwig bridge. Also returns reference-derived shared natural split points "
        "(silences/word/syllable endings/consonants) mapped to target clip-local beats ready for "
        "bitwig-core-mcp comp_split/comp_apply_plan, and per-region offsetDeltaBeats relative to "
        "the region's current offset. Long-running: can be run via start_job."
    ),
)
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
) -> str:
    try:
        result = comp_align.measure_comp_takes(
            track_name=track_name,
            track_index=track_index,
            clip_index=clip_index,
            arranger_selected=arranger_selected,
            reference_track_name=reference_track_name,
            reference_track_index=reference_track_index,
            reference_clip_index=reference_clip_index,
            reference_event_index=reference_event_index,
            reference_wav=reference_wav,
            reference_file_ref=reference_file_ref,
            reference_start_sec=reference_start_sec,
            bpm=bpm,
            take=take,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            max_local_drift_ms=max_local_drift_ms,
            min_stretch_ratio=min_stretch_ratio,
            max_stretch_ratio=max_stretch_ratio,
            vad_pad_sec=vad_pad_sec,
            vad_top_db=vad_top_db,
            include_regions=include_regions,
            include_splits=include_splits,
            include_anchors=include_anchors,
            split_options=split_options,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


def _run_operation(operation: str, parameters: dict):
    """Whitelisted dispatch used by start_job (returns the result object)."""
    op = operation
    if op == "analyze_vocal_offset":
        result = vocals.analyze_vocal_offset(**parameters)
        return vocals._summary_from_result(result)
    if op == "align_vocal_track":
        return vocals.align_vocal_track(**parameters)
    if op == "measure_comp_takes":
        return comp_align.measure_comp_takes(**parameters)
    raise ValueError(f"Unsupported operation: {operation}")


@mcp.tool(
    title="Start async vocal job",
    description=(
        "Run a heavy vocal alignment operation in a background thread and return a job_id immediately. "
        "Use for analyze_vocal_offset, align_vocal_track (for example mode='wav' WSOLA or long "
        "takes), or measure_comp_takes (multi-take comp alignment measurement). Poll "
        "get_job_status until completed/error. parameters is a JSON object matching that "
        "tool's arguments."
    ),
)
def start_job(
    operation: Literal[
        "analyze_vocal_offset",
        "align_vocal_track",
        "measure_comp_takes",
    ],
    parameters: dict | None = None,
) -> str:
    try:
        params = dict(parameters or {})
        job = jobs.submit(operation, params, lambda: _run_operation(operation, params))
        return _pretty(job.snapshot(include_result=False))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Get async job status",
    description="Poll a job from start_job. Optional wait_seconds (0..60) blocks until the job finishes or the timeout elapses. When completed, result contains the same payload as the synchronous tool.",
)
def get_job_status(job_id: str, wait_seconds: float = 0.0) -> str:
    try:
        job = jobs.wait_for(job_id, wait_seconds or 0.0)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        return _pretty(job.snapshot(include_result=True))
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    mcp.run(transport="stdio")
