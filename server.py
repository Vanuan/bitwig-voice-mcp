"""voice-mcp — Python FastMCP server for two-take vocal alignment."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Literal

# Ensure sibling modules import when launched as `python server.py`.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

import jobs  # noqa: E402
import vocals  # noqa: E402
from common import (  # noqa: E402
    AUDIO_ROOT,
    BRIDGE_BASE,
    PERSISTENT_SAMPLES_DIR,
    WORK_DIR,
    bridge_request,
)

mcp = FastMCP(
    "voice-mcp",
    instructions=(
        "MCP server for two-take vocal alignment: measure the global timing offset and phrase "
        "drift between a guide vocal and a dub vocal, then render a .bwmcp audio-warp clip "
        "(default; Bitwig renders Elastique + formant-preserving warps natively) or a "
        "pitch-preserving WSOLA WAV. Import .bwmcp output into Bitwig with a Bitwig MCP server's "
        "import_clip tool. Audio paths may be absolute or relative to the configured audio root."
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
        usage_path = "/tmp" if str(WORK_DIR).startswith("/tmp") else str(WORK_DIR)
        usage = shutil.disk_usage(usage_path)
        return _pretty(
            {
                "ok": True,
                "audioRoot": str(AUDIO_ROOT),
                "audioRootExists": AUDIO_ROOT.is_dir(),
                "workDir": str(WORK_DIR),
                "workDirDiskFreeGb": round(usage.free / (1024**3), 2),
                "samplesDir": str(PERSISTENT_SAMPLES_DIR),
                "bridgeBase": BRIDGE_BASE,
                "bridge": bridge_info,
                "versions": versions,
            }
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Analyze vocal offset (guide vs dub)",
    description=(
        "Measure the global timing offset and phrase drift between a guide vocal and a dub vocal. "
        "High-pass filters both for analysis, cross-correlates smoothed amplitude envelopes for a "
        "coarse lag, then runs constrained MFCC DTW to extract sparse warp anchors. Positive offset "
        "means the dub arrives later than the guide. Returns an alignment_id usable by align_vocal_track."
    ),
)
def analyze_vocal_offset(
    guide_wav: str,
    dub_wav: str,
    max_shift_ms: float = 1500.0,
    anchor_step_sec: float = 0.5,
    bpm: float | None = None,
    beat_offset_sec: float = 0.0,
    include_anchors: bool = False,
) -> str:
    try:
        result = vocals.analyze_vocal_offset(
            guide_wav,
            dub_wav,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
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
        "offset, intermediate values blend. Pass alignment_id to reuse a cached analysis."
    ),
)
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
) -> str:
    try:
        result = vocals.align_vocal_track(
            guide_wav,
            dub_wav,
            mode=mode,
            output_path=output_path,
            tightness=tightness,
            bpm=bpm,
            beat_offset_sec=beat_offset_sec,
            max_shift_ms=max_shift_ms,
            anchor_step_sec=anchor_step_sec,
            alignment_id=alignment_id,
            loop=loop,
            preserve_formants=preserve_formants,
            use_project_tempo=use_project_tempo,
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
    raise ValueError(f"Unsupported operation: {operation}")


@mcp.tool(
    title="Start async vocal job",
    description=(
        "Run a heavy vocal alignment operation in a background thread and return a job_id immediately. "
        "Use for analyze_vocal_offset or align_vocal_track (for example mode='wav' WSOLA or long "
        "takes). Poll get_job_status until completed/error. parameters is a JSON object matching that "
        "tool's arguments."
    ),
)
def start_job(
    operation: Literal[
        "analyze_vocal_offset",
        "align_vocal_track",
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
