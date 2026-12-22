"""Shared helpers for the voice-mcp server (paths, caching, bridge HTTP)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from bitwig_core_mcp.bridge import (
    BridgeError,
    bridge_request as _core_bridge_request,
    bridge_track as _core_bridge_track,
    project_tempo as _core_project_tempo,
)


def _env(suffix: str, default: str) -> str:
    """Prefer VOICE_MCP_* env vars, falling back to the legacy DRUMSMCP_* names."""
    return os.environ.get(f"VOICE_MCP_{suffix}") or os.environ.get(f"DRUMSMCP_{suffix}", default)


AUDIO_ROOT = Path(
    _env("AUDIO_ROOT", os.path.expanduser("~/Bitwig Studio/Projects/New 1/recordings"))
).expanduser()

WORK_DIR = Path(_env("DSP_WORK_DIR", "/tmp/drumsmcp-dsp")).expanduser()

PROJECT_ROOT = Path(_env("PROJECT_ROOT", str(AUDIO_ROOT.parent))).expanduser()

# Rendered WAVs imported into Bitwig are referenced by path and must survive reboots;
# never default them into /tmp (tmpfs). Override with VOICE_MCP_SAMPLES_DIR or DRUMSMCP_SAMPLES_DIR.
PERSISTENT_SAMPLES_DIR = Path(
    _env("SAMPLES_DIR", str(PROJECT_ROOT / "samples" / "drumsmcp"))
).expanduser()

BRIDGE_BASE = _env("BASE_URL", "http://127.0.0.1:8182").rstrip("/")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_audio_path(p: str | os.PathLike) -> Path:
    """Resolve an absolute path, or a path relative to the configured audio root."""
    raw = Path(os.path.expanduser(str(p)))
    candidates = [raw] if raw.is_absolute() else [AUDIO_ROOT / raw, Path.cwd() / raw]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"Audio file not found: {p} (audio root: {AUDIO_ROOT})"
    )


def resolve_output_path(p: str | os.PathLike) -> Path:
    """Resolve an output path; relative paths go under the audio root."""
    raw = Path(os.path.expanduser(str(p)))
    out = raw if raw.is_absolute() else AUDIO_ROOT / raw
    ensure_dir(out.parent)
    return out.resolve()


def is_temporary_path(p: str | os.PathLike) -> bool:
    """True for paths under /tmp (tmpfs) or the ephemeral work dir."""
    rp = Path(os.path.expanduser(str(p))).resolve()
    for root in (Path("/tmp"), WORK_DIR):
        try:
            rr = root.resolve()
        except OSError:
            continue
        if rp == rr or rr in rp.parents:
            return True
    return False


def slice_audio(path: Path, start_sec: float | None = None, end_sec: float | None = None) -> tuple[Path, float, float]:
    """Validate/crop [start_sec, end_sec] to a cached WAV slice before heavy analysis.

    Returns (effective_path, start_sec, end_sec). When no cropping is requested the
    original path is returned. Slice time 0 corresponds to the returned start_sec.
    """
    import soundfile as sf

    info = sf.info(str(path))
    duration = float(info.duration)
    sr = int(info.samplerate)
    start = 0.0 if start_sec is None else float(start_sec)
    end = duration if end_sec is None else float(end_sec)
    if not math.isfinite(start) or start < 0:
        raise ValueError("start_sec must be a finite number >= 0")
    if not math.isfinite(end):
        raise ValueError("end_sec must be finite")
    if end > duration:
        end = duration
    if start >= duration:
        raise ValueError(f"start_sec ({start}) must be less than audio duration ({duration:.3f}s)")
    if end <= start:
        raise ValueError(f"end_sec ({end}) must be greater than start_sec ({start})")
    if start <= 1e-9 and end >= duration - 1e-6:
        return path, 0.0, duration

    key = f"{short_hash(path)}-s{int(round(start * 1000))}-e{int(round(end * 1000))}"
    out = ensure_dir(WORK_DIR / "slices") / f"{key}.wav"
    if not out.is_file():
        with sf.SoundFile(str(path)) as f:
            f.seek(min(int(f.frames), int(round(start * sr))))
            frames = max(0, int(round((end - start) * sr)))
            data = f.read(frames, dtype="float32", always_2d=True)
        sf.write(str(out), data, sr, subtype="FLOAT")
    return out.resolve(), start, end


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def short_hash(path: Path) -> str:
    try:
        return sha1_file(path)[:10]
    except OSError:
        return "nohash"


def make_id(prefix: str, path: Path | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = short_hash(path) if path else ""
    return f"{prefix}_{stamp}_{suffix}" if suffix else f"{prefix}_{stamp}"


def write_json(path: Path, data) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    return path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def to_db(x: float, floor: float = -120.0) -> float:
    if x is None or not math.isfinite(x) or x <= 0:
        return floor
    return max(floor, 20.0 * math.log10(x))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def round2(v: float) -> float:
    return round(float(v), 2)


def round4(v: float) -> float:
    return round(float(v), 4)


# ---------------------------------------------------------------------------
# Bitwig bridge client (shared bitwig-core-mcp client, voice env precedence)
# ---------------------------------------------------------------------------

def bridge_request(
    method: str,
    path: str,
    query: dict | None = None,
    body: dict | None = None,
    timeout: float = 30.0,
):
    return _core_bridge_request(
        method,
        path,
        query=query,
        body=body,
        timeout=timeout,
        base_url=BRIDGE_BASE,
    )


def project_tempo(default: float | None = None) -> float | None:
    """Live Bitwig project tempo (beats/minute) from GET /v1/session, or default."""
    return _core_project_tempo(default, base_url=BRIDGE_BASE)


def bridge_track(ref: dict) -> dict:
    """Resolve a track via GET /v1/session (index, unique name, or sole drum track)."""
    return _core_bridge_track(ref, base_url=BRIDGE_BASE)
