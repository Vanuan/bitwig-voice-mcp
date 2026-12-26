"""Shared helpers for the voice-mcp server (paths, caching, bridge HTTP)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from bitwig_core_mcp import paths as _paths
from bitwig_core_mcp.bridge import (
    BridgeError,
    bridge_request as _core_bridge_request,
    bridge_track as _core_bridge_track,
    project_tempo as _core_project_tempo,
)
from bitwig_core_mcp.core import project_info


def _env(suffix: str, default: str) -> str:
    """Prefer VOICE_MCP_* env vars, falling back to the legacy DRUMSMCP_* names."""
    return os.environ.get(f"VOICE_MCP_{suffix}") or os.environ.get(f"DRUMSMCP_{suffix}", default)


BRIDGE_BASE = _env("BASE_URL", "http://127.0.0.1:8182").rstrip("/")

_RESOLVER = _paths.PathResolver(
    base_url=BRIDGE_BASE,
    work_env_keys=(
        "VOICE_MCP_WORK_DIR",
        "VOICE_MCP_DSP_WORK_DIR",
        "DRUMSMCP_WORK_DIR",
        "DRUMSMCP_DSP_WORK_DIR",
    ),
    samples_env_keys=(
        "VOICE_MCP_SAMPLES_DIR",
        "BITWIG_MANAGED_SAMPLES_DIR",
        "DRUMSMCP_SAMPLES_DIR",
    ),
)

WORK_DIR = _RESOLVER.work_dir()


def project_snapshot() -> dict | None:
    """Live open-project metadata, or None when the bridge/project is unavailable."""
    try:
        return project_info(base_url=BRIDGE_BASE)
    except Exception:
        return None


def project_root() -> Path | None:
    """Resolve the live open project directory (never a static env override)."""
    return _RESOLVER.project_root()


def audio_root() -> Path | None:
    """Resolve the live open project's recordings directory."""
    return _RESOLVER.recordings_dir()


def audio_root_source() -> str:
    return _RESOLVER.recordings_source()


def samples_dir() -> Path:
    """Managed persistent samples dir: <project>/samples/drumsmcp (or safe fallback)."""
    return _RESOLVER.managed_samples_dir()


def managed_samples_dir() -> Path:
    return _RESOLVER.managed_samples_dir()


def project_samples_dir() -> Path | None:
    return _RESOLVER.project_samples_dir()


def asset_roots() -> list[Path]:
    return _paths.asset_roots()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_audio_path(p: str | os.PathLike) -> Path:
    """Resolve an input file inside the configured read allowlist (no CWD fallback)."""
    return _RESOLVER.resolve_audio_path(p)


def resolve_audio_source(p: str | os.PathLike) -> tuple[Path, str]:
    """Resolve a live-project audio source, including external project references.

    Raw project recordings resolve directly. Sources dragged into Bitwig from
    outside the project (e.g. ``~/Downloads/0 Lead Vocals.mp3``) are only
    reachable through a project reference; this resolves them via their
    ``proj:`` fileId handle. Returns ``(path, usable_ref)`` where ``usable_ref``
    can be passed back to path-taking DSP helpers.
    """
    ref = str(p)
    try:
        return resolve_audio_path(ref), ref
    except Exception:
        target_path = Path(ref).expanduser()
        if target_path.is_absolute():
            target_resolved = target_path.resolve()
            candidate = f"proj:{target_resolved.name}"
            try:
                resolved = resolve_audio_path(candidate)
                if resolved.resolve() == target_resolved:
                    return resolved, candidate
            except Exception:
                pass
            from bitwig_core_mcp import paths as _core_paths

            try:
                refs = _core_paths.list_project_audio_references(
                    base_url=BRIDGE_BASE, limit=1000, include_metadata=False
                )
            except Exception:
                refs = {}
            for entry in refs.get("references", []) or []:
                if entry.get("path") == str(target_resolved):
                    fid = entry.get("fileId")
                    if fid:
                        return resolve_audio_path(fid), fid
        raise


resolve_input_path = resolve_audio_path


def resolve_output_path(
    p: str | os.PathLike,
    *,
    persistent: bool = False,
    default_root: str | os.PathLike | None = None,
) -> Path:
    """Resolve an output path inside managed samples/work roots."""
    return _RESOLVER.resolve_output_path(
        p, persistent=persistent, default_root=default_root
    )


def persistent_reference(p: str | os.PathLike) -> Path:
    """Validate an absolute persistent samplePath for .bwmcp payloads."""
    return _RESOLVER.persistent_reference(p)


def is_temporary_path(p: str | os.PathLike) -> bool:
    """True for paths under the OS temp dir or the ephemeral work dir."""
    return _RESOLVER.is_temporary_path(p)


def list_audio_files(**kwargs) -> dict:
    """List audio files under project/recordings/samples/assets roots."""
    return _RESOLVER.list_audio_files(**kwargs)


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
