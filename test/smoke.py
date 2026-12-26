"""Stdio smoke test for the voice-mcp Python MCP server.

Generates synthetic /tmp WAVs (guide/dub vocal takes), then exercises the vocal offset
and alignment tools plus async jobs over MCP stdio. Does not require Bitwig to be running.
"""

import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
BASE = (
    os.environ.get("VOICE_MCP_BASE_URL")
    or os.environ.get("DRUMSMCP_BASE_URL")
    or "http://127.0.0.1:8182"
).rstrip("/")
SMOKE_BASE = Path.home() / ".cache" / "drumsmcp" / "smoke"
SMOKE_BASE.mkdir(parents=True, exist_ok=True)
RUN_DIR = Path(tempfile.mkdtemp(prefix="voice-mcp-smoke-", dir=str(SMOKE_BASE)))
WORK_ROOT = RUN_DIR / "work"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
atexit.register(shutil.rmtree, str(RUN_DIR), ignore_errors=True)


def bridge_request(method: str, path: str, body: dict | None = None, timeout: float = 10.0):
    import httpx

    with httpx.Client(timeout=timeout) as client:
        resp = client.request(
            method,
            BASE + path,
            json=body,
            headers={"Connection": "close"},
        )
        resp.raise_for_status()
        return resp.json()


def make_fixtures(base: Path = RUN_DIR):
    import numpy as np
    import soundfile as sf

    vsr = 22050
    dur = 10.0

    def make_vocal(delays):
        out = np.zeros(int(vsr * dur), dtype=np.float32)
        vrng = np.random.default_rng(3)
        for i, (t0, delay) in enumerate(zip([1.0, 2.8, 4.6, 6.4, 8.2], delays)):
            t2 = t0 + delay
            n = int(0.55 * vsr)
            tt = np.arange(n) / vsr
            f0 = 160 + 20 * i
            tone = (
                np.sin(2 * np.pi * f0 * tt)
                + 0.5 * np.sin(2 * np.pi * 2 * f0 * tt)
                + 0.3 * np.sin(2 * np.pi * 3 * f0 * tt)
            ).astype(np.float32)
            env = np.sin(np.pi * np.clip(tt / 0.55, 0, 1)) ** 2
            sig = tone * env.astype(np.float32)
            noise = (vrng.standard_normal(int(0.04 * vsr)) * 0.5).astype(np.float32)
            sig[: min(len(noise), len(sig))] += noise[: min(len(noise), len(sig))]
            st = int(t2 * vsr)
            if st + len(sig) < len(out):
                out[st : st + len(sig)] += 0.35 * sig
        return out

    guide = str(base / "voice-mcp-smoke-guide.wav")
    dub = str(base / "voice-mcp-smoke-dub.wav")
    sf.write(guide, make_vocal([0, 0, 0, 0, 0]), vsr)
    sf.write(dub, make_vocal([0.35, 0.30, 0.42, 0.38, 0.50]), vsr)
    return guide, dub


async def run():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    guide, dub = make_fixtures()
    env = {**os.environ}
    for key in ("VOICE_MCP_AUDIO_ROOT", "DRUMSMCP_AUDIO_ROOT", "BITWIG_MCP_AUDIO_ROOT"):
        env.pop(key, None)
    for key in (
        "VOICE_MCP_WORK_DIR",
        "VOICE_MCP_DSP_WORK_DIR",
        "DRUMSMCP_WORK_DIR",
        "DRUMSMCP_DSP_WORK_DIR",
    ):
        env[key] = str(WORK_ROOT)
    env["BITWIG_ASSET_ROOTS"] = str(RUN_DIR)
    params = StdioServerParameters(
        command=str(SERVER_DIR / "run.sh"),
        args=[],
        env=env,
    )
    failures = []

    def check(label, cond, detail=""):
        if cond:
            print(f"PASS {label}" + (f" :: {str(detail)[:200]}" if detail else ""))
        else:
            failures.append(label)
            print(f"FAIL {label} :: {str(detail)[:500]}")

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            expected = sorted(
                [
                    "capabilities",
                    "dsp_status",
                    "get_project",
                    "list_audio_files",
                    "analyze_vocal_offset",
                    "align_vocal_track",
                    "measure_comp_takes",
                    "suggest_comp_splits",
                    "suggest_take_comp_splits",
                    "start_job",
                    "get_job_status",
                ]
            )
            check("tools/list", names == expected, names)

            async def call(name, args):
                res = await session.call_tool(name, args)
                txt = res.content[0].text if res.content else ""
                return res, txt

            res, txt = await call("capabilities", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            cap = data.get("data", {})
            check(
                "capabilities",
                (not res.isError)
                and cap.get("spec") == "bitwig-mcp-core/v0"
                and "media" in cap.get("capabilities", []),
                txt[:400],
            )

            res, txt = await call("dsp_status", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            bridge_info = data.get("bridge") if isinstance(data, dict) else None
            bridge_ok = isinstance(bridge_info, dict) and bool(bridge_info.get("ok"))
            dsp_ok = (
                (not res.isError)
                and bool(data.get("ok"))
                and "librosa" in data.get("versions", {})
                and "bridge" in data
                and data.get("audioRootSource") in ("project", "env", "unresolved")
            )
            if bridge_ok and data.get("audioRootSource") == "project":
                proj = data.get("project") or {}
                dsp_ok = (
                    dsp_ok
                    and data.get("audioRoot") == proj.get("recordingsDir")
                    and bool(data.get("audioRootExists"))
                    and bool(data.get("managedSamplesDir"))
                )
            check("dsp_status", dsp_ok, txt[:500])

            res, txt = await call(
                "list_audio_files",
                {
                    "scope": "assets",
                    "pattern": "*voice-mcp-smoke*",
                    "sort": "name",
                    "include_metadata": True,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            files = data.get("files") or []
            check(
                "list_audio_files assets",
                (not res.isError)
                and data.get("ok") is True
                and data.get("count") == 2
                and all(
                    (f.get("metadata") or {}).get("durationSec", 0) > 0
                    and f.get("path", "").startswith(str(RUN_DIR))
                    and f.get("fileId", "").startswith("asset:")
                    for f in files
                ),
                txt[:500],
            )
            guide_file = next((f for f in files if f.get("name") == "voice-mcp-smoke-guide.wav"), None)
            dub_file = next((f for f in files if f.get("name") == "voice-mcp-smoke-dub.wav"), None)

            if bridge_ok:
                res, txt = await call("get_project", {})
                data = json.loads(txt) if txt.startswith("{") else {}
                gp = data.get("data") or {}
                check(
                    "get_project",
                    (not res.isError)
                    and data.get("ok") is True
                    and bool(gp.get("name"))
                    and gp.get("projectBinding") in ("file", "untitled", "ambiguous", "unknown")
                    and (gp.get("projectBinding") != "file" or gp.get("pathResolved") is True),
                    txt[:500],
                )

            res, txt = await call(
                "analyze_vocal_offset",
                {
                    "guide_file_ref": guide_file.get("fileId") if guide_file else None,
                    "dub_file_ref": dub_file.get("fileId") if dub_file else None,
                    "bpm": 120,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            off = data.get("offsetMedianMs")
            check(
                "analyze_vocal_offset",
                (not res.isError)
                and isinstance(off, (int, float))
                and 250 <= off <= 550
                and data.get("bpmSource") == "argument"
                and isinstance(data.get("skipped_divergent_regions"), list)
                and (data.get("anchorFiltering") or {}).get("useVad") is True
                and int((data.get("anchorFiltering") or {}).get("sharedVadRegionCount", 0)) >= 1,
                txt,
            )
            alignment_id = data.get("alignmentId")
            aligned_bwmcp = WORK_ROOT / "voice-mcp-smoke-aligned.bwmcp"

            res, txt = await call(
                "align_vocal_track",
                {
                    "guide_wav": guide,
                    "dub_wav": dub,
                    "mode": "bwmcp",
                    "alignment_id": alignment_id,
                    "tightness": 0.75,
                    "bpm": 120,
                    "use_project_tempo": False,
                    "output_path": str(aligned_bwmcp),
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            spec_ok = False
            p = aligned_bwmcp
            if p.is_file():
                spec = json.loads(p.read_text())
                sample_path = Path(str(spec.get("samplePath", "")))
                spec_ok = (
                    spec.get("type") == "audio"
                    and spec.get("preserveFormants") is True
                    and len(spec.get("warps", [])) >= 4
                    and sample_path.is_absolute()
                    and sample_path.is_file()
                    and not str(sample_path.resolve()).startswith("/tmp/")
                )
            check(
                "align_vocal_track bwmcp",
                (not res.isError)
                and spec_ok
                and data.get("tempoSource") == "argument"
                and abs(float(data.get("bpm", 0)) - 120.0) < 0.05,
                txt[:400],
            )

            # WAV mode must default to a persistent project-local path and refuse /tmp.
            res, txt = await call(
                "align_vocal_track",
                {
                    "guide_wav": guide,
                    "dub_wav": dub,
                    "mode": "wav",
                    "alignment_id": alignment_id,
                    "tightness": 0.75,
                    "bpm": 120,
                    "use_project_tempo": False,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            out_file = data.get("outputFile", "")
            out_path = Path(out_file) if out_file else None
            persistent_ok = (
                out_path is not None
                and out_path.is_file()
                and not str(out_path.resolve()).startswith("/tmp/")
                and "samples" in out_path.parts
            )
            check(
                "align wav persistent output",
                (not res.isError) and persistent_ok and data.get("persistentOutput") is True,
                txt[:400],
            )
            if persistent_ok and out_path is not None:
                out_path.unlink(missing_ok=True)

            res, txt = await call(
                "align_vocal_track",
                {
                    "guide_wav": guide,
                    "dub_wav": dub,
                    "mode": "wav",
                    "alignment_id": alignment_id,
                    "bpm": 120,
                    "use_project_tempo": False,
                    "output_path": "/tmp/voice-mcp-should-not-exist.wav",
                },
            )
            check(
                "align wav refuses /tmp",
                res.isError is True
                and "refusing temporary path" in txt
                and not Path("/tmp/voice-mcp-should-not-exist.wav").exists(),
                txt[:400],
            )

            res, txt = await call(
                "start_job",
                {
                    "operation": "analyze_vocal_offset",
                    "parameters": {
                        "guide_wav": guide,
                        "dub_wav": dub,
                        "bpm": 120,
                    },
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            jid = data.get("jobId")
            job_data = {}
            for _ in range(20):
                res2, txt2 = await call("get_job_status", {"job_id": jid, "wait_seconds": 2})
                job_data = json.loads(txt2) if txt2.startswith("{") else {}
                if job_data.get("status") in ("completed", "error"):
                    break
            check(
                "async job start_job/get_job_status",
                bool(jid)
                and job_data.get("status") == "completed"
                and "offsetMedianMs" in (job_data.get("result") or {}),
                txt2[:400],
            )

            # Anchor filtering: a -3.2 s outlier and a sub-ratio stretch must be dropped.
            if str(SERVER_DIR) not in sys.path:
                sys.path.insert(0, str(SERVER_DIR))
            import vocals as vocals_mod

            kept, skipped, stats = vocals_mod._filter_anchors(
                [
                    {"guideSec": 1.0, "dubSec": 1.0},
                    {"guideSec": 1.25, "dubSec": 1.15},
                    {"guideSec": 1.5, "dubSec": 1.5},
                    {"guideSec": 2.0, "dubSec": 2.0},
                    {"guideSec": 3.0, "dubSec": -0.2},
                    {"guideSec": 4.0, "dubSec": 4.0},
                ],
                coarse_offset_ms=0.0,
                anchor_step_sec=0.5,
                guide_dur=10.0,
                dub_dur=10.0,
                max_local_drift_ms=350.0,
                min_stretch_ratio=0.75,
                max_stretch_ratio=1.33,
                min_anchor_spacing_sec=0.2,
            )
            check(
                "anchor filter drops -3.2 s drift outlier",
                stats["droppedByDrift"] == 1
                and all(a["guideSec"] != 3.0 for a in kept)
                and all(
                    abs((a["dubSec"] - a["guideSec"]) * 1000.0) <= 350.0 for a in kept
                )
                and any("local drift -3200 ms" in r["reason"] for r in skipped),
                {"stats": stats, "skipped": skipped},
            )
            check(
                "anchor filter clamps stretch ratio",
                stats["droppedByStretch"] == 1
                and stats["keptAnchors"] == 4
                and any("stretch ratio 0.600" in r["reason"] for r in skipped),
                {"stats": stats, "skipped": skipped},
            )

            # Live Bitwig tempo-coupling tests (optional; skipped when the bridge is down).
            if bridge_ok:
                project_bpm = float((bridge_info.get("transport") or {}).get("tempo", 120.0) or 120.0)
                res, txt = await call("analyze_vocal_offset", {"guide_wav": guide, "dub_wav": dub})
                data = json.loads(txt) if txt.startswith("{") else {}
                off = data.get("offsetMedianMs")
                check(
                    "analyze_vocal_offset (live tempo)",
                    (not res.isError)
                    and isinstance(off, (int, float))
                    and 250 <= off <= 550
                    and data.get("bpmSource") == "bitwig_project"
                    and abs(float(data.get("bpm", 0)) - project_bpm) < 0.05,
                    txt[:400],
                )
                live_alignment_id = data.get("alignmentId")

                res, txt = await call(
                    "align_vocal_track",
                    {
                        "guide_wav": guide,
                        "dub_wav": dub,
                        "mode": "bwmcp",
                        "alignment_id": live_alignment_id,
                        "tightness": 0.75,
                        "output_path": str(WORK_ROOT / "voice-mcp-smoke-live.bwmcp"),
                    },
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                check(
                    "align_vocal_track uses live project tempo",
                    (not res.isError)
                    and data.get("tempoSource") == "bitwig_project"
                    and abs(float(data.get("bpm", 0)) - project_bpm) < 0.05,
                    txt[:400],
                )

                alt_tempo = 140.0 if abs(project_bpm - 140.0) > 5.0 else 100.0
                bridge_request("POST", "/v1/transport", {"action": "setTempo", "tempo": alt_tempo})
                try:
                    res, txt = await call(
                        "align_vocal_track",
                        {
                            "guide_wav": guide,
                            "dub_wav": dub,
                            "mode": "bwmcp",
                            "alignment_id": live_alignment_id,
                            "tightness": 0.5,
                            "output_path": str(WORK_ROOT / "voice-mcp-smoke-live-tempo.bwmcp"),
                        },
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    tp = WORK_ROOT / "voice-mcp-smoke-live-tempo.bwmcp"
                    tspec = json.loads(tp.read_text()) if tp.is_file() else {}
                    expected_beats = 10.0 * alt_tempo / 60.0
                    check(
                        "align warp beats follow live tempo",
                        (not res.isError)
                        and data.get("tempoSource") == "bitwig_project"
                        and abs(float(data.get("bpm", 0)) - alt_tempo) < 0.01
                        and abs(float(tspec.get("durationBeats", 0)) - expected_beats) < 0.25
                        and tspec.get("warps")
                        and abs(tspec["warps"][-1]["beat"] - tspec["durationBeats"]) < 0.05,
                        txt[:400],
                    )
                finally:
                    bridge_request("POST", "/v1/transport", {"action": "setTempo", "tempo": project_bpm})

    if failures:
        print("FAILURES:", failures)
        sys.exit(1)
    print("MCP smoke test OK")


if __name__ == "__main__":
    asyncio.run(run())
