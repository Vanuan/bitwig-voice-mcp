"""Stdio smoke test for the voice-mcp Python MCP server.

Generates synthetic /tmp WAVs (guide/dub vocal takes), then exercises the vocal offset
and alignment tools plus async jobs over MCP stdio. Does not require Bitwig to be running.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
BASE = (
    os.environ.get("VOICE_MCP_BASE_URL")
    or os.environ.get("DRUMSMCP_BASE_URL")
    or "http://127.0.0.1:8182"
).rstrip("/")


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


def make_fixtures():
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

    guide = "/tmp/voice-mcp-smoke-guide.wav"
    dub = "/tmp/voice-mcp-smoke-dub.wav"
    sf.write(guide, make_vocal([0, 0, 0, 0, 0]), vsr)
    sf.write(dub, make_vocal([0.35, 0.30, 0.42, 0.38, 0.50]), vsr)
    return guide, dub


async def run():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    guide, dub = make_fixtures()
    params = StdioServerParameters(
        command=str(SERVER_DIR / "run.sh"),
        args=[],
        env={**os.environ},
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
                    "dsp_status",
                    "analyze_vocal_offset",
                    "align_vocal_track",
                    "start_job",
                    "get_job_status",
                ]
            )
            check("tools/list", names == expected, names)

            async def call(name, args):
                res = await session.call_tool(name, args)
                txt = res.content[0].text if res.content else ""
                return res, txt

            res, txt = await call("dsp_status", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            bridge_info = data.get("bridge") if isinstance(data, dict) else None
            bridge_ok = isinstance(bridge_info, dict) and bool(bridge_info.get("ok"))
            check(
                "dsp_status",
                (not res.isError)
                and bool(data.get("ok"))
                and "librosa" in data.get("versions", {})
                and "bridge" in data,
                txt[:400],
            )

            res, txt = await call(
                "analyze_vocal_offset",
                {"guide_wav": guide, "dub_wav": dub, "bpm": 120},
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            off = data.get("offsetMedianMs")
            check(
                "analyze_vocal_offset",
                (not res.isError)
                and isinstance(off, (int, float))
                and 250 <= off <= 550
                and data.get("bpmSource") == "argument",
                txt,
            )
            alignment_id = data.get("alignmentId")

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
                    "output_path": "/tmp/voice-mcp-smoke-aligned.bwmcp",
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            spec_ok = False
            p = Path("/tmp/voice-mcp-smoke-aligned.bwmcp")
            if p.is_file():
                spec = json.loads(p.read_text())
                spec_ok = (
                    spec.get("type") == "audio"
                    and spec.get("preserveFormants") is True
                    and len(spec.get("warps", [])) >= 4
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
                and "samples/drumsmcp" in str(out_path)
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
                        "output_path": "/tmp/voice-mcp-smoke-live.bwmcp",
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
                            "output_path": "/tmp/voice-mcp-smoke-live-tempo.bwmcp",
                        },
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    tp = Path("/tmp/voice-mcp-smoke-live-tempo.bwmcp")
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
