# voice-mcp — Python MCP server for two-take vocal alignment

Standalone stdio `FastMCP` server for aligning a dub vocal take to a guide vocal take. It measures
global offset and phrase drift, builds sparse warp anchors, and renders either:

- a `.bwmcp` audio-warp clip (default) referencing the untouched dub WAV — import it into Bitwig for
  native Elastique rendering with formant preservation, or
- a pitch-preserving WSOLA WAV in Python (`mode="wav"`, not formant-preserving).

Bitwig is optional. `bwmcp` mode queries the live project tempo through the DrumsMCP bridge
(`GET /v1/session`) by default; pass `bpm` and `use_project_tempo=false` to work offline. The HTTP
bridge client is shared with [`bitwig-core-mcp`](../bitwig-core-mcp) via a local path dependency.

## Environment / bootstrap

```sh
cd voice-mcp
uv sync --frozen        # own Python 3.12 venv at .venv from pyproject.toml + uv.lock
./run.sh                # runs server.py (stdio)
```

Keep the sibling `bitwig-core-mcp/` checkout next to this directory when running `uv sync`.

Environment overrides (`VOICE_MCP_*` takes precedence; the legacy `DRUMSMCP_*` names are accepted):

| Variable | Default |
| --- | --- |
| `VOICE_MCP_AUDIO_ROOT` | `~/Bitwig Studio/Projects/New 1/recordings` |
| `VOICE_MCP_DSP_WORK_DIR` | `/tmp/drumsmcp-dsp` |
| `VOICE_MCP_SAMPLES_DIR` | `<project root>/samples/drumsmcp` |
| `VOICE_MCP_BASE_URL` | `http://127.0.0.1:8182` |

## Tools

| Tool | Key behavior |
| --- | --- |
| `dsp_status` | Paths, disk free, installed versions, bridge reachability. |
| `analyze_vocal_offset(guide_wav, dub_wav, max_shift_ms=1500, anchor_step_sec=0.5, bpm?, beat_offset_sec=0.0, include_anchors=false)` | 100 Hz high-pass analysis copy; smoothed RMS-envelope cross-correlation for global lag; constrained MFCC+delta DTW for drift; sparse anchors snapped toward guide onsets. Positive = dub later than guide. When `bpm` is omitted, uses the live Bitwig project tempo from `/v1/session` (`bpmSource: "bitwig_project"`), falling back to a librosa estimate offline. Caches `alignment_id`. |
| `align_vocal_track(guide_wav, dub_wav, mode="bwmcp"\|"wav", output_path?, tightness=1.0, bpm?, beat_offset_sec?, alignment_id?, loop=false, preserve_formants=true, use_project_tempo=true)` | `bwmcp`: audio-warp clip referencing the untouched dub WAV; warp beats are computed against the live Bitwig project tempo from `/v1/session` (`tempoSource: "bitwig_project"`, override with `use_project_tempo=false`). `wav`: pitch-preserving pytsmod WSOLA (not formant-preserving); default output goes to `<project>/samples/drumsmcp/` and any `/tmp` output path is refused because Bitwig references WAV paths on disk. `tightness` 1 = full DTW, 0 = global offset only. |
| `start_job(operation, parameters)` | Async wrapper for `analyze_vocal_offset` and `align_vocal_track`. |
| `get_job_status(job_id, wait_seconds=0)` | Poll a job; optional blocking wait up to 60 s. |

## Importing the `.bwmcp` into Bitwig

`align_vocal_track(mode="bwmcp")` returns `outputFile`. Import that file into an audio track with a
Bitwig MCP server, for example `drum-mcp`:

```text
import_clip(track_name="Audio 2", slot=2, path="/path/to/aligned_dub.bwmcp")
```

Bitwig then renders the warp markers natively with Elastique and formant preservation. The dub WAV
must remain on disk because Bitwig stores a path reference to it.

## Artifacts

- `WORK_DIR/alignment/<alignmentId>.json` — cached analysis anchors and warps.
- `<output_path>` or `WORK_DIR/alignment/<alignmentId>/aligned_dub.bwmcp` — default `.bwmcp` output.
- `<project root>/samples/drumsmcp/<dub>_aligned_<alignmentId>.wav` — default WAV output.

## Accuracy / limitations

- Vocal DTW anchors are sampled along the path and blended by `tightness`; 0.5-0.75 is usually more
  natural than 1.0 on sustained vowels.
- `mode="wav"` is pitch-preserving but not formant-preserving; prefer `mode="bwmcp"` when Bitwig is
  available.

## Tests

```sh
.venv/bin/python test/smoke.py
```

The smoke test generates synthetic guide/dub WAVs in `/tmp` and exercises all five tools over MCP
stdio. It does not require Bitwig to be running; when the bridge is reachable it also checks live
project-tempo coupling (and restores the original project tempo).
