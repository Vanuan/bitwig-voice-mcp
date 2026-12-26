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

The server is live-project-first and Bitwig-config-driven: on every path-dependent call it reads `GET /v1/project` (name + modified), discovers project/library/sound-content roots from Bitwig's `*.prefs`, and uses `tempfile`/`platformdirs` for scratch/caches. Static env vars are optional overrides only; there is no `*_AUDIO_ROOT` override and no CWD fallback. Relative inputs resolve strictly in order: `recordings/` -> `samples/` -> `samples/drumsmcp/` -> project dir -> discovered library/sound-content roots. For offline work (bridge down), pass absolute inputs under a configured `BITWIG_ASSET_ROOTS` folder or set `BITWIG_PROJECT_OVERRIDE`.

Optional environment overrides (`VOICE_MCP_*` takes precedence; legacy `DRUMSMCP_*` names are accepted; none are required for normal operation):

| Variable | Default |
| --- | --- |
| `BITWIG_CONFIG_DIR` | OS-standard Bitwig config dir (discovered from platform defaults) |
| `BITWIG_PROJECTS_ROOTS` | unset — project roots discovered from Bitwig `*.prefs` |
| `BITWIG_ASSET_ROOTS` | unset — uses discovered Bitwig library/sound-content roots |
| `BITWIG_PROJECT_OVERRIDE` | unset (headless project dir or `.bwproject`) |
| `VOICE_MCP_WORK_DIR` / `VOICE_MCP_DSP_WORK_DIR` | platform temp dir + `/drumsmcp-dsp` |
| `VOICE_MCP_SAMPLES_DIR` / `BITWIG_MANAGED_SAMPLES_DIR` | `<current project>/samples/drumsmcp` (persistent WAV output; platform data fallback) |
| `BITWIG_OUTPUT_ROOTS` | unset (optional extra output allowlist) |
| `VOICE_MCP_BASE_URL` | `http://127.0.0.1:8182` |

## Tools

| Tool | Key behavior |
| --- | --- |
| `capabilities` | Advertise `bitwig-mcp-core/v0` capabilities including `media`, plus DSP/async/audio-warp/verification extensions. |
| `dsp_status` | Paths, disk free, installed versions, bridge reachability. |
| `get_project` | Same project binding contract as `bitwig-core-mcp` (`projectBinding`, `path`, `projectDir`, `recordingsDir`, `samplesDir`, `managedSamplesDir`, `bitwigRoots`). |
| `list_audio_files(scope, pattern?, sort?, limit?, include_metadata?, subdir?, recursive?, extensions?)` | Read-only audio discovery under `project`/`recordings`/`samples`/`assets` with `fileId` handles and header-only `soundfile.info` metadata. |
| `analyze_vocal_offset(guide_wav?, dub_wav?, ..., vad_top_db=35.0, guide_file_ref?, dub_file_ref?)` | 100 Hz high-pass analysis copy; smoothed RMS-envelope cross-correlation for global lag; shared-VAD phrase gating then constrained MFCC+delta DTW per phrase; anchors snapped toward guide onsets and filtered by coarse-offset drift, implied stretch ratio, and minimum spacing. Positive = dub later than guide. `vad_top_db` controls the activity gate (lower it for noisy references/takes). Returns `anchorFiltering`, `anchorCountRaw`, `driftMsAfterFilter`, and `skipped_divergent_regions: [{start_sec, end_sec, reason}]`. When `bpm` is omitted, uses the live Bitwig project tempo from `/v1/session` (`bpmSource: "bitwig_project"`), falling back to a librosa estimate offline. Caches `alignment_id` (schema v2; legacy cached v1 artifacts are migrated/filtered on load). |
| `align_vocal_track(guide_wav?, dub_wav?, mode="bwmcp"\|"wav", output_path?, tightness=1.0, bpm?, beat_offset_sec?, ..., alignment_id?, loop=false, preserve_formants=true, use_project_tempo=true, overwrite=false, guide_file_ref?, dub_file_ref?)` | `bwmcp`: audio-warp clip referencing the untouched dub WAV via an absolute persistent `samplePath` (temporary/`/tmp` source or output paths are refused; source must be in the project or `BITWIG_ASSET_ROOTS`); warp beats use live Bitwig project tempo from `/v1/session` (`tempoSource: "bitwig_project"`, override with `use_project_tempo=false`). `wav`: pitch-preserving pytsmod WSOLA (not formant-preserving); default output goes to `<project>/samples/drumsmcp/` and any `/tmp` output path is refused because Bitwig references WAV paths on disk. `tightness` 1 = full DTW, 0 = global offset only. Reuses filtered/cached anchors by `alignment_id`. |
| `suggest_comp_splits(wav_path?, file_ref?, start_sec?, end_sec?, bpm?, beat_offset_sec?, beat_offset?, warps?, clip_start_beat?, vad_top_db?, min_silence_sec?, min_dip_db?, min_split_spacing_sec?, max_candidates?, include_phrases?)` | Analyze a vocal take for natural comp split points: silent gaps (RMS threshold + gap closing), energy-dip word/syllable endings before onsets, RMS dips, and consonant-boundary valleys classified by high-band onset ratio. Maps seconds to beats through `warps=[{beat,seconds},...]` (take event warp map) or BPM/project tempo; `clip_start_beat` adds `localBeat` values. Returns `phrases`, `silences`, time-sorted `candidates` (`type`, `confidence`, `reason`, `timeSec`, `beat`/`localBeat`), and `recommendedSplits`/`recommendedBeats`/`recommendedLocalBeats`. |
| `suggest_take_comp_splits(track_name?, track_index?, clip_index?, arranger_selected=false, take?/take_index?/take_list_index?/region_index?, ...)` | Bitwig-aware wrapper: reads `/v1/5.2/arranger/clip/comp/regions`, selects the take (or the take of `region_index`), uses its source file + warp map, and returns the same split-point analysis plus `bitwigTake` metadata and current `compRegions`; `recommendedLocalBeats` feed directly into bitwig-core-mcp `comp_split(local_beats=...)`. |
| `measure_comp_takes(track_name?, track_index?, clip_index?, arranger_selected=false, reference_track_name?, reference_track_index?, reference_clip_index?, reference_event_index?, reference_wav?, reference_file_ref?, reference_start_sec?, bpm?, take?, max_shift_ms?, anchor_step_sec?, max_local_drift_ms?, min/max_stretch_ratio?, vad_pad_sec?, vad_top_db=25.0, include_regions?, include_splits?, include_anchors?, split_options?)` | Comping measurement workflow: reads the target comp clip (`/v1/5.2/arranger/clip/comp/regions`) and a reference Arrangement clip (`/v1/5.2/clip/audio-events`) or WAV section, maps take windows using each take's `startBeat`/`khoBeat`/`warps` and the reference event mapping, and measures lag with activity-filtered DTW anchors. Returns per-take `offsetMs`/`lagBeats`/`suggestedOffsetBeats` (+ RMS `levelDeltaDb`/`suggestedGainDb`/`suggestedGainLinear`/`suggestedRegionGain`), per-region `suggestedOffsetBeats`/`offsetDeltaBeats` derived from anchors in the region's reference-time window, and reference-derived shared `splitSuggestions` (`recommendedLocalBeats`, candidates, phrases, `silenceGaps`). `suggestedRegionGain` is ready for `comp_edit_region(gain=...)` (cube-root-linear domain 0..2; linear = `gain³`, dB = `60*log10(gain)`). `offsetMs > 0` = take arrives late; positive comp Offset delays content, so `suggestedOffsetBeats = -lagBeats`. Long-running; runnable via `start_job(operation="measure_comp_takes", ...)`. |
| `start_job(operation, parameters)` | Async wrapper for `analyze_vocal_offset`, `align_vocal_track`, and `measure_comp_takes`. |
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
