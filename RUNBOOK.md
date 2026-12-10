# Run Gameplay Clipper on Windows

This PC has Python 3.11, FFmpeg, the project's `.venv`, and LM Studio. Start with **Choose a video** for a new run. Use the same output path and settings when you want to resume an existing run.

## 1. Choose a video

Replace the `$video` path and keep the quotes. This block creates a new output path each time.

```powershell
Set-Location 'D:\AgenticAI\gameplay_clipper'
$video = 'C:\Users\Faiza\Downloads\Your New Gameplay Video.mp4'
if (-not (Test-Path -LiteralPath $video -PathType Leaf)) { throw "Video not found: $video" }
$python = '.\.venv\Scripts\python.exe'
$stem = [IO.Path]::GetFileNameWithoutExtension($video)
$out = Join-Path '.\runs' ("${stem}-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
```

## 2. Analyze or generate clips

Pick one command for the run.

| Workflow | PowerShell command |
| --- | --- |
| Analyze without exporting MP4s | `& $python -u .\clipper_v02.py $video --out $out --analyze-only` |
| Generate basic clips | `& $python -u .\clipper_v02.py $video --out $out --clips 5` |
| Generate clips with transcripts and captions | `& $python -u .\clipper_v02.py $video --out $out --clips 5 --transcribe` |

Add `--transcribe` to analyze speech before rendering, or `--no-scenes` to skip the scene scan for a quick test. `--clips 5` is a maximum. For a three-clip run, use `--clips 3`.

### Request a mix of clip types

Edit [clipper-config.json](clipper-config.json) and set `clips` to the total maximum. Set `source_targets.action`, `source_targets.dialogue`, and `source_targets.audio` to the desired counts. The included config requests two action, two dialogue, and one audio-led clip. Pass the file when you want this mix.

```powershell
& $python -u .\clipper_v02.py $video --out $out --config .\clipper-config.json --transcribe
```

Use `--transcribe` for dialogue candidates. Add `--llm --lm-model qwen2.5-3b-instruct` when LM Studio is ready. `audio` refers to a window proposed by an audio peak and can contain speech or action.

The sum of the source targets must fit within `clips`. A count of zero or an omitted source excludes that source. With targets set, the clipper fills as many requested slots as the non-overlapping candidates permit, then prefers the highest combined score among equally full selections. It leaves unfilled slots empty. `run_report.json` records requested, selected, and missing counts by source and separately records the rendered counts. Omit `source_targets` to let all candidates compete for the total limit. An explicit `--clips` overrides the file's total in either mode.

### Add LM Studio ranking

Open LM Studio. Use `lms status` to check the server port and `lms ps` to confirm the model is loaded. Start the server if it is off and load Qwen if it is absent.

```powershell
lms server start --port 1235 --bind 127.0.0.1
lms load qwen2.5-3b-instruct --context-length 4096
```

`lms ls` lists downloaded models. If the model is missing there, download Qwen2.5 3B Instruct in LM Studio. Change `$lmUrl` below if `lms status` shows another port.

```powershell
$lmUrl = 'http://localhost:1235/v1'
(Invoke-RestMethod "$lmUrl/models" -TimeoutSec 10).data | Select-Object id
& $python -u .\clipper_v02.py $video --out $out --clips 5 --transcribe --llm --lm-url $lmUrl --lm-model qwen2.5-3b-instruct
```

Add `--analyze-only` to this command when you want to approve candidates first. Keep LM Studio open until scoring completes. The default shortlist is 24 candidates. Per-request timeout is 45 seconds, with one retry for transport failures. Override these with `--lm-candidates`, `--lm-timeout`, or `--lm-retries`. The clipper records errors, including high scores with missing or unverifiable transcript evidence, and can still render heuristic selections. Run the same command in the same folder to retry failed scores and reuse successful ones.

### Adjust durations and rendering

Use these duration settings together when you want shorter clips, for example `--min-duration 8 --preferred-duration 18 --preferred-max-duration 35 --max-duration 60`. The default values are `15`, `35`, `55`, and `90` seconds. The clipper prefers nearby natural endings and reports any unavoidable recognized sentence cuts.

Add `--hook-headline` for a short text hook, or `--hook-intro 0.6` to lead with the representative frame for six-tenths of a second. The hold adds time to the published clip. Set `--no-captions` to keep SRT sidecars while omitting caption burn-in.

## 3. Review and rate

Open the run folder and play the exported clips. Check the framing, captions, sound, and whether the moment has enough setup and payoff. The order in `highlights.json` matches `clip_01`, `clip_02`, and so on.

```powershell
Invoke-Item -LiteralPath $out
$highlights = Get-Content -LiteralPath (Join-Path $out 'highlights.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$highlights | Format-Table clip_number,id,source,start,end,combined_score,end_cuts_sentence
```

Copy an ID from the table or `candidates.json`. Record one of `publishable`, `needs-editing`, or `reject`. Repeat with a new value to update your rating.

```powershell
$candidateId = $highlights[0].id
& $python .\clipper_v02.py --out $out --rate $candidateId publishable
```

## 4. Render or regenerate from saved analysis

Render the saved highlights. The program reads the stored source path and verifies that the source is unchanged. Keep the source file in place.

```powershell
& $python -u .\clipper_v02.py --out $out --render-only
```

To render only approved candidates, including IDs you approved directly from `candidates.json`, add `--approved-only`. Previously exported files remain in the folder. See `run_report.json` for the files processed by this invocation.

```powershell
& $python -u .\clipper_v02.py --out $out --render-only --approved-only
```

For a new rendering style, pass the desired hook and caption options again. `--rerender` forces regeneration even when the inputs match the saved render. Render-only does not run scene analysis, Whisper, or LM Studio.

```powershell
& $python -u .\clipper_v02.py --out $out --render-only --rerender --hook-headline --hook-intro 0.6
```

### Artifacts in each run

| Artifact | Contents |
| --- | --- |
| `activity.csv`, `activity.png` | Sampled analysis signals and selected time ranges. |
| `transcript.json` | Timed transcript and word timings. Empty for basic mode. |
| `candidates.json`, `highlights.json` | All candidates with evidence, selection decisions, and the final render list. |
| `clips/`, `thumbnails/`, `metadata/`, `captions/` | 1080 × 1920 H.264 MP4s with AAC when available, representative JPEGs, suggested titles and descriptions, and timed SRTs when there is speech. |
| `rankings/` | Optional exact prompts, raw outputs, retry attempts, scores, and errors. |
| `run_report.json`, `feedback.json` | Stage timings, cache use, selection and render results, and any recorded ratings. |
| `.cache/` | Source identity, sampled activity, scene cuts, Whisper results, and approval numbering. |

Resume an interrupted workflow with its original command and `--out`. The run reuses completed measurements, word timings, model scores, and matching renders. Work in progress during interruption can repeat. Each output folder accepts one writer at a time. Start in a new folder for a different or modified video, or to keep alternate selections and their exports side by side.

## Install or repair the environment

Run from the project folder. If `py -3.11 --version` fails and Python Install Manager is installed, run `pymanager install 3.11` first. The pinned package set includes faster-whisper and `requests`. It was tested on Windows x64 with Python 3.11.9 and FFmpeg 9.0.2 full build.

```powershell
Set-Location 'D:\AgenticAI\gameplay_clipper'
py -3.11 --version
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r .\requirements-lock.txt
& $python -m pip check
```

If FFmpeg is missing, install the full build, then open a new PowerShell window to refresh `PATH`.

```powershell
winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
```

Verify the local tools. Whisper defaults to CPU `base` with `int8`. Its weights download on first use and are cached in your user profile. Try `--whisper-model small` if you want to trade CPU time and a larger first download for a larger model.

```powershell
& $python .\clipper_v02.py --validate-env --transcribe --llm
```

## Troubleshoot

| Symptom | What to check |
| --- | --- |
| Video cannot be opened | Check the quoted path with `Test-Path -LiteralPath $video` and try playing the source. |
| FFmpeg or ASS filter is missing | Check `Get-Command ffmpeg, ffprobe` in the same PowerShell window. Use the full FFmpeg build for caption burn-in. |
| Whisper cannot download a model | Check internet access for the first download and retry, or run in basic mode. |
| LM Studio times out or scores fail | Use `lms status` and `lms ps` to check the port and model, then verify `/v1/models`. Inspect the exact response under `rankings/`. Increase `--lm-timeout` if the server is still processing when the timeout fires. |
| A render is missing or fails | Check the per-clip error in `run_report.json`, FFmpeg, available disk space, and the source. Fix the issue and rerun `--render-only` in the same folder. |
| Captions contain a wrong name or phrase | Review the spoken audio, adjust the corresponding timed words in `transcript.json`, and run `--render-only --rerender`. Use a fresh output folder for new transcription or ranking settings. |

## Reproduce the v0.1 baseline

The original entry point still generates fixed windows and 540 × 960 portrait MP4s. Use its original flags and a separate output path.

```powershell
& $python -u .\clipper.py $video --out "$out-v01" --clips 5
& $python -u .\clipper.py $video --out "$out-v01-ranked" --clips 5 --transcribe --llm --lm-url http://localhost:1235/v1 --lm-model qwen2.5-3b-instruct
```
