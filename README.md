# Gameplay Clipper

Gameplay Clipper v0.2 turns a local recording into vertical Shorts for human review. It proposes action, audio, and dialogue windows, adds timed captions, and exports 1080 × 1920 MP4s with representative frames and draft metadata. Analysis, transcription, optional LM Studio scoring, and FFmpeg rendering run locally. The workflow does not publish uploads.

## Quickstart

Requires Python 3.11 and FFmpeg on `PATH`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -u .\clipper_v02.py "path\to\gameplay.mp4" --out runs\demo --clips 5 --transcribe
```

One-command runners create the environment on first use and open the output folder:

```powershell
.\runme-windows.ps1 "C:\path\to\gameplay.mp4" -Clips 5          # Windows (add -AnalyzeOnly to skip rendering)
```

```bash
./runme-macos.sh "/path/to/gameplay.mp4" --clips 5              # macOS (needs: brew install ffmpeg python@3.11)
```

Licensed under MIT. Sample outputs are not included in the repository.

Use the [Windows runbook](RUNBOOK.md) for setup, commands, feedback, and recovery. `clipper_v02.py` is the new entry point. `clipper.py` is the original v0.1 fixed-window baseline.

## v0.1 source audit

- OpenCV seeks to sampled frames for motion and frame-change measurements. FFmpeg extracts audio for an RMS series, and PySceneDetect identifies cuts. All three contribute to an activity score. Scene cuts add a small score boost and do not determine boundaries.
- Each accepted activity peak gets 16 seconds before and 19 seconds after by default. The speech path creates a 35-second window starting near every third transcript segment. The legacy transcript join includes entire segments that touch the window, so it can include words outside the clip. Both source pools use the same overlap filter at selection.
- The prior ranked result had 323 transcript segments and the same five timestamps as the basic run. The saved reasons show that Qwen explicitly returned zero for those clips, including a clip with only “Sorry!” and others with fragmented context. The old prompt includes a `0.0` example. Its 70% activity or density blend favors large activity scores, and a failed or missing score switches back to the unblended heuristic. Very high speech scores could still outrank the top blended activity results. The per-candidate raw responses from that execution were never written to the output folder.
- The old renderer exports gameplay over a blurred portrait background at 540 × 960, with an optional center crop. It produces a CSV, plot, highlights, MP4s, and an optional transcript. Rendering prints errors to the terminal. Restarting performs analysis again.

## v0.2 approach and review

- Visual motion and relative change, audio energy and sudden rises, and timed speech all produce candidates. Boundary search looks around event onset and resolution for scene cuts, pauses, and sentence edges. Default minimum is 15 seconds, preferred target 35 seconds, preferred upper bound 55 seconds, and hard maximum 90 seconds. The report identifies clips whose bounds cut a recognized sentence.
- The LM Studio shortlist reserves space for dialogue candidates. A dialogue score can drive selection even during low motion. Ratings of 50 or above require ordered, verifiable setup and payoff quotes. Raw requests, responses, errors, and token counts when available are recorded under `rankings/`. Candidate explanations and overlap decisions are saved to `candidates.json`.
- The rendering template fits all gameplay inside a portrait frame over a dark blur, with captions in the lower safe area. A representative frame from the footage becomes a thumbnail and can optionally open the clip. Headlines and titles use spoken text or a detected event label. Check captions against the audio, verify that the quoted text fits the moment, and review the final edits before publishing.
- The original v0.1 results remain in `results-basic/` and `results/`. The v0.2 sample outputs are in `results-v02/`.

## Sample verification

On the 14-minute, 50-second sample, v0.2 generated 149 candidates and rendered five new time ranges lasting 17.76–30.13 seconds. The selection includes two action moments, two audio-led moments, and one dialogue clip with low motion. All five exports decoded with H.264 video and AAC audio. Caption cues fell within the clip timelines, and no selected ending crossed a detected sentence. Whisper still produces rough phrases in this recording, so the captions and suggested titles need an editorial pass before publication.

Qwen returned 21 usable scores. Three replies failed transcript-quote validation and are preserved with their errors. Approval-only rendering and repeat-render cache reuse were exercised separately, leaving the sample ready for your ratings.

Run regression tests with `\.venv`'s Python from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_clipper_v02
```
