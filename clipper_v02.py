"""Gameplay Clipper v0.2, with resumable analysis and an independent render stage."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

import clipper as baseline
from boundaries import SOURCES, Durations, propose, select
from clipper_io import output_lock, read_json, write_json
from publishing import render
from ranking import rate_candidates


FEEDBACK_VALUES = ('publishable', 'needs-editing', 'reject')


def clip_counts(config, cli_limit):
    if not isinstance(config, dict) or set(config) - {'clips', 'source_targets'}:
        raise ValueError('Config must be a JSON object using only clips and source_targets')
    configured_limit = config.get('clips', 5)
    if type(configured_limit) is not int or configured_limit < 1:
        raise ValueError('Config clips must be a positive integer')
    limit = configured_limit if cli_limit is None else cli_limit
    targets = config.get('source_targets')
    if 'source_targets' not in config:
        return limit, None
    if not isinstance(targets, dict) or not targets or set(targets) - set(SOURCES):
        raise ValueError('source_targets must specify at least one of action, dialogue, or audio')
    if any(type(value) is not int or value < 0 for value in targets.values()):
        raise ValueError('Source targets must be non-negative integers')
    if sum(targets.values()) > limit:
        raise ValueError('Source targets must add up to no more than the total clip limit')
    return limit, {source: targets.get(source, 0) for source in SOURCES}


def arguments():
    parser = argparse.ArgumentParser(description='Create reviewable Shorts on this PC')
    parser.add_argument('video', type=Path, nargs='?', help='Input video. Render-only can use the recorded source.')
    parser.add_argument('--out', type=Path, default=Path('output-v02'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--analyze-only', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    mode.add_argument('--rate', nargs=2, metavar=('CANDIDATE_ID', 'RATING'))
    mode.add_argument('--validate-env', action='store_true')
    parser.add_argument('--config', type=Path, help='JSON file with the total clip limit and optional source targets')
    parser.add_argument('--clips', type=int, help='Maximum clips, overriding the config or default of 5')
    parser.add_argument('--interval', type=float, default=.5)
    parser.add_argument('--threshold', type=float, default=.35)
    parser.add_argument('--min-duration', type=float, default=15)
    parser.add_argument('--preferred-duration', type=float, default=35)
    parser.add_argument('--preferred-max-duration', type=float, default=55)
    parser.add_argument('--max-duration', type=float, default=90)
    parser.add_argument('--no-scenes', action='store_true')
    parser.add_argument('--transcribe', action='store_true')
    parser.add_argument('--whisper-model', default='base')
    parser.add_argument('--llm', action='store_true')
    parser.add_argument('--lm-url', default='http://localhost:1235/v1')
    parser.add_argument('--lm-model', default='')
    parser.add_argument('--lm-candidates', type=int, default=24)
    parser.add_argument('--lm-timeout', type=float, default=45)
    parser.add_argument('--lm-retries', type=int, default=1)
    parser.add_argument('--hook-intro', type=float, default=0, help='Seconds to hold a representative frame, up to 3')
    parser.add_argument('--hook-headline', action='store_true')
    parser.add_argument('--no-captions', action='store_true', help='Keep the caption sidecar without burning it into the video')
    parser.add_argument('--render-timeout', type=float, default=600, help='Seconds allowed per FFmpeg call')
    parser.add_argument('--rerender', action='store_true', help='Replace matching renders using the saved analysis')
    parser.add_argument('--approved-only', action='store_true', help='Render candidates rated publishable')
    args = parser.parse_args()
    try:
        config = read_json(args.config) if args.config is not None else {}
        args.clips, args.source_targets = clip_counts(config, args.clips)
    except (OSError, ValueError) as error:
        parser.error(f'Invalid clip configuration: {error}')
    numeric = (args.interval, args.threshold, args.min_duration, args.preferred_duration, args.preferred_max_duration,
               args.max_duration, args.lm_timeout, args.hook_intro, args.render_timeout)
    if not all(math.isfinite(value) for value in numeric):
        parser.error('Numeric options must be finite')
    if not 0 < args.min_duration <= args.preferred_duration <= args.preferred_max_duration <= args.max_duration:
        parser.error('Expected 0 < min-duration <= preferred-duration <= preferred-max-duration <= max-duration')
    if args.interval <= 0 or args.clips < 1 or not 0 <= args.threshold <= 1:
        parser.error('Invalid sampling or candidate settings')
    if args.lm_candidates < 1 or args.lm_retries < 0 or min(args.render_timeout, args.lm_timeout) <= 0:
        parser.error('Invalid retry, timeout, or shortlist settings')
    if not 0 <= args.hook_intro <= 3:
        parser.error('Expected a hook-intro from 0 to 3 seconds')
    if args.llm and not args.transcribe and not args.validate_env:
        parser.error('--llm requires --transcribe')
    if args.approved_only and not args.render_only:
        parser.error('--approved-only requires --render-only')
    if args.rate and args.rate[1] not in FEEDBACK_VALUES:
        parser.error(f'Rating must be one of {", ".join(FEEDBACK_VALUES)}')
    if args.video is None and not (args.render_only or args.rate or args.validate_env):
        parser.error('Provide a path to the input video')
    return args


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def stage(out, report, name):
    started = time.monotonic()
    entry = {'status': 'running', 'started_at': now()}
    report['stages'][name] = entry
    write_json(out / 'run_report.json', report)
    print(name.replace('_', ' ').capitalize() + ' ...', flush=True)
    try:
        yield entry
        if entry['status'] == 'running':
            entry['status'] = 'complete'
    except BaseException as error:
        entry.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        entry['seconds'] = round(time.monotonic() - started, 2)
        write_json(out / 'run_report.json', report)


def require_tools(args):
    for executable in ('ffmpeg', 'ffprobe'):
        if not shutil.which(executable):
            raise ValueError(f'{executable} is missing from PATH')
    for enabled, dependency in ((args.transcribe, 'faster_whisper'), (args.llm, 'requests')):
        if enabled and importlib.util.find_spec(dependency) is None:
            raise ValueError(f'Missing Python package {dependency}. See RUNBOOK.md.')


def source_fingerprint(video):
    path = video.resolve(strict=True)
    info = path.stat()
    return {'path': str(path), 'size': info.st_size, 'mtime_ns': info.st_mtime_ns}


def load_source(video, cache):
    manifest = cache / 'source.json'
    saved = read_json(manifest) if manifest.is_file() else None
    if video is None:
        if saved is None:
            raise ValueError('This run has no saved source. Analyze a video first.')
        video = Path(saved['fingerprint']['path'])
    actual = source_fingerprint(video)
    if saved is not None:
        if saved['fingerprint'] != actual:
            raise ValueError('This output folder belongs to a different or modified source. Choose a new --out folder.')
        return saved
    data = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type',
                                    '-of', 'json', str(video.resolve())], timeout=30, text=True, encoding='utf-8')
    probe = json.loads(data)
    duration = float(probe['format']['duration'])
    if not math.isfinite(duration) or duration <= 0 or not any(s['codec_type'] == 'video' for s in probe['streams']):
        raise ValueError('Expected a video stream with a positive duration')
    saved = {'fingerprint': actual, 'duration': duration,
             'has_audio': any(s['codec_type'] == 'audio' for s in probe['streams'])}
    write_json(manifest, saved)
    return saved


def measure(video, duration, cache, interval, no_scenes, entry):
    motion_cache = cache / f'motion-{interval.hex()}.npz'
    if motion_cache.is_file():
        with np.load(motion_cache) as saved:
            motion, change, audio = (saved[name] for name in ('motion', 'change', 'audio'))
        entry['samples_cached'] = True
    else:
        motion, change = baseline.visual_series(video, duration, interval)
        audio = baseline.audio_series(video, duration, interval)
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as temporary:
            path = Path(temporary.name)
        try:
            np.savez_compressed(path, motion=motion, change=change, audio=audio)
            path.replace(motion_cache)
        finally:
            path.unlink(missing_ok=True)
        entry['samples_cached'] = False

    scene_cache = cache / 'scene_times.json'
    if no_scenes:
        scenes = []
    elif scene_cache.is_file():
        scenes = read_json(scene_cache)
        entry['scenes_cached'] = True
    else:
        from scenedetect import ContentDetector, detect

        print('Detecting scene cuts ...', flush=True)
        detected = detect(str(video), ContentDetector(threshold=30.0, min_scene_len='1s'), show_progress=False)
        scenes = [float(start.seconds if hasattr(start, 'seconds') else start.get_seconds()) for start, _ in detected[1:]]
        write_json(scene_cache, scenes)
        entry['scenes_cached'] = False
    scores, parts = baseline.compute_scores(motion, change, audio, scenes, interval)
    lookback = max(2, round(8 / interval))
    energy = parts['audio']
    prior = np.array([np.mean(energy[max(0, i - lookback):i]) if i else energy[0] for i in range(len(energy))])
    parts['audio_rise'] = np.clip(energy - prior, 0, 1)
    entry['scene_cuts'] = len(scenes)
    entry['audio_has_signal'] = bool(np.any(audio))
    return scores, parts, scenes


def transcript(video, cache, model_name, entry):
    from faster_whisper import WhisperModel

    key = hashlib.sha256(model_name.encode()).hexdigest()[:16]
    saved = cache / f'whisper-words-{key}.json'
    entry.update(model=model_name, device='cpu', compute_type='int8', cached=saved.is_file())
    if saved.is_file():
        return read_json(saved)
    model = WhisperModel(model_name, device='cpu', compute_type='int8')
    segments, info = model.transcribe(str(video), beam_size=3, vad_filter=True, word_timestamps=True)
    result = [{'start': round(float(segment.start), 3), 'end': round(float(segment.end), 3), 'text': segment.text.strip(),
               'words': [{'start': round(float(word.start), 3), 'end': round(float(word.end), 3), 'text': word.word.strip()}
                         for word in segment.words or []]} for segment in segments if segment.text.strip()]
    entry['language'] = info.language
    write_json(saved, result)
    return result


def record_feedback(out, candidate_id, rating):
    if not (out / 'candidates.json').is_file():
        raise ValueError('Analyze a video before rating candidates')
    options = read_json(out / 'candidates.json')
    if candidate_id not in {item['id'] for item in options}:
        raise ValueError(f'Unknown candidate ID: {candidate_id}')
    path = out / 'feedback.json'
    feedback = read_json(path) if path.is_file() else {}
    feedback[candidate_id] = {'rating': rating, 'updated_at': now()}
    write_json(path, feedback)
    print(f'{candidate_id} rated {rating}')


def render_selection(out, approved_only):
    selected = read_json(out / 'highlights.json')
    if not approved_only:
        return selected
    path = out / 'feedback.json'
    feedback = read_json(path) if path.is_file() else {}
    approved_ids = {key for key, value in feedback.items() if value['rating'] == 'publishable'}
    selected_by_id = {item['id']: item for item in selected}
    wanted = [item for item in read_json(out / 'candidates.json') if item['id'] in approved_ids]
    next_number = max((item['clip_number'] for item in selected), default=0) + 1
    existing_numbers = [item['clip_number'] for item in selected]
    registry = out / '.cache' / 'approved_numbers.json'
    numbers = read_json(registry) if registry.is_file() else {}
    for item in wanted:
        if item['id'] in selected_by_id:
            item['clip_number'] = selected_by_id[item['id']]['clip_number']
        else:
            prior = numbers.get(item['id'])
            if prior is None or prior in existing_numbers:
                prior = max([next_number - 1, *numbers.values()]) + 1
                numbers[item['id']] = prior
            item['clip_number'] = prior
    if not wanted:
        raise ValueError('No candidates are rated publishable. Record feedback first.')
    write_json(registry, numbers)
    return sorted(wanted, key=lambda item: item['clip_number'])


def analyze(args, out, cache, report, source):
    video, duration = source['fingerprint']['path'], source['duration']
    print(f'Video duration: {duration:.1f}s', flush=True)
    with stage(out, report, 'activity_analysis') as entry:
        scores, parts, scenes = measure(video, duration, cache, args.interval, args.no_scenes, entry)
        with (out / 'activity.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['time_seconds', 'score', *parts])
            for index, score in enumerate(scores):
                writer.writerow([round(index * args.interval, 3), round(float(score), 4),
                                 *(round(float(value[index]), 4) for value in parts.values())])

    segments = []
    with stage(out, report, 'transcription') as entry:
        if args.transcribe and source['has_audio']:
            segments = transcript(video, cache, args.whisper_model, entry)
        else:
            entry.update(status='skipped', reason='Transcription disabled' if not args.transcribe else 'No audio stream')
        entry['segments'] = len(segments)
        write_json(out / 'transcript.json', segments)

    with stage(out, report, 'candidate_generation') as entry:
        limits = Durations(args.min_duration, args.preferred_duration, args.preferred_max_duration, args.max_duration)
        candidates = propose(parts, parts['audio_rise'], scenes, segments, duration, args.interval,
                             limits, args.threshold, args.clips, allow_action_fallback=args.source_targets is None)
        entry['counts'] = {key: sum(item['source'] == key for item in candidates) for key in ('action', 'audio', 'dialogue')}
        write_json(out / 'candidates.json', candidates)

    if args.llm:
        with stage(out, report, 'lm_ranking') as entry:
            entry.update(rate_candidates(candidates, out, args.lm_url, args.lm_model, args.lm_candidates,
                                         args.lm_timeout, args.lm_retries))
            if entry['failed']:
                entry['status'] = 'complete_with_errors'

    with stage(out, report, 'selection') as entry:
        selected = select(candidates, args.clips, args.source_targets)
        if args.source_targets is not None:
            counts = {source: sum(item['source'] == source for item in selected) for source in SOURCES}
            shortfall = {source: target - counts[source] for source, target in args.source_targets.items()}
            entry['source_targets'] = args.source_targets
            entry['selected_by_source'] = counts
            entry['shortfall_by_source'] = shortfall
            print('Selected clips by source: ' + ', '.join(f'{source} {counts[source]}/{target}'
                                                           for source, target in args.source_targets.items()), flush=True)
        for index, item in enumerate(selected, 1):
            item['clip_number'] = index
        write_json(out / 'candidates.json', candidates)
        write_json(out / 'highlights.json', selected)
        baseline.chart(scores, selected, args.interval, out)
        entry['selected'] = [{key: item[key] for key in ('id', 'source', 'start', 'end', 'end_cuts_sentence', 'selection')}
                             for item in selected]
    return selected, segments


def validate_environment(args):
    require_tools(args)
    print(f'Python {sys.version.split()[0]}')
    for exe in ('ffmpeg', 'ffprobe'):
        version = subprocess.check_output([exe, '-version'], text=True, timeout=15).splitlines()[0]
        print(version)
    filters = subprocess.check_output(['ffmpeg', '-hide_banner', '-filters'], text=True, timeout=15)
    if not any(line.split()[1:2] == ['ass'] for line in filters.splitlines()):
        raise ValueError('FFmpeg has no ASS caption filter. Install the full build from RUNBOOK.md.')
    if args.llm:
        import requests

        try:
            response = requests.get(args.lm_url.rstrip('/') + '/models', timeout=min(10, args.lm_timeout))
            response.raise_for_status()
            identifiers = [model['id'] for model in response.json().get('data', [])]
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            raise ValueError(f'LM Studio endpoint check failed: {error}') from error
        if not identifiers or (args.lm_model and args.lm_model not in identifiers):
            raise ValueError('LM Studio did not advertise the requested model. Check lms ps.')
        print(f'LM Studio endpoint reachable. Advertised models: {", ".join(identifiers)}')
    return 0


def run_pipeline(args, out):
    cache = out / '.cache'
    source = load_source(args.video, cache)
    report_path = out / 'run_report.json'
    previous = read_json(report_path) if report_path.is_file() else {}
    report = previous.copy() if args.render_only and previous else {'schema_version': 2, 'stages': {}}
    if previous:
        past = {key: previous.get(key) for key in ('status', 'last_started_at', 'last_finished_at', 'last_seconds')}
        past['stages'] = {name: {'status': entry['status'], 'seconds': entry.get('seconds')}
                          for name, entry in previous['stages'].items()}
        report['previous_runs'] = [*previous.get('previous_runs', [])[-19:], past]
    report.pop('error', None)
    report.pop('last_finished_at', None)
    report.pop('last_seconds', None)
    report.update(source=source, last_started_at=now(), status='running')
    if not args.render_only:
        report['analysis_options'] = {name: getattr(args, name) for name in (
            'clips', 'source_targets', 'interval', 'threshold', 'min_duration', 'preferred_duration', 'preferred_max_duration',
            'max_duration', 'no_scenes', 'transcribe', 'whisper_model', 'llm', 'lm_url', 'lm_model',
            'lm_candidates', 'lm_timeout', 'lm_retries')}
    started = time.monotonic()
    try:
        if args.render_only:
            selected = render_selection(out, args.approved_only)
            segments = read_json(out / 'transcript.json')
        else:
            selected, segments = analyze(args, out, cache, report, source)
        failed = 0
        if not args.analyze_only:
            with stage(out, report, 'rendering') as entry:
                entry['options'] = {'approved_only': args.approved_only, 'hook_intro': args.hook_intro,
                                    'hook_headline': args.hook_headline, 'burn_captions': not args.no_captions}
                entry['clips'] = render(Path(source['fingerprint']['path']), selected, segments, out, source,
                                        intro=args.hook_intro, headline=args.hook_headline,
                                        burn_captions=not args.no_captions, timeout=args.render_timeout, force=args.rerender)
                failed = sum(item['status'] == 'failed' for item in entry['clips'])
                if failed:
                    entry['status'] = 'complete_with_errors'
                if not args.render_only and args.source_targets is not None:
                    by_id = {item['id']: item['source'] for item in selected}
                    rendered = [by_id[result['id']] for result in entry['clips'] if result['status'] in ('rendered', 'cached')]
                    entry['rendered_by_source'] = {source: rendered.count(source) for source in SOURCES}
                    entry['shortfall_by_source'] = {source: target - rendered.count(source)
                                                    for source, target in args.source_targets.items()}
        stage_errors = any(entry['status'] == 'complete_with_errors' for entry in report['stages'].values())
        report['status'] = 'complete_with_errors' if stage_errors else 'complete'
        print(f'Done: {len(selected)} candidate(s), {failed} render failure(s). Review {out}', flush=True)
        return int(bool(failed))
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        report['last_finished_at'] = now()
        report['last_seconds'] = round(time.monotonic() - started, 2)
        write_json(report_path, report)


def main():
    try:
        args = arguments()
        if args.validate_env:
            return validate_environment(args)
        out = args.out.resolve()
        if (args.rate or args.render_only) and not out.is_dir():
            raise ValueError('The output folder does not exist. Analyze a video first.')
        with output_lock(out):
            if args.rate:
                record_feedback(out, *args.rate)
                return 0
            require_tools(args)
            return run_pipeline(args, out)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        print(f'Error: {error}', flush=True)
        return 1
    except KeyboardInterrupt:
        print('Interrupted. Rerun with the same source and output folder to reuse completed stages.', flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
