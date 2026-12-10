"""Render reviewable Shorts, timed captions, representative frames, and metadata."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import time

import cv2
from boundaries import transcript_tokens
from clipper_io import read_json, write_json


LAYOUT = (
    '[0:v]split=2[bg][fg];'
    '[bg]scale=270:480:force_original_aspect_ratio=increase:reset_sar=1,'
    'crop=270:480,boxblur=12:3,scale=1080:1920,eq=brightness=-0.24[back];'
    '[fg]scale=1080:1050:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1[front];'
    '[back][front]overlay=(W-w)/2:(H-h)/2-80,setsar=1,format=yuv420p'
)


def caption_cues(segments, start, end, offset=0):
    cues = []
    group = []
    for word in transcript_tokens(segments, start, end):
        text = word['text'].strip()
        pieces = textwrap.wrap(text, width=28, break_long_words=True, break_on_hyphens=False)
        for piece in pieces:
            first = group[0][0] if group else word['start']
            candidate = ' '.join([part[2] for part in group] + [piece])
            if group and (word['start'] - group[-1][1] > .55 or word['end'] - first > 2.8
                          or len(textwrap.wrap(candidate, width=28)) > 2):
                cues.append(group)
                group = []
            group.append((word['start'], word['end'], piece))
            if re.search(r'[.!?][”\"\')\]]*$', piece) and word['end'] - group[0][0] >= .7:
                cues.append(group)
                group = []
    if group:
        cues.append(group)

    output = []
    for index, group in enumerate(cues):
        begin = max(start, group[0][0])
        next_begin = cues[index + 1][0][0] if index + 1 < len(cues) else end
        finish = min(end, next_begin, max(group[-1][1], begin + .75))
        if finish - begin >= .08:
            output.append({'start': begin - start + offset, 'end': finish - start + offset,
                           'text': '\n'.join(textwrap.wrap(' '.join(part[2] for part in group), width=28))})
    return output


def caption_time(seconds, srt=False):
    scale = 1000 if srt else 100
    total = round(seconds * scale)
    whole, fraction = divmod(total, scale)
    hours, remainder = divmod(whole, 3600)
    minutes, seconds = divmod(remainder, 60)
    if srt:
        return f'{hours:02}:{minutes:02}:{seconds:02},{fraction:03}'
    return f'{hours}:{minutes:02}:{seconds:02}.{fraction:02}'


def write_subtitles(folder, cues, headline, headline_seconds):
    srt = []
    ass = [
        '[Script Info]', 'ScriptType: v4.00+', 'PlayResX: 1080', 'PlayResY: 1920', 'WrapStyle: 0',
        '[V4+ Styles]',
        'Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding',
        'Style: Caption,Arial,55,&H00FFFFFF,&H00FFFFFF,&H00141414,&H80141414,-1,0,0,0,100,100,0,0,1,5,2,2,90,180,370,1',
        'Style: Hook,Arial,59,&H00FFFFFF,&H00FFFFFF,&H00141414,&H80141414,-1,0,0,0,100,100,0,0,1,6,2,8,90,180,165,1',
        '[Events]', 'Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text',
    ]

    def add_event(start, end, style, text):
        safe = text.translate(str.maketrans({'{': '｛', '}': '｝', '\\': '＼'})).replace('\n', r'\N')
        ass.append(f'Dialogue: 0,{caption_time(start)},{caption_time(end)},{style},,0,0,0,,{safe}')

    for index, cue in enumerate(cues, 1):
        start, end = cue['start'], cue['end']
        add_event(start, end, 'Caption', cue['text'])
        srt.extend([str(index), f'{caption_time(start, True)} --> {caption_time(end, True)}', cue['text'], ''])
    if headline:
        add_event(0, headline_seconds, 'Hook', '\n'.join(textwrap.wrap(headline, width=25)))
    (folder / 'overlay.ass').write_text('\n'.join(ass) + '\n', encoding='utf-8')
    (folder / 'captions.srt').write_text('\n'.join(srt) + ('\n' if srt else ''), encoding='utf-8')


def representative_frame(video, item):
    start, end, peak = item['start'], item['end'], item['peak']
    duration = end - start
    times = [min(end - .05, max(start, peak)), *(start + duration * fraction for fraction in (.2, .4, .6, .8))]
    video_capture = cv2.VideoCapture(str(video))
    best = (float('-inf'), max(start, times[0]))
    try:
        for timestamp in times:
            video_capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = video_capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())
            if not 16 < brightness < 240:
                continue
            sharpness = min(1, float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 1000)
            contrast = min(1, float(gray.std()) / 60)
            distance = abs(timestamp - peak) / max(1, duration)
            best = max(best, (.45 * sharpness + .4 * contrast - .22 * distance, timestamp))
    finally:
        video_capture.release()
    return round(best[1], 3)


def editorial_text(video, item):
    quote = item.get('speech_evidence', {}).get('setup', '').strip()
    if not 12 <= len(quote) <= 69:
        quote = ''
    source_label = {'action': 'Gameplay action highlight', 'audio': 'Sudden gameplay audio peak',
                    'dialogue': 'Gameplay dialogue highlight'}[item['source']]
    title = f'“{quote}”' if quote else f'{Path(video).stem[:67]} | {source_label}'
    if len(title) > 100:
        title = title[:97] + '...'
    description = f"{source_label.capitalize()} from {Path(video).stem}. Source footage {item['start']:.1f}–{item['end']:.1f}s."
    if quote:
        description += f' Featured line from the transcript: “{quote}”'
    return title, description + '\n\n#Shorts #Gameplay', quote or source_label


def ffmpeg(arguments, directory, timeout):
    completed = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', *arguments],
                               cwd=directory, capture_output=True, text=True, encoding='utf-8', errors='replace',
                               timeout=timeout)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip()[-2400:] or f'FFmpeg exited with {completed.returncode}')


def render(video, items, segments, out, source_info, *, intro=0, headline=False, burn_captions=True, timeout=600, force=False):
    results = []
    for item in items:
        started = time.monotonic()
        name = f"clip_{item['clip_number']:02d}"
        files = {'video': out / 'clips' / f'{name}.mp4', 'thumbnail': out / 'thumbnails' / f'{name}.jpg',
                 'metadata': out / 'metadata' / f'{name}.json', 'captions': out / 'captions' / f'{name}.srt'}
        result = {'id': item['id'], 'clip': name, 'status': 'failed'}
        try:
            cues = caption_cues(segments, item['start'], item['end'], intro)
            title, description, hook = editorial_text(video, item)
            timing = {key: item[key] for key in ('id', 'start', 'end', 'peak')}
            signature = hashlib.sha256(json.dumps([2, source_info, timing, title, description, hook, cues, intro,
                                                  headline, burn_captions], sort_keys=True).encode()).hexdigest()
            required = [files['video'], files['thumbnail'], files['metadata']]
            if cues:
                required.append(files['captions'])
            if not force and all(path.is_file() and path.stat().st_size for path in required):
                metadata = read_json(files['metadata'])
                if metadata.get('render_signature') == signature:
                    result['status'] = 'cached'
                    continue
            for path in required:
                path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='render-', dir=out) as temporary:
                folder = Path(temporary)
                frame = representative_frame(video, item)
                ffmpeg(['-ss', str(frame), '-i', str(video), '-filter_complex_threads', '2',
                        '-filter_complex', LAYOUT + '[v]', '-map', '[v]', '-frames:v', '1', '-q:v', '3',
                        'thumbnail.jpg'], folder, timeout)
                duration = round(item['end'] - item['start'], 3)
                write_subtitles(folder, cues if burn_captions else [], hook if headline else '', min(duration + intro, max(2.5, intro)))
                filters = LAYOUT + f',fps=30,trim=duration={duration},setpts=PTS-STARTPTS'
                args = ['-ss', str(item['start']), '-i', str(video)]
                if intro:
                    args += ['-loop', '1', '-framerate', '30', '-i', 'thumbnail.jpg']
                    filters += (f'[game];[1:v]trim=duration={intro},setsar=1,format=yuv420p,setpts=PTS-STARTPTS[still];'
                                '[still][game]concat=n=2:v=1:a=0')
                if (burn_captions and cues) or headline:
                    filters += ',ass=overlay.ass'
                args += ['-filter_complex_threads', '2', '-filter_complex', filters + '[v]', '-map', '[v]', '-map', '0:a:0?']
                if intro and source_info['has_audio']:
                    args += ['-af', f'atrim=duration={duration},asetpts=PTS-STARTPTS,adelay={round(intro * 1000)}:all=1']
                args += ['-t', str(round(duration + intro, 3)), '-c:v', 'libx264', '-threads:v', '4', '-preset', 'veryfast',
                         '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k',
                         '-movflags', '+faststart', 'clip.mp4']
                ffmpeg(args, folder, timeout)
                if cues:
                    # The editing sidecar is available even when burn-in is disabled.
                    write_subtitles(folder, cues, '', 0)
                    (folder / 'captions.srt').replace(files['captions'])
                elif files['captions'].is_file():
                    files['captions'].unlink()
                (folder / 'thumbnail.jpg').replace(files['thumbnail'])
                (folder / 'clip.mp4').replace(files['video'])
                write_json(files['metadata'], {'id': item['id'], 'title': title, 'description': description,
                                               'hook_headline': hook if headline else None, 'hook_intro_seconds': intro,
                                               'representative_frame': frame, 'caption_cues': len(cues),
                                               'captions_burned': bool(cues and burn_captions), 'render_signature': signature,
                                               'files': {key: path.relative_to(out).as_posix() for key, path in files.items()
                                                         if key != 'captions' or cues}})
            result['status'] = 'rendered'
            print(f'Created {files["video"]}', flush=True)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired, cv2.error) as error:
            result['error'] = str(error)
            print(f'{name} failed: {error}', flush=True)
        finally:
            result['seconds'] = round(time.monotonic() - started, 2)
            results.append(result)
    return results
