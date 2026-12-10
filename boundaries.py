"""Propose and rank independent action, audio, and dialogue windows."""

from bisect import bisect_right
from dataclasses import dataclass
import re

import numpy as np


SOURCES = ('action', 'dialogue', 'audio')


@dataclass(frozen=True)
class Durations:
    minimum: float = 15
    preferred: float = 35
    preferred_max: float = 55
    maximum: float = 90


def sentence_spans(segments):
    """Use timed words for sentence breaks, with long pauses as a fallback."""
    spans = []
    start = end = None
    for segment in segments:
        for word in segment.get('words') or [segment]:
            token = word['text'].strip()
            if not token:
                continue
            if end is not None and word['start'] - end >= 1.25:
                spans.append((start, end))
                start = end = None
            if start is None:
                start = word['start']
            end = max(end or 0, word['end'])
            if re.search(r'[.!?][”\"\')\]]*$', token):
                spans.append((start, end))
                start = end = None
    if start is not None:
        spans.append((start, end))
    return spans


def transcript_tokens(segments, start, end):
    return [word for segment in segments
            if segment['start'] < end + .05 and segment['end'] > start - .05
            for word in (segment.get('words') or [segment])
            if word['text'].strip() and word['start'] >= start - .04 and word['end'] <= end + .04]


def inside_sentence(time, sentences):
    return any(start + .035 < time < end - .035 for start, end in sentences)


def fit_window(onset, peak, resolution, duration, limits, scenes, sentences, linger=False):
    """Prioritize complete events and sentences, then nearby scene cuts and pauses."""
    minimum = min(duration, limits.minimum)
    maximum = min(duration, limits.maximum)
    preferred = min(maximum, max(limits.preferred, min(limits.preferred_max, resolution - onset + 3)))
    start_hint = max(0, onset - 2)
    target = max(minimum, resolution - onset + 3, preferred * .74 if linger else 0)
    end_hint = min(duration, max(resolution + 1, start_hint + min(preferred, target)))
    nearby = [(start, end) for start, end in sentences if end >= peak - maximum and start <= peak + maximum]
    starts = {0: 0, start_hint: 0, max(0, min(start_hint, duration - minimum)): 0}
    ends = {duration: 0, end_hint: 0}
    for cut in scenes:
        if peak - maximum <= cut <= peak:
            starts[cut] = .7
        if peak <= cut <= peak + maximum:
            ends[cut] = .7
    for start, end in nearby:
        starts[max(0, start - .10)] = 1
        ends[min(duration, end + .12)] = 1
    for start in list(starts):
        ends.setdefault(min(duration, start + minimum), 0)
        ends.setdefault(min(duration, start + maximum), 0)
    for end in list(ends):
        starts.setdefault(max(0, end - minimum), 0)
        starts.setdefault(max(0, end - maximum), 0)
    starts = [(t, bonus, inside_sentence(t, nearby)) for t, bonus in starts.items() if peak - maximum <= t <= peak]
    ends = [(t, bonus, inside_sentence(t, nearby)) for t, bonus in ends.items() if peak < t <= peak + maximum]
    best = None
    for start, start_bonus, cut_in in starts:
        for end, end_bonus, cut_out in ends:
            length = end - start
            if not minimum - .00001 <= length <= maximum + .00001:
                continue
            missed_event = max(0, start - onset) + max(0, resolution - end)
            cost = (3 * missed_event + .55 * abs(start - start_hint) + .65 * abs(end - end_hint)
                    + .1 * abs(length - preferred) + .3 * max(0, length - limits.preferred_max)
                    - start_bonus - end_bonus)
            key = (cut_out, cut_in, cost, start, end)
            if best is None or key < best[0]:
                best = (key, start_bonus, end_bonus)
    if best is None:
        start = max(0, min(peak - minimum / 2, duration - minimum))
        end = start + minimum
        best = ((inside_sentence(end, nearby), inside_sentence(start, nearby), 0, start, end), 0, 0)
    (cut_out, cut_in, _, start, end), start_bonus, end_bonus = best
    return round(start, 3), round(end, 3), {
        'start_cuts_sentence': cut_in, 'end_cuts_sentence': cut_out,
        'start_confidence': round(.45 + .45 * start_bonus if not cut_in else .1, 2),
        'end_confidence': round(.45 + .45 * end_bonus if not cut_out else .1, 2),
    }


def activity_events(signal, interval, threshold, limit, max_span):
    radius = max(1, round(7 / interval))
    indices = sorted(np.flatnonzero(signal >= threshold), key=lambda index: (-signal[index], index))
    events = []
    for peak in indices:
        if any(left - radius <= peak <= right + radius for left, _, right in events):
            continue
        left = right = int(peak)
        cutoff = max(threshold * .8, float(signal[peak]) * .5)
        gap = max(1, round(1.5 / interval))
        extent = min(25, max_span / 2)
        while left > 0 and (peak - left) * interval < extent:
            if max(signal[max(0, left - gap):left], default=0) < cutoff:
                break
            left -= 1
        while right + 1 < len(signal) and (right - peak) * interval < extent:
            if max(signal[right + 1:right + gap + 1], default=0) < cutoff:
                break
            right += 1
        events.append((left, int(peak), right))
        if len(events) >= limit:
            break
    return events


def overlap(a, b):
    return max(0, min(a['end'], b['end']) - max(a['start'], b['start']))


def propose(parts, audio_rise, scene_times, segments, duration, interval, limits, threshold, count,
            *, allow_action_fallback=True):
    sentences = sentence_spans(segments)
    action = .52 * parts['motion'] + .28 * parts['rise'] + .20 * parts['frame_change']
    audio = .55 * parts['audio'] + .45 * audio_rise
    candidates = []

    def add(source, onset, peak, resolution, strength, explanation):
        peak = min(peak, max(0, duration - .001))
        start, end, boundary = fit_window(onset, peak, resolution, duration, limits, scene_times, sentences, linger=source == 'action')
        tokens = transcript_tokens(segments, start, end)
        dialogue = ' '.join(word['text'].strip() for word in tokens)
        index = min(len(action) - 1, max(0, round(peak / interval)))
        confidence = (boundary['start_confidence'] + boundary['end_confidence']) / 2
        score = .15 + .64 * strength + .12 * confidence
        candidates.append({
            'source': source, 'start': start, 'end': end, 'duration': round(end - start, 3),
            'onset': round(onset, 3), 'peak': round(peak, 3), 'resolution': round(resolution, 3),
            'score': round(score, 4), 'explanation': explanation, 'dialogue': dialogue,
            'transcript_range': [tokens[0]['start'], tokens[-1]['end']] if tokens else None,
            'signals': {'motion': round(float(parts['motion'][index]), 4),
                        'motion_rise': round(float(parts['rise'][index]), 4),
                        'audio': round(float(parts['audio'][index]), 4),
                        'audio_rise': round(float(audio_rise[index]), 4),
                        'scene_cuts': int(sum(start < time < end for time in scene_times)),
                        'dialogue_words': len(dialogue.split())},
            **boundary,
        })

    for source, signal, explanation in (
        ('action', action, 'Motion and frame-change burst'),
        ('audio', audio, 'Loud or rapidly rising audio event'),
    ):
        events = activity_events(signal, interval, threshold, max(count * 6, 12), limits.maximum)
        if not events and source == 'action' and allow_action_fallback:
            peak = int(np.argmax(signal))
            events = [(peak, peak, peak)]
        for left, peak, right in events:
            add(source, left * interval, peak * interval, right * interval,
                float(signal[peak]), explanation)

    for index, (start, first_end) in enumerate(sentences):
        end = first_end
        for next_start, next_end in sentences[index + 1:]:
            if next_start - end > 4 or next_end - start > limits.preferred_max or end - start >= limits.minimum:
                break
            end = next_end
        tokens = transcript_tokens(segments, start, end)
        dialogue = ' '.join(word['text'].strip() for word in tokens)
        words = len(dialogue.split())
        if words >= 5:
            density = min(1.0, words / max(1, (end - start) * 2.8))
            energy = min(1.0, (dialogue.count('?') + dialogue.count('!')) / 3)
            strength = .32 + .34 * density + .18 * energy
            add('dialogue', start, (start + end) / 2, end, strength, 'Conversation bounded by sentences or pauses')

    kept = []
    for item in sorted(candidates, key=lambda candidate: -candidate['score']):
        if any(item['source'] == other['source'] and overlap(item, other) >= .72 * max(item['duration'], other['duration'])
               for other in kept):
            continue
        item['id'] = f"{item['source']}-{round(item['start'] * 1000):d}-{round(item['end'] * 1000):d}"
        kept.append(item)
    return kept


def select(items, limit, targets=None):
    # Give one verified conversation a modest chance against strong sensor peaks.
    dialogue_pick = max((item for item in items if item['source'] == 'dialogue'
                         and (item.get('speech_score') or 0) >= .65 and item.get('speech_evidence')),
                        key=lambda item: (item['speech_score'], item['score'], -item['signals']['motion']), default=None)
    for item in items:
        speech = item.get('speech_score')
        if speech is None:
            combined = item['score']
        elif item['source'] == 'dialogue':
            combined = .2 * item['score'] + .8 * speech
        else:
            combined = .9 * item['score'] + .1 * speech
        bonus = .07 if item is dialogue_pick else 0
        item['combined_score'] = round(min(1, combined + bonus), 4)
        item['selection_bonus'] = bonus
        item['selection'] = {'status': 'below_cutoff'}
    if targets is not None:
        return select_source_mix(items, targets)
    selected = []
    for item in sorted(items, key=lambda candidate: -candidate['combined_score']):
        duplicate = next((other for other in selected if overlap(item, other) > .001), None)
        nearby = next((other for other in selected if item['source'] == other['source']
                       and max(item['start'], other['start']) - min(item['end'], other['end']) < 3), None)
        if duplicate:
            item['selection'] = {'status': 'overlap', 'with': duplicate['id']}
        elif nearby:
            item['selection'] = {'status': 'nearby_same_source', 'with': nearby['id']}
        elif len(selected) < limit:
            item['selection'] = {'status': 'selected', 'reason': item.get('speech_reason') or item['explanation']}
            selected.append(item)
    return selected


def select_source_mix(items, targets):
    """Maximize filled slots, then total score, across compatible candidate windows."""
    ordered = sorted((item for item in items if targets[item['source']] > 0),
                     key=lambda item: (item['end'], item['start'], item['id']))
    ends = [item['end'] for item in ordered]
    source_index = {source: index for index, source in enumerate(SOURCES)}
    # Each prefix maps reachable source counts to its highest-scoring compatible plan.
    prefixes = [{(0, 0, 0): (0, ())}]
    for index, item in enumerate(ordered):
        prefix = prefixes[-1].copy()
        compatible_prefix = bisect_right(ends, item['start'], hi=index)
        slot = source_index[item['source']]
        for counts, (score, plan) in prefixes[compatible_prefix].items():
            if counts[slot] >= targets[item['source']]:
                continue
            next_counts = list(counts)
            next_counts[slot] += 1
            next_counts = tuple(next_counts)
            next_score = score + round(item['combined_score'] * 10000)
            if next_counts not in prefix or next_score > prefix[next_counts][0]:
                prefix[next_counts] = (next_score, (*plan, index))
        prefixes.append(prefix)

    _, (_, plan) = max(prefixes[-1].items(), key=lambda entry: (sum(entry[0]), entry[1][0]))
    selected = sorted((ordered[index] for index in plan), key=lambda item: -item['combined_score'])
    selected_ids = {item['id'] for item in selected}
    counts = {source: sum(item['source'] == source for item in selected) for source in SOURCES}
    for item in items:
        source = item['source']
        conflict = next((other for other in selected if overlap(item, other) > 0), None)
        if item['id'] in selected_ids:
            item['selection'] = {'status': 'selected', 'reason': item.get('speech_reason') or item['explanation']}
        elif not targets[source]:
            item['selection'] = {'status': 'source_not_requested'}
        elif conflict:
            item['selection'] = {'status': 'overlap', 'with': conflict['id']}
        elif counts[source] == targets[source]:
            item['selection'] = {'status': 'source_target_filled'}
    return selected
