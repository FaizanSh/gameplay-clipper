"""Local dialogue ranking with per-candidate request and response records."""

import hashlib
import json
import re
import time

from clipper_io import read_json, write_json


RUBRIC = (
    'Judge whether this gameplay dialogue has a spoken moment that works as a short video on its own. '
    'Use only the dialogue provided. Give ordinary directions, acknowledgements, generic reactions, '
    'isolated exposition or fragments 0–20 unless there is a specific surprise, joke, reversal, conflict '
    'or meaningful revelation that is actually resolved in this excerpt. '
    'Use 21–49 for an interesting premise without a payoff, 50–69 for a small but self-contained turn, '
    '70–89 for a clear setup and payoff, and 90–100 for an exceptional spoken moment. '
    'An upcoming event is a teaser, not a payoff. Garbled text, ordinary profanity, explicit shock alone, '
    'and dramatic delivery without a turn do not earn a high score. Read the excerpt skeptically. '
    'For any score of 50 or more, quote the exact spoken setup and a separate exact spoken payoff that follows it. '
    'Each quote must be a contiguous excerpt of at least three words. If you cannot find both, score below 50 '
    'and leave the missing quotes empty. Do not clean up wording or infer scenes or character identities. '
    'Return a JSON object with score (integer), reason (one short sentence), setup (string), and payoff (string).\n\n'
)

SCHEMA = {
    'type': 'json_schema',
    'json_schema': {'name': 'speech_rating', 'strict': True, 'schema': {
        'type': 'object', 'properties': {'score': {'type': 'integer', 'minimum': 0, 'maximum': 100},
                                         'reason': {'type': 'string'}, 'setup': {'type': 'string'},
                                         'payoff': {'type': 'string'}},
        'required': ['score', 'reason', 'setup', 'payoff'], 'additionalProperties': False,
    }},
}


def words(text):
    return ' '.join(re.findall(r"\w+(?:'\w+)*", text.casefold().replace('’', "'")))


def parse_rating(raw, dialogue=''):
    if not isinstance(raw, str):
        raise ValueError('Missing model response text')
    fenced = re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*', raw, flags=re.S | re.I)
    obj = json.loads(fenced.group(1) if fenced else raw)
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object')
    score, reason = obj.get('score'), obj.get('reason')
    if type(score) is not int or not 0 <= score <= 100:
        raise ValueError('Expected an integer score from 0 to 100')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Expected a nonempty reason')
    rating = {'score': score / 100, 'reason': reason.strip()}
    if score >= 50:
        setup, payoff = obj.get('setup'), obj.get('payoff')
        if not isinstance(setup, str) or not isinstance(payoff, str):
            raise ValueError('A high rating requires separate setup and payoff quotes')
        speech = ' ' + words(dialogue) + ' '
        first, second = words(setup), words(payoff)
        start = speech.find(f' {first} ')
        if min(len(first.split()), len(second.split())) < 3 or first == second or start < 0:
            raise ValueError('A high rating requires distinct verbatim setup and payoff quotes of at least three words')
        if speech.find(f' {second} ', start + len(first) + 1) < 0:
            raise ValueError('The quoted payoff must follow the quoted setup in the transcript')
        rating['evidence'] = {'setup': setup.strip(), 'payoff': payoff.strip()}
    return rating


def shortlist(items, limit):
    dialogue = [item for item in items if item['source'] == 'dialogue' and item['signals']['dialogue_words'] >= 5]
    activity = [item for item in items if item['source'] != 'dialogue' and item['signals']['dialogue_words'] >= 5]
    if limit == 0:
        return []
    speech_slots = (limit * 2 + 2) // 3
    selected = dialogue[:speech_slots] + activity[:limit - speech_slots]
    seen = {item['id'] for item in selected}
    return (selected + [item for item in dialogue + activity if item['id'] not in seen])[:limit]


def rate_candidates(items, out, url, model, limit, timeout, retries):
    import requests

    candidates = shortlist(items, limit)
    for item in items:
        item['speech_status'] = 'not_shortlisted' if item['signals']['dialogue_words'] >= 5 else 'insufficient_dialogue'
    summary = {'endpoint': url, 'model': model or None, 'requested': len(candidates),
               'scored': 0, 'failed': 0, 'cached': 0, 'attempts': 0,
               'tokens_this_run': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}}
    with requests.Session() as session:
        if candidates and not model:
            try:
                response = session.get(url.rstrip('/') + '/models', timeout=timeout)
                response.raise_for_status()
                models = response.json().get('data', [])
                if not models:
                    raise ValueError('LM Studio returned no models')
                model = models[0]['id']
                summary['model'] = model
            except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as error:
                summary['error'] = str(error)
        consecutive_transport_failures = 0
        for index, item in enumerate(candidates, 1):
            # Quotes and timestamps make the exact window auditable and keep transcript text as data.
            dialogue = item['dialogue'][:4400]
            prompt = RUBRIC + json.dumps({'start': item['start'], 'end': item['end'], 'dialogue': dialogue}, ensure_ascii=False)
            payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'temperature': 0, 'max_tokens': 250, 'response_format': SCHEMA}
            key = hashlib.sha256(json.dumps([url, payload], sort_keys=True).encode()).hexdigest()
            path = out / 'rankings' / f'{key}.json'
            record = read_json(path) if path.is_file() else {
                'request': payload, 'endpoint': url, 'attempts': [], 'rating': None,
            }
            if record['rating'] is not None:
                summary['cached'] += 1
                error = None
            else:
                error = summary.get('error')
                if not error and consecutive_transport_failures >= 2:
                    error = 'Skipped after repeated LM Studio transport failures. Rerun to retry.'
                    record['attempts'].append({'error': error, 'skipped': True})
                    write_json(path, record)
                for attempt in range(retries + 1) if not error else ():
                    details = {}
                    transport = False
                    try:
                        response = session.post(url.rstrip('/') + '/chat/completions', json=payload, timeout=timeout)
                        details['http_status'] = response.status_code
                        response.raise_for_status()
                        result = response.json()
                        details['raw'] = result['choices'][0]['message'].get('content')
                        details['usage'] = result.get('usage')
                        if isinstance(details['usage'], dict):
                            for field in summary['tokens_this_run']:
                                value = details['usage'].get(field)
                                if type(value) is int:
                                    summary['tokens_this_run'][field] += value
                        record['rating'] = parse_rating(details['raw'], dialogue)
                        error = None
                    except (requests.RequestException, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
                        error = str(exc)
                        transport = isinstance(exc, (requests.ConnectionError, requests.Timeout)) or details.get('http_status', 0) >= 500
                        if 'http_status' in details and 'raw' not in details:
                            details['raw'] = response.text
                        details['error'] = error
                    record['attempts'].append(details)
                    summary['attempts'] += 1
                    write_json(path, record)
                    if not transport or attempt >= retries:
                        consecutive_transport_failures = consecutive_transport_failures + 1 if transport else 0
                        break
                    time.sleep(min(2 ** attempt, 8))
                if error and not path.exists():
                    record['attempts'].append({'error': error})
                    write_json(path, record)
            item['ranking_record'] = path.relative_to(out).as_posix()
            if error:
                item['speech_status'] = 'failed'
                item['speech_error'] = error
                summary['failed'] += 1
            else:
                item['speech_status'] = 'scored'
                item['speech_score'] = record['rating']['score']
                item['speech_reason'] = record['rating']['reason']
                if 'evidence' in record['rating']:
                    item['speech_evidence'] = record['rating']['evidence']
                summary['scored'] += 1
            if index % 5 == 0 or index == len(candidates):
                print(f'LM Studio rankings: {index}/{len(candidates)} ({summary["failed"]} failed)', flush=True)
    return summary
