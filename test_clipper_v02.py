"""Regression tests for timing, ranking, captions, and approved-candidate replay."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from boundaries import Durations, fit_window, propose, select, sentence_spans
from clipper_io import output_lock, read_json, write_json
from clipper_v02 import clip_counts, record_feedback, render_selection
from publishing import caption_cues, caption_time
from ranking import parse_rating, rate_candidates


class BoundaryTests(unittest.TestCase):
    def test_seek_a_complete_sentence_even_after_preferred_end(self):
        sentences = [(6, 9), (17, 27)]
        start, end, details = fit_window(10, 15, 20, 55, Durations(10, 20, 25, 30), [10, 28], sentences)
        self.assertLessEqual(start, 10)
        self.assertGreaterEqual(end, 27)
        self.assertLessEqual(end - start, 30)
        self.assertFalse(details['end_cuts_sentence'])

    def test_marks_an_unavoidable_mid_sentence_cut(self):
        _, _, details = fit_window(12, 15, 18, 120, Durations(5, 8, 9, 10), [], [(1, 90)])
        self.assertTrue(details['end_cuts_sentence'])

    def test_an_audio_peak_and_quiet_dialogue_enter_their_own_candidate_pools(self):
        zero = np.zeros(120)
        audio = zero.copy()
        audio[14:20] = 1
        segments = [{'start': 75, 'end': 82, 'text': 'You drove straight into the swimming pool!'}]
        parts = {'motion': zero, 'frame_change': zero, 'rise': zero, 'audio': audio}
        items = propose(parts, audio, [], segments, 120, 1, Durations(), .35, 5)
        self.assertEqual({'action', 'audio', 'dialogue'}, {item['source'] for item in items})
        speech = next(item for item in items if item['source'] == 'dialogue')
        self.assertEqual(0, speech['signals']['motion'])
        self.assertEqual([75, 82], speech['transcript_range'])
        self.assertIn('swimming pool', speech['dialogue'])

    def test_word_sentence_boundary_within_whisper_segment(self):
        chunks = [{'start': 1, 'end': 4, 'text': 'First. Second.', 'words': [
            {'start': 1, 'end': 2, 'text': 'First.'}, {'start': 2.3, 'end': 4, 'text': 'Second.'}]}]
        self.assertEqual([(1, 2), (2.3, 4)], sentence_spans(chunks))

    def test_numpy_timings_produce_json_safe_candidate_signals(self):
        zero = np.zeros(120)
        segments = [{'start': np.float64(75), 'end': np.float64(89), 'text': 'Did you drive into the swimming pool?'}]
        parts = {'motion': zero, 'frame_change': zero, 'rise': zero, 'audio': zero}
        items = propose(parts, zero, [80.0], segments, 120, .5, Durations(), .35, 5)
        json.dumps(items, allow_nan=False)


class RankingTests(unittest.TestCase):
    def test_source_mix_fills_slots_before_favoring_a_stronger_conflict(self):
        def item(identifier, source, score, start, end):
            return {'id': identifier, 'source': source, 'score': score, 'start': start, 'end': end,
                    'explanation': source}

        dominant = item('dominant', 'action', .95, 0, 25)
        later = item('later', 'action', .6, 25, 40)
        dialogue = item('dialogue', 'dialogue', .55, 5, 23)
        audio = item('excluded', 'audio', .99, 45, 60)
        selected = select([dominant, later, dialogue, audio], 3, {'action': 1, 'dialogue': 2, 'audio': 0})
        self.assertEqual(['later', 'dialogue'], [entry['id'] for entry in selected])
        self.assertEqual('source_not_requested', audio['selection']['status'])

    def test_count_config_and_cli_override_validation(self):
        self.assertEqual((5, None), clip_counts({}, None))
        config = {'clips': 5, 'source_targets': {'dialogue': 2}}
        self.assertEqual((3, {'action': 0, 'dialogue': 2, 'audio': 0}), clip_counts(config, 3))
        with self.assertRaises(ValueError):
            clip_counts(config, 1)
        with self.assertRaises(ValueError):
            clip_counts({'source_targets': {'audio': True}}, None)

    def test_zero_is_valid_but_malformed_scores_are_errors(self):
        self.assertEqual(0, parse_rating('```json\n{"score":0,"reason":"Routine."}\n```')['score'])
        for text in ('{"score":true,"reason":"x"}', '{"score":101,"reason":"x"}',
                     '{"score":80}', '{"score":0,"reason":""}', 'not JSON'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_rating(text)

    def test_high_rating_requires_two_verbatim_quotes_in_order(self):
        dialogue = 'I told you this was a shortcut. You drove straight into the swimming pool!'
        model_reply = {'score': 85, 'reason': 'An unexpected destination pays off the claimed shortcut.',
                       'setup': 'I told you this was a shortcut', 'payoff': 'You drove straight into the swimming pool'}
        self.assertEqual(.85, parse_rating(json.dumps(model_reply), dialogue)['score'])
        for bad_payoff in ('You hit the side of the house', model_reply['setup']):
            model_reply['payoff'] = bad_payoff
            with self.assertRaises(ValueError):
                parse_rating(json.dumps(model_reply), dialogue)

    def test_resolved_dialogue_can_win_without_motion_and_blocks_duplicate(self):
        def item(identifier, source, score, start, end, **extra):
            return {'id': identifier, 'source': source, 'score': score, 'start': start, 'end': end,
                    'explanation': source, **extra}

        action = item('a', 'action', .8, 20, 42)
        dialogue = item('d', 'dialogue', .4, 21, 40, speech_score=.94)
        failed = item('f', 'audio', .72, 50, 78, speech_status='failed', speech_error='timeout')
        selected = select([action, dialogue, failed], 2)
        self.assertEqual(['d', 'f'], [entry['id'] for entry in selected])
        self.assertEqual({'status': 'overlap', 'with': 'd'}, action['selection'])
        self.assertNotIn('speech_score', failed)

    def test_only_best_verified_dialogue_gets_a_source_diversity_bonus(self):
        def dialogue(identifier, motion):
            return {'id': identifier, 'source': 'dialogue', 'score': .75, 'start': 1, 'end': 30,
                    'speech_score': .7, 'speech_evidence': {'setup': 'One', 'payoff': 'Two'},
                    'signals': {'motion': motion}, 'explanation': 'Conversation'}

        moving = dialogue('moving', .8)
        quiet = dialogue('quiet', .01)
        self.assertEqual([quiet], select([moving, quiet], 2))
        self.assertEqual(.07, quiet['selection_bonus'])
        self.assertEqual(0, moving['selection_bonus'])

    def test_invalid_raw_response_is_kept_and_retried_on_resume(self):
        item = {'id': 'd', 'source': 'dialogue', 'start': 1, 'end': 16, 'dialogue': 'A line of dialogue with setup.',
                'signals': {'dialogue_words': 6}}
        response = MagicMock(status_code=200)
        response.json.side_effect = [
            {'choices': [{'message': {'content': 'bad output'}}]},
            {'choices': [{'message': {'content': '{"score":0,"reason":"No payoff."}'}}]},
        ]
        with tempfile.TemporaryDirectory() as directory, patch('requests.Session') as adapter:
            out = Path(directory)
            adapter.return_value.__enter__.return_value.post.return_value = response
            first = rate_candidates([item.copy()], out, 'http://localhost:1235/v1', 'qwen', 1, 1, 0)
            self.assertEqual(1, first['failed'])
            record = next((out / 'rankings').iterdir())
            self.assertEqual('bad output', read_json(record)['attempts'][0]['raw'])
            current = item.copy()
            second = rate_candidates([current], out, 'http://localhost:1235/v1', 'qwen', 1, 1, 0)
            self.assertEqual(1, second['scored'])
            self.assertEqual(0, current['speech_score'])
            self.assertEqual(2, len(read_json(record)['attempts']))
            third = rate_candidates([item.copy()], out, 'http://localhost:1235/v1', 'qwen', 1, 1, 0)
            self.assertEqual(1, third['cached'])
            self.assertEqual(0, third['attempts'])


class OutputTests(unittest.TestCase):
    def test_same_output_folder_has_an_exclusive_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with output_lock(out), self.assertRaisesRegex(ValueError, 'Another process'):
                with output_lock(out):
                    self.fail('A second writer obtained the output lock')
            with output_lock(out):
                pass

    def test_captions_use_clip_relative_time_with_intro(self):
        segments = [{'start': 8, 'end': 13, 'text': 'Earlier. Inside.', 'words': [
            {'start': 8, 'end': 9, 'text': 'Earlier.'},
            {'start': 10.5, 'end': 11, 'text': 'Inside.'},
            {'start': 12, 'end': 13, 'text': 'Outside.'}]}]
        cues = caption_cues(segments, 10, 11.8, offset=.8)
        self.assertEqual([{'start': 1.3, 'end': 2.05, 'text': 'Inside.'}], cues)
        self.assertEqual('00:00:01,300', caption_time(cues[0]['start'], True))

    def test_feedback_can_approve_an_unselected_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_json(out / 'candidates.json', [{'id': 'selected'}, {'id': 'other'}])
            write_json(out / 'highlights.json', [{'id': 'selected', 'clip_number': 1}])
            record_feedback(out, 'other', 'publishable')
            expected = [{'id': 'other', 'clip_number': 2}]
            self.assertEqual(expected, render_selection(out, approved_only=True))
            self.assertEqual(expected, render_selection(out, approved_only=True))
            self.assertEqual('publishable', read_json(out / 'feedback.json')['other']['rating'])


if __name__ == '__main__':
    unittest.main()
