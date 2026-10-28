import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common import aggregate, inputs, parse_judgment, window_bounds


def answer():
    return dict(clip_id='clip_001', decision='accept', audio_access=True,
                intelligibility=4, second_speech='absent', noise_masking=2,
                music_masking=0, distortion=0, boundary_damage=0, language='hindi_english',
                critical_uncertainty=False, reason='Words remain clear despite traffic.', issues=[])


class TestRouting(unittest.TestCase):
    def route(self, value):
        return parse_judgment(json.dumps(value), 'clip_001', 10)[1]

    def test_noisy_but_clear_is_not_rejected(self):
        self.assertEqual(self.route(answer()), 'accept')

    def test_claimed_accept_with_second_speaker_needs_review(self):
        value = answer(); value['second_speech'] = 'intelligible_words'
        self.assertEqual(self.route(value), 'review')

    def test_second_speaker_rejection_requires_observable_words(self):
        value = answer(); value.update(decision='reject', second_speech='intelligible_words')
        value['issues'] = [dict(category='second_speaker', start_s=3, end_s=3.5,
                                evidence='Brief different voice says an acknowledgment.', heard_words='हाँ')]
        self.assertEqual(self.route(value), 'reject')
        value['issues'][0]['heard_words'] = None
        self.assertEqual(self.route(value), 'review')

    def test_noise_presence_is_not_sufficient_rejection(self):
        value = answer(); value['decision'] = 'reject'
        self.assertEqual(self.route(value), 'review')

    def test_uncertain_and_inaccessible_audio_cannot_be_selected(self):
        for key, value in [('critical_uncertainty', True), ('intelligibility', None),
                           ('audio_access', False), ('boundary_damage', 2)]:
            data = answer(); data[key] = value
            self.assertEqual(self.route(data), 'review')

    def test_invalid_times_and_wrong_clip_id_fail_validation(self):
        value = answer(); value['clip_id'] = 'clip_002'
        with self.assertRaises(ValueError): self.route(value)
        value = answer(); value['issues'] = [dict(category='noise', start_s=3, end_s=11, evidence='traffic', heard_words=None)]
        with self.assertRaises(ValueError): self.route(value)

    def test_duplicate_and_nonfinite_json_rejected(self):
        for raw in ['{"decision":"accept","decision":"reject"}', '{"score":NaN}']:
            with self.assertRaises(ValueError): parse_judgment(raw, 'clip_001', 10)

    def test_full_audio_coverage_for_short_long_and_edge_lengths(self):
        for seconds in [.1, 5, 20, 20.1, 38, 40, 56.61, 60]:
            n = int(seconds*24000)
            windows = window_bounds(n, 24000)
            self.assertEqual(windows[0][0], 0)
            self.assertEqual(windows[-1][1], n)
            last = 0
            for a, b in windows:
                self.assertLessEqual(a, last)
                self.assertLessEqual(b-a, 20*24000)
                last = b

    def test_incomplete_inference_not_misrepresented_as_reject(self):
        self.assertEqual(aggregate([{'decision':'reject'}, {'decision':'error'}]), 'error')
        self.assertEqual(aggregate([{'decision':'reject'}, {'decision':'review'}]), 'reject')
        self.assertEqual(aggregate([{'decision':'accept'}, {'decision':'review'}]), 'review')
        self.assertEqual(aggregate([{'decision':'accept'}]), 'accept')

    def test_bundled_audio_is_complete_and_hash_verified(self):
        self.assertEqual(len(inputs()), 200)

    def test_original_47_ids_hashes_and_splits_preserved(self):
        root=Path(__file__).resolve().parents[1]
        original=[json.loads(line) for line in (root/'datasets/original_47/inputs.jsonl').read_text().splitlines()]
        self.assertEqual(inputs()[:47],original)


if __name__ == '__main__':
    unittest.main()
