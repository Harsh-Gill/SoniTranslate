import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('batched', Path(__file__).parents[1]/'batched_speech.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def word(text, start, seconds=.2):
    return dict(text=text, offset=round(start*10_000_000), duration=round(seconds*10_000_000))


class BatchBoundaryTests(unittest.TestCase):
    def test_exact_words_split_without_overlap(self):
        ranges = module.cue_ranges(['Safety first.', 'Wear PPE.'], [
            word('Safety', .1), word('first', .4), word('Wear', .8), word('PPE', 1.1)], 1.5)
        self.assertEqual(len(ranges), 2)
        self.assertLessEqual(ranges[0][1], ranges[1][0])

    def test_missing_or_repeated_words_are_rejected(self):
        for words in ([word('Safety', .1)], [word('Safety', .1), word('Safety', .4)]):
            with self.assertRaises(module.BoundaryMismatch):
                module.cue_ranges(['Safety first'], words, 2)

    def test_padding_cannot_overlap_across_short_pauses(self):
        ranges = module.cue_ranges(['A', 'B'], [word('A', .1), word('B', .35)], 1)
        self.assertLessEqual(ranges[0][1], ranges[1][0])

    def test_word_crossing_caption_boundary_is_rejected(self):
        with self.assertRaises(module.BoundaryMismatch):
            module.cue_ranges(['安全', '第一'], [word('安全第一', .1)], 1)

    def test_indic_combining_marks_and_numbers_are_preserved(self):
        ranges = module.cue_ranges(['सुरक्षा 123', 'पहले'], [word('सुरक्षा', .1), word('123', .4), word('पहले', .8)], 2)
        self.assertEqual(len(ranges), 2)
        with self.assertRaises(module.BoundaryMismatch):
            module.cue_ranges(['सुरक्षा'], [word('सरक्षा', .1)], 1)

    def test_invalid_or_overlapping_time_is_rejected(self):
        for words in ([word('A', -.1)], [word('A', .9)], [word('A', .1), word('B', .2)]):
            with self.assertRaises(module.BoundaryMismatch):
                module.cue_ranges(['A B' if len(words)==2 else 'A'], words, 1)
