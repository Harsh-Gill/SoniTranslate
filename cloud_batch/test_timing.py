"""Regression checks for the oversized-speech bug from the first benchmark."""
import unittest
from translate import fitting_factor,numerals
class TimingTests(unittest.TestCase):
 def test_original_226_percent_overrun_is_rejected(self):
  with self.assertRaises(ValueError):fitting_factor(226000,100000)
 def test_180_percent_overrun_requires_rephrasing(self):
  with self.assertRaises(ValueError):fitting_factor(180000,100000)
 def test_measured_fit_leaves_room_below_hard_cap(self):
  self.assertLessEqual(fitting_factor(148000,100000),1.5)
 def test_natural_speech_is_not_sped_up(self):
  self.assertEqual(fitting_factor(95000,100000),1)
 def test_source_numeric_conditions_are_preserved_in_order(self):
  self.assertEqual(numerals('Within 24 hours, no more than 1 week; 1,000 tonnes.'),['24','1','1,000'])

class NumericTests(unittest.TestCase):
 def test_words_becoming_digits_are_not_an_overrun(self):
  from translate import numeric_requirements_met
  self.assertTrue(numeric_requirements_met('There are four types. See part two.','4 types, part 2.'))
 def test_native_script_digits_preserve_values(self):
  from translate import numeric_requirements_met
  self.assertTrue(numeric_requirements_met('Within 24 hours; inspection at 12.','၂၄ ... ၁၂'))
 def test_explicit_numeric_value_cannot_disappear(self):
  from translate import numeric_requirements_met
  self.assertFalse(numeric_requirements_met('Within 24 hours.','Within 12 hours.'))

if __name__=='__main__':unittest.main()
