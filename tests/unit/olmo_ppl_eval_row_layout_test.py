# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""olmo_ppl_eval_row_layouts: row-start, mid-row and continuation segments score the same kind of predictions."""

import unittest

import numpy as np

from maxtext.input_pipeline import olmo_ppl_eval as ppl

SEQ, PAD = 16, 0


def _docs():
  # Lengths 3, 20 (longer than SEQ), 5 and 9; token values tag the document (10s, 20s, ...).
  return [np.arange(10, 13), np.arange(100, 120), np.arange(30, 35), np.arange(40, 49)]


class RowLayoutTest(unittest.TestCase):

  def test_rowstart_and_midrow_score_the_same_targets(self):
    whole = _docs()
    t_row, f_row = ppl.layout_segments(whole, SEQ, "rowstart")
    t_mid, f_mid = ppl.layout_segments(whole, SEQ, "midrow")
    self.assertIsNone(f_row)
    self.assertEqual(len(f_mid), len(t_mid))
    for a, b in zip(t_row, t_mid):
      np.testing.assert_array_equal(a, b)
    self.assertTrue(all(len(t) <= SEQ // 2 for t in t_row))
    self.assertTrue(all(len(f) == SEQ // 2 for f in f_mid))
    row = ppl.build_layout_rows(t_row, None, SEQ, PAD)
    mid = ppl.build_layout_rows(t_mid, f_mid, SEQ, PAD)
    # Same number of scored predictions, and the same (input, target) pairs, at offset 0 vs offset SEQ // 2.
    np.testing.assert_array_equal(row["targets_segmentation"].sum(axis=1), mid["targets_segmentation"].sum(axis=1))
    for i in range(len(t_row)):
      r = row["targets_segmentation"][i] == 1
      m = mid["targets_segmentation"][i] == 1
      np.testing.assert_array_equal(row["inputs"][i][r], mid["inputs"][i][m])
      np.testing.assert_array_equal(row["targets"][i][r], mid["targets"][i][m])
      self.assertEqual(int(np.argmax(r)), 0)
      self.assertEqual(int(np.argmax(m)), SEQ // 2)
      # The target is its own segment: 1 at a row start, 2 after the filler (a new EMo document).
      self.assertEqual(int(row["inputs_segmentation"][i][0]), 1)
      self.assertEqual(int(mid["inputs_segmentation"][i][0]), 1)
      self.assertEqual(int(mid["inputs_segmentation"][i][SEQ // 2]), 2)
      self.assertEqual(int(mid["inputs_position"][i][SEQ // 2]), 0)

  def test_last_target_token_has_no_prediction(self):
    t, _ = ppl.layout_segments(_docs(), SEQ, "rowstart")
    rows = ppl.build_layout_rows(t, None, SEQ, PAD)
    for i, seg in enumerate(t):
      self.assertEqual(int(rows["targets_segmentation"][i].sum()), len(seg) - 1)

  def test_continuation_takes_the_second_half_of_long_documents(self):
    t, f = ppl.layout_segments(_docs(), SEQ, "continuation")
    self.assertIsNone(f)
    self.assertEqual(len(t), 1)
    np.testing.assert_array_equal(t[0], np.arange(108, 116))
    rows = ppl.build_layout_rows(t, None, SEQ, PAD)
    self.assertEqual(int(rows["inputs"][0][0]), 108)  # mid-document tokens at the row start, segment 1
    self.assertEqual(int(rows["inputs_segmentation"][0][0]), 1)

  def test_unknown_layout(self):
    with self.assertRaises(ValueError):
      ppl.layout_segments(_docs(), SEQ, "sideways")


if __name__ == "__main__":
  unittest.main()
