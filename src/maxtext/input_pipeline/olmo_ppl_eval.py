# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OLMo-core's in-loop perplexity evals (``eval/lm/<set>/CE loss`` and ``PPL``) for the training loop.

OLMo-core's ``LMEvaluator`` runs a ``NumpyPaddedFSLDataset``: every EOS-delimited document (EOS included) becomes one
row, truncated to the sequence length and padded, never packed with other documents. Labels are the inputs shifted
left with the last one ignored, and the per-set metric is the mean of the per-token losses over the positions in
``label_mask``, which includes each document's last token (its loss is 0). So a set's CE is

    sum over documents of the next-token CE of tokens 1 .. L-1   /   sum over documents of L

and PPL = exp(CE). Here each eval batch holds documents of a single set, so the eval step's token-loss sum
(``evaluation/total_loss``, minus the z-loss it includes) is that set's numerator; the denominator is counted on the
host. The router uses the EMO eval pool, as OLMo-core's model in eval mode does.

With ``olmo_ppl_eval_position_buckets`` each set is also scored per bucket of positions within the document: the same
batches with ``targets_segmentation`` cut down to the predictions made at positions a <= t < b, so
``.../pos<a>-<b>/CE loss`` is a plain mean over those predictions (no zero-loss last token in the denominator).
"""

import os
from typing import Any

import jax
import numpy as np

from maxtext.utils import max_logging


def _read_tokens(path: str) -> np.ndarray:
  """A Dolma-toolkit ``.npy`` token file (raw uint32, no header), from a local path or gs://."""
  if path.startswith("gs://"):
    from etils import epath  # pylint: disable=import-outside-toplevel

    data = epath.Path(path).read_bytes()
    return np.frombuffer(data, dtype=np.uint32)
  return np.fromfile(path, dtype=np.uint32)


def split_documents(tokens: np.ndarray, eos_token_id: int, max_len: int) -> list[np.ndarray]:
  """EOS-delimited documents, EOS included, each truncated to ``max_len`` (OLMo-core's padded eval instances)."""
  ends = np.nonzero(tokens == eos_token_id)[0] + 1
  starts = np.concatenate([[0], ends[:-1]])
  return [tokens[s : min(e, s + max_len)] for s, e in zip(starts, ends) if e > s]


def build_rows(docs: list[np.ndarray], seq_len: int, pad_token_id: int) -> dict[str, np.ndarray]:
  """MaxText batch arrays for one document per row: targets are inputs shifted left, padding carries no weight."""
  n = len(docs)
  inputs = np.full((n, seq_len), pad_token_id, dtype=np.int32)
  lengths = np.array([len(d) for d in docs], dtype=np.int32)
  for i, d in enumerate(docs):
    inputs[i, : len(d)] = d
  pos = np.arange(seq_len, dtype=np.int32)[None, :]
  real = pos < lengths[:, None]
  targets = np.full_like(inputs, pad_token_id)
  targets[:, :-1] = inputs[:, 1:]
  # Position t predicts token t + 1, which exists for t < L - 1.
  has_target = pos < (lengths[:, None] - 1)
  return {
      "inputs": inputs,
      "inputs_position": np.where(real, pos, 0).astype(np.int32),
      "inputs_segmentation": real.astype(np.int32),
      "targets": targets,
      "targets_position": np.where(real, pos, 0).astype(np.int32),
      "targets_segmentation": has_target.astype(np.int32),
  }


ROW_LAYOUTS = ("rowstart", "midrow", "continuation")


def build_layout_rows(
    targets: list[np.ndarray], fillers: list[np.ndarray] | None, seq_len: int, pad_token_id: int
) -> dict[str, np.ndarray]:
  """Rows holding one target segment each, scored alone; with ``fillers``, the target follows its filler.

  Each target and filler is at most ``seq_len // 2`` tokens. A filler takes segment 1 and the target segment 2, so the
  EMo pools see the target start a new document mid-row; without a filler the target is segment 1 at offset 0.
  Positions count from 0 within each segment. Only the target's next-token predictions carry weight.
  """
  n = len(targets)
  inputs = np.full((n, seq_len), pad_token_id, dtype=np.int32)
  positions = np.zeros((n, seq_len), dtype=np.int32)
  segments = np.zeros((n, seq_len), dtype=np.int32)
  scored = np.zeros((n, seq_len), dtype=np.int32)
  for i, t in enumerate(targets):
    offset = 0
    if fillers is not None:
      f = fillers[i]
      inputs[i, : len(f)] = f
      positions[i, : len(f)] = np.arange(len(f))
      segments[i, : len(f)] = 1
      offset = len(f)
    inputs[i, offset : offset + len(t)] = t
    positions[i, offset : offset + len(t)] = np.arange(len(t))
    segments[i, offset : offset + len(t)] = 2 if fillers is not None else 1
    scored[i, offset : offset + len(t) - 1] = 1  # position t predicts the target's token t + 1
  targets_arr = np.full_like(inputs, pad_token_id)
  targets_arr[:, :-1] = inputs[:, 1:]
  return {
      "inputs": inputs,
      "inputs_position": positions,
      "inputs_segmentation": segments,
      "targets": targets_arr,
      "targets_position": positions,
      "targets_segmentation": scored,
  }


def layout_segments(
    whole_docs: list[np.ndarray], seq_len: int, layout: str
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
  """(targets, fillers) for one row layout; documents are whole (untruncated). Half a sequence each.

  'rowstart' and 'midrow' use the same targets (every document of at least 2 tokens, cut to the half); 'midrow'
  fills each row's first half with the previous document (cyclically), cut or right-padded with its own repetition
  to exactly the half so every target starts at the same offset. 'continuation' takes tokens [half, 2 * half) of
  documents longer than a full sequence.
  """
  half = seq_len // 2
  if layout == "continuation":
    return [d[half : 2 * half] for d in whole_docs if len(d) > seq_len], None
  targets = [d[:half] for d in whole_docs if len(d) >= 2]
  if layout == "rowstart":
    return targets, None
  if layout == "midrow":
    if len(targets) < 2:
      return [], None
    fillers = []
    for i in range(len(targets)):
      f = whole_docs[(i - 1) % len(whole_docs)]
      f = np.resize(f, half) if len(f) < half else f[:half]
      fillers.append(f)
    return targets, fillers
  raise ValueError(f"unknown olmo_ppl_eval_row_layouts entry {layout!r}; expected one of {ROW_LAYOUTS}")


def split_calibration(docs: list[np.ndarray], fraction: float, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Disjoint (calibration, evaluation) documents: a seeded shuffle, at least one of each when there are two."""
  n = len(docs)
  n_cal = min(max(1, int(round(fraction * n))), n - 1) if n > 1 else 0
  order = np.random.default_rng(seed).permutation(n)
  cal, ev = sorted(order[:n_cal].tolist()), sorted(order[n_cal:].tolist())
  return [docs[i] for i in cal], [docs[i] for i in ev]


def top_p_mask(scores: np.ndarray, budget: int) -> np.ndarray:
  """0/1 mask over the ``budget`` highest scores; ties go to the lower expert id (the ladder's ``top_p_mask``)."""
  order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
  mask = np.zeros(len(scores), dtype=np.float32)
  mask[order[:budget]] = 1.0
  return mask


def pooled_scores(set_sums: dict[str, dict[Any, np.ndarray]], set_tokens: dict[str, int]) -> dict[Any, np.ndarray]:
  """Set-agnostic scores per layer: each set's sums divided by its calibration tokens, averaged with equal set
  weight (the ladder's ``pooled_layer_scores``), so long-document sets don't dominate."""
  names = sorted(set_sums)
  return {
      layer: np.mean([set_sums[n][layer] / max(set_tokens[n], 1) for n in names], axis=0)
      for layer in set_sums[names[0]]
  }


class OlmoPplEval:
  """Builds the eval batches once and runs them every ``olmo_ppl_eval_interval`` steps."""

  def __init__(self, config):
    self.interval = int(config.olmo_ppl_eval_interval)
    self.last_step = int(getattr(config, "steps", 0)) - 1
    self.seq_len = int(config.max_target_length)
    # The eval step scores only the first micro_batch_size_to_eval_on rows of a batch (fewer than it loads when
    # eval_per_device_batch_size < 1 or expansion_factor_real_data > 1), so documents go only in those rows; the
    # arrays keep the loaded size, which the input sharding needs, with weightless padding rows after them.
    self.rows_per_batch = int(config.micro_batch_size_to_eval_on)
    self.rows_loaded = int(config.global_batch_size_to_load_eval)
    self.buckets = [int(b) for b in getattr(config, "olmo_ppl_eval_position_buckets", [])]
    if any(b >= c for b, c in zip(self.buckets, self.buckets[1:])):
      raise ValueError(f"olmo_ppl_eval_position_buckets must be ascending, got {self.buckets}.")
    self.eos = int(config.olmo_ppl_eval_eos_token_id)
    self.pad = int(config.olmo_ppl_eval_pad_token_id)
    # Modularity: each set's documents split into calibration documents (self.calibration) and the evaluation
    # documents that self.sets then scores.
    self.modularity_fractions = [float(f) for f in getattr(config, "olmo_ppl_eval_modularity_fractions", [])]
    cal_fraction = float(getattr(config, "olmo_ppl_eval_modularity_calibration_fraction", 0.25))
    cal_seed = int(getattr(config, "olmo_ppl_eval_modularity_seed", 0))
    # [(label, [(batch arrays, number of documents in it)], denominator tokens)]
    self.sets = []
    # [(label, [batch arrays], real tokens)] when modularity is on
    self.calibration = []
    self.row_layouts = [str(x) for x in getattr(config, "olmo_ppl_eval_row_layouts", [])]
    if self.row_layouts and self.modularity_fractions:
      raise ValueError("olmo_ppl_eval_row_layouts can't be combined with olmo_ppl_eval_modularity_fractions.")
    for name in config.olmo_ppl_eval_sets:
      path = os.path.join(config.olmo_ppl_eval_dir, name, "val", "part-0-00000.npy")
      raw = _read_tokens(path)
      docs = split_documents(raw, self.eos, self.seq_len)
      if self.row_layouts:
        whole = split_documents(raw, self.eos, int(raw.shape[0]) + 1)
        for layout in self.row_layouts:
          targets, fillers = layout_segments(whole, self.seq_len, layout)
          if not targets:
            max_logging.log(f"olmo_ppl_eval: {name}: no documents for row layout {layout}")
            continue
          lbatches = self._layout_batches(targets, fillers)
          scored = int(sum(int(b["targets_segmentation"].sum()) for b in lbatches))
          self.sets.append((f"{name}-validation/{layout}", lbatches, scored))
          max_logging.log(f"olmo_ppl_eval: {name}: row layout {layout}: {len(targets)} segments, {scored} predictions")
      note = ""
      if self.modularity_fractions:
        cal_docs, docs = split_calibration(docs, cal_fraction, cal_seed)
        cal_tokens = int(sum(len(d) for d in cal_docs))
        self.calibration.append((f"{name}-validation", self._batches(cal_docs), cal_tokens))
        note = f" (after {len(cal_docs)} calibration documents, {cal_tokens} tokens)"
      denominator = int(sum(len(d) for d in docs))
      batches = self._batches(docs)
      self.sets.append((f"{name}-validation", batches, denominator))
      max_logging.log(
          f"olmo_ppl_eval: {name}: {len(docs)} documents, {denominator} tokens, {len(batches)} batches of"
          f" {self.rows_per_batch} documents ({self.rows_loaded} rows loaded){note}"
      )

  def _batches(self, docs: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
    """One-document-per-row batches; weightless padding rows fill the last batch and any rows the step doesn't score."""
    batches = []
    for start in range(0, len(docs), self.rows_per_batch):
      chunk = docs[start : start + self.rows_per_batch]
      rows = build_rows(chunk, self.seq_len, self.pad)
      if len(chunk) < self.rows_loaded:
        fill = self.rows_loaded - len(chunk)
        rows = {k: np.concatenate([v, np.zeros((fill,) + v.shape[1:], v.dtype)]) for k, v in rows.items()}
      batches.append(rows)
    return batches

  def _layout_batches(self, targets, fillers) -> list[dict[str, np.ndarray]]:
    """build_layout_rows batches, padded like _batches."""
    batches = []
    for start in range(0, len(targets), self.rows_per_batch):
      t = targets[start : start + self.rows_per_batch]
      f = None if fillers is None else fillers[start : start + self.rows_per_batch]
      rows = build_layout_rows(t, f, self.seq_len, self.pad)
      if len(t) < self.rows_loaded:
        fill = self.rows_loaded - len(t)
        rows = {k: np.concatenate([v, np.zeros((fill,) + v.shape[1:], v.dtype)]) for k, v in rows.items()}
      batches.append(rows)
    return batches

  def due(self, step: int) -> bool:
    """After the step that completes a multiple of the interval (OLMo-core evaluates after step N, N % interval == 0),
    and after the run's last step, so a run whose length isn't a multiple still ends with an eval."""
    return self.interval > 0 and ((step + 1) % self.interval == 0 or step == self.last_step)

  @staticmethod
  def _ce_sum(p_eval_step, state, data_sharding, rows) -> float:
    """The batch's next-token CE summed over its scored targets (the eval step's loss sum minus its z-loss)."""
    batch = {k: jax.make_array_from_callback(v.shape, data_sharding, lambda idx, v=v: v[idx]) for k, v in rows.items()}
    scalars = p_eval_step(state, batch)["scalar"]
    total = float(scalars["evaluation/total_loss"])  # token-loss sum, z-loss included
    weights = float(scalars["evaluation/total_weights"])
    z_mean = float(scalars["evaluation/z_loss"])  # per-token z-loss (already weighted by z_loss_multiplier)
    return total - z_mean * weights

  def run(self, p_eval_step, state, data_sharding, prefix: str = "", only: str | None = None) -> dict[str, Any]:
    """``eval/lm/<prefix><label>/CE loss`` and ``.../PPL`` for every set (or just the set labelled ``only``), plus
    the per-position buckets if set."""
    out = {}
    for label, batches, denominator in self.sets:
      if only is not None and label != only:
        continue
      ce = sum(self._ce_sum(p_eval_step, state, data_sharding, rows) for rows in batches) / max(denominator, 1)
      out[f"eval/lm/{prefix}{label}/CE loss"] = ce
      out[f"eval/lm/{prefix}{label}/PPL"] = float(np.exp(ce))
      for lo, hi in zip(self.buckets, self.buckets[1:]):
        ce_sum, count = 0.0, 0
        for rows in batches:
          pos = rows["targets_position"]
          mask = (rows["targets_segmentation"] != 0) & (pos >= lo) & (pos < hi)
          n = int(mask.sum())
          if n == 0:
            continue
          ce_sum += self._ce_sum(p_eval_step, state, data_sharding, {**rows, "targets_segmentation": mask.astype(np.int32)})
          count += n
        out[f"eval/lm/{prefix}{label}/pos{lo}-{hi}/CE loss"] = ce_sum / count if count else float("nan")
        out[f"eval/lm/{prefix}{label}/pos{lo}-{hi}/tokens"] = count
    return out


def ppl_eval_step(eval_step, pool_size=None):
  """``eval_step`` with the OLMoE3 router on its EMO eval pool, as OLMo-core evaluates in eval mode (``pool_size``
  instead of ``emo_eval_document_expert_pool`` if given; the size is fixed when the step is traced)."""
  from maxtext.models import olmoe3  # pylint: disable=import-outside-toplevel

  def step(*args, **kwargs):
    with olmoe3.emo_eval_pools(pool_size):
      return eval_step(*args, **kwargs)

  step.__name__ = "ppl_eval_step"
  return step
