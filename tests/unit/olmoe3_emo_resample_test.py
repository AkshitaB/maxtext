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

"""emo_resample_per_step (oe-planning#142): EMo pool draws per update, micro-batch, layer and batch shard.

Off (the default), the sparse router's ``rngs.params()`` runs inside a ``jax.shard_map`` whose outputs drop the
stream's counter, so every update and every MoE layer (they share one stream) reuses one key. On:

- ``emo_routing_rng`` derives a replicated key from the stream's saved key, the layer and the draw index, and
  returns the stream unchanged when off;
- ``_emo_mask_logits`` folds in the batch-shard index, so shards holding identical rows draw differently;
- ``train_step`` supplies the optimizer step, and gradient accumulation turns it into ``step * GA + micro-batch``;
- the sparse decoder layer's routing changes with the draw index and the layer when on, and not when off;
- with ``emo_resample_shared_across_layers`` the layer leaves the key: every layer draws the same pool sizes.

Run on CPU with ``XLA_FLAGS=--xla_force_host_platform_device_count=4``.
"""

import functools
import os
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import optax

from maxtext.common import train_state_nnx
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.models.olmoe3 import OLMoE3DecoderLayer
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR

from tests.unit import train_nnx_test as tnt

CHOICES = [16, 24, 32]


def _config(extra=()):
  return pyconfig.initialize(
      [
          "",
          os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
          "model_name=olmoe3-30m",
          "run_name=olmoe3_emo_resample_test",
          "enable_checkpointing=False",
          "scan_layers=False",
          "per_device_batch_size=1",
          "max_target_length=64",
          "dtype=float32",
          "weight_dtype=float32",
          "megablox=False",
          "skip_jax_distributed_system=True",
          "override_model_config=True",
          f"emo_document_expert_pool_choices={CHOICES}",
          *extra,
      ],
  )


def _segments(batch, docs=16, doc_len=4):
  return jnp.broadcast_to(jnp.repeat(jnp.arange(1, docs + 1, dtype=jnp.int32), doc_len)[None], (batch, docs * doc_len))


class EmoRoutingRngTest(unittest.TestCase):
  """Key derivation and the batch-shard fold, on the real router's ``_emo_mask_logits``."""

  @classmethod
  def setUpClass(cls):
    cls.cfg = _config(("sparse_matmul=False",))
    mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    with mesh:
      cls.layer = OLMoE3DecoderLayer(cls.cfg, mesh, MODEL_MODE_TRAIN, layer_idx=1, rngs=nnx.Rngs(params=0))
    cls.data_mesh = Mesh(np.array(jax.devices()[:4]), ("data",))

  def _key(self, layer, draw, impl="unsafe_rbg", shared=False):
    rngs = nnx.Rngs(params=jax.random.key(63, impl=impl))
    draw_token, layer_token = moe.EMO_DRAW_INDEX.set(draw), moe.EMO_LAYER_IDX.set(layer)
    try:
      key, axes = moe.emo_routing_rng(rngs, self.data_mesh, P("data", None, None), None, shared_across_layers=shared)
    finally:
      moe.EMO_DRAW_INDEX.reset(draw_token)
      moe.EMO_LAYER_IDX.reset(layer_token)
    return key, axes, rngs

  def test_off_passes_the_stream_through(self):
    key, axes, rngs = self._key(layer=3, draw=None)
    self.assertIs(key, rngs)
    self.assertEqual(axes, ())

  def test_keys_differ_by_layer_and_draw_and_replay(self):
    for impl in ("unsafe_rbg", "threefry2x32"):
      with self.subTest(impl=impl):
        words = {}
        for layer in (1, 2, 3):
          for draw in (0, 1, 16, 17):
            key, axes, _ = self._key(layer, jnp.asarray(draw, jnp.int32), impl)
            self.assertEqual(axes, ("data",))
            words[(layer, draw)] = tuple(np.asarray(jax.random.key_data(key)).ravel().tolist())
        self.assertEqual(len(set(words.values())), len(words), "every (layer, draw) needs its own key")
        again, _, _ = self._key(2, jnp.asarray(17, jnp.int32), impl)
        self.assertEqual(tuple(np.asarray(jax.random.key_data(again)).ravel().tolist()), words[(2, 17)])

  def test_shared_across_layers_keys_on_draw_only(self):
    def words(layer, draw):
      key, _, _ = self._key(layer, jnp.asarray(draw, jnp.int32), shared=True)
      return tuple(np.asarray(jax.random.key_data(key)).ravel().tolist())

    self.assertEqual(len({words(layer, 5) for layer in (1, 2, 3)}), 1, "every layer must share the draw's key")
    self.assertNotEqual(words(1, 5), words(1, 6))
    unshared, _, _ = self._key(1, jnp.asarray(5, jnp.int32))
    self.assertNotEqual(words(1, 5), tuple(np.asarray(jax.random.key_data(unshared)).ravel().tolist()))

  def test_batch_shards_draw_differently_only_when_on(self):
    """Four data shards hold identical rows: with the fold their pools differ, without it they are copies."""
    batch_per_shard, n_shards = 2, 4
    seg = _segments(batch_per_shard * n_shards)
    one = jax.random.normal(jax.random.PRNGKey(5), (batch_per_shard, seg.shape[1], self.cfg.num_experts), jnp.float32)
    logits = jnp.tile(one, (n_shards, 1, 1))
    router = self.layer.moe_block

    def pools(key, axes):
      def body(x, s, k):
        return jnp.isfinite(router._emo_mask_logits(x, s, k)).sum(axis=-1)  # pylint: disable=protected-access

      mapped = jax.shard_map(
          body, mesh=self.data_mesh, in_specs=(P("data"), P("data"), P()), out_specs=P("data"), check_vma=False
      )
      token = moe.EMO_BATCH_SHARD_AXES.set(axes)
      try:
        return np.asarray(jax.jit(mapped)(logits, seg, key))
      finally:
        moe.EMO_BATCH_SHARD_AXES.reset(token)

    key, axes, _ = self._key(1, jnp.asarray(5, jnp.int32))
    on = pools(key, axes).reshape(n_shards, batch_per_shard, -1)
    self.assertTrue(set(np.unique(on).tolist()) <= set(CHOICES))
    self.assertTrue(any(not np.array_equal(on[0], on[i]) for i in range(1, n_shards)))
    per_doc = on.reshape(n_shards, batch_per_shard, 16, 4)
    self.assertTrue(bool((per_doc == per_doc[..., :1]).all()), "one pool size per document")

    off = pools(jax.random.key(7, impl="unsafe_rbg"), ()).reshape(n_shards, batch_per_shard, -1)
    for i in range(1, n_shards):
      np.testing.assert_array_equal(off[0], off[i])


class _RecordDraw(tnt._TinyDecoder):  # pylint: disable=protected-access
  """Records the EMo draw index each forward pass sees: the last one and the sum over a step's micro-batches."""

  def __init__(self, vocab_size, hidden, rngs):
    super().__init__(vocab_size, hidden, rngs)
    self.last_draw = nnx.Variable(jnp.asarray(-1, jnp.int32))
    self.draw_sum = nnx.Variable(jnp.asarray(0, jnp.int32))

  def __call__(self, *args, **kwargs):
    draw = moe.EMO_DRAW_INDEX.get()
    value = jnp.asarray(-1 if draw is None else draw, jnp.int32)
    self.last_draw[...] = value
    self.draw_sum[...] = self.draw_sum[...] + value
    return super().__call__(*args, **kwargs)


class TrainStepDrawIndexTest(unittest.TestCase):
  """train_step hands the optimizer step to the router; GA makes it step * GA + micro-batch."""

  def _run(self, enabled, ga):
    batch = 4
    cfg = tnt._Cfg(gradient_accumulation_steps=ga, micro_batch_size_to_train_on=batch // ga)  # pylint: disable=protected-access
    cfg.emo_resample_per_step = enabled
    cfg.global_batch_size_to_train_on = batch
    cfg.max_target_length = 4
    model = _RecordDraw(cfg.vocab_size, hidden=4, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(0.01), wrt=nnx.Param)
    graph, state = nnx.split(train_state_nnx.TrainStateNNX(model, optimizer))
    params_shardings = tnt._params_shardings(model) if ga > 1 else None  # pylint: disable=protected-access
    step = jax.jit(functools.partial(pre_train.train_step, graph, cfg, None, params_shardings))
    data = tnt._make_data(batch=batch, vocab=cfg.vocab_size)  # pylint: disable=protected-access
    seen = []
    for _ in range(3):
      state, _ = step(state, data)
      seen.append((int(state.model.last_draw[...]), int(state.model.draw_sum[...])))
      state.model.draw_sum[...] = jnp.asarray(0, jnp.int32)
    self.assertIsNone(moe.EMO_DRAW_INDEX.get())
    return seen

  def test_off_supplies_nothing(self):
    for ga in (1, 2):
      with self.subTest(ga=ga):
        self.assertEqual(self._run(False, ga), [(-1, -ga)] * 3)

  def test_on_supplies_step(self):
    self.assertEqual(self._run(True, 1), [(0, 0), (1, 1), (2, 2)])

  def test_on_with_ga_supplies_step_times_ga_plus_micro_batch(self):
    # GA 2: step s draws 2s and 2s + 1.
    self.assertEqual(self._run(True, 2), [(1, 1), (3, 5), (5, 9)])


class SparseLayerRoutingTest(unittest.TestCase):
  """The sparse decoder layer (DP 4; XLA:CPU has no ragged all-to-all for EP > 1): routing follows the draw index and
  the layer when on, and is frozen when off."""

  @classmethod
  def setUpClass(cls):
    cls.cfg = _config(("sparse_matmul=True", "ici_data_parallelism=4", "ici_fsdp_parallelism=1", "per_device_batch_size=2"))
    cls.mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    with cls.mesh:
      cls.layers = {
          idx: OLMoE3DecoderLayer(cls.cfg, cls.mesh, MODEL_MODE_TRAIN, layer_idx=idx, rngs=nnx.Rngs(params=0))
          for idx in (1, 2)
      }
    batch, seq = 8, 64
    cls.x = jax.random.normal(jax.random.PRNGKey(3), (batch, seq, cls.cfg.emb_dim), jnp.float32)
    cls.seg = _segments(batch)
    cls.pos = jnp.broadcast_to(jnp.arange(seq), (batch, seq))

  def _out(self, layer_idx, draw, params_from=1):
    layer = self.layers[layer_idx]
    if params_from != layer_idx:  # same weights, different layer index
      nnx.update(layer, nnx.state(self.layers[params_from], nnx.Param))
    token = moe.EMO_DRAW_INDEX.set(None if draw is None else jnp.asarray(draw, jnp.int32))
    try:
      with self.mesh:
        out = layer(self.x, self.seg, self.pos, True, MODEL_MODE_TRAIN)
    finally:
      moe.EMO_DRAW_INDEX.reset(token)
    return np.asarray(out[0] if isinstance(out, tuple) else out)

  def test_off_is_frozen(self):
    np.testing.assert_array_equal(self._out(1, None), self._out(1, None))

  def test_on_varies_with_draw_and_replays(self):
    a, b = self._out(1, 10), self._out(1, 11)
    self.assertFalse(np.allclose(a, b), "a new draw index must change the pools")
    np.testing.assert_array_equal(self._out(1, 10), a)

  def test_on_varies_with_layer(self):
    self.assertFalse(np.allclose(self._out(1, 10), self._out(2, 10, params_from=1)), "layers must draw independently")

  def test_moe_block_without_layer_index_raises(self):
    layer = self.layers[1]
    token = moe.EMO_DRAW_INDEX.set(jnp.asarray(0, jnp.int32))
    try:
      with self.mesh, self.assertRaisesRegex(ValueError, "EMO_LAYER_IDX"):
        layer.moe_block(
            layer.latent_down(self.x), gate_inputs=self.x, input_ids=self.seg, precomputed_gate_logits=None
        )
    finally:
      moe.EMO_DRAW_INDEX.reset(token)


class SparseLayerSharedAcrossLayersTest(SparseLayerRoutingTest):
  """emo_resample_shared_across_layers: the same pool sizes in every layer, still redrawn with the draw index."""

  @classmethod
  def setUpClass(cls):
    cls.cfg = _config(
        (
            "sparse_matmul=True",
            "ici_data_parallelism=4",
            "ici_fsdp_parallelism=1",
            "per_device_batch_size=2",
            "emo_resample_shared_across_layers=True",
        )
    )
    cls.mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    with cls.mesh:
      cls.layers = {
          idx: OLMoE3DecoderLayer(cls.cfg, cls.mesh, MODEL_MODE_TRAIN, layer_idx=idx, rngs=nnx.Rngs(params=0))
          for idx in (1, 2)
      }
    batch, seq = 8, 64
    cls.x = jax.random.normal(jax.random.PRNGKey(3), (batch, seq, cls.cfg.emb_dim), jnp.float32)
    cls.seg = _segments(batch)
    cls.pos = jnp.broadcast_to(jnp.arange(seq), (batch, seq))

  def test_on_varies_with_layer(self):
    np.testing.assert_array_equal(self._out(1, 10), self._out(2, 10, params_from=1), "layers must share the pools")


if __name__ == "__main__":
  unittest.main()
