"""Typed observed relations; no candidate RF simulation or new state fields."""
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class RelationStatistics(layers.Layer):
    """Separate service/interference/unmet/AP-AP/client-context statistics.

    Every group retains count, raw feature sum/max and learned message sum/max.
    Unmet overlaps service/interference intentionally. Unknown and padded pairs
    never contribute. Unassociated and below-threshold observations remain usable.
    The interference group excludes the reference desired AP, including when a
    client is unassociated. Sum interference shares/losses, never dBm powers.
    """
    def call(self, inputs):
        core, relations, connected, mask = inputs
        count = tf.shape(core)[1]
        own = core[:, :, None, :]
        other = core[:, None, :, :]
        real = (mask[:, :, None] > 0) & (mask[:, None, :] > 0)
        off_diagonal = ~tf.eye(count, dtype=tf.bool)[None]
        ap = core[..., 0] > .5
        client = core[..., 1] > .5
        cross = (ap[:, :, None] & client[:, None, :]) | (client[:, :, None] & ap[:, None, :])
        shape = tf.stack([tf.shape(core)[0], count, count, tf.shape(core)[-1]])
        client_values = tf.where(client[:, :, None, None], tf.broadcast_to(own, shape), tf.broadcast_to(other, shape))
        positive = client_values[..., 7] > 0
        known = real & cross & (relations[..., 0] > .5) & positive
        service = known & (relations[..., 5] > .5)
        interference = known & (relations[..., 7] > .5) & (relations[..., 6] < .5)
        unmet = known & ((client_values[..., 14] > 1e-9) | (client_values[..., 10] < .5))
        aa = real & off_diagonal & ap[:, :, None] & ap[:, None, :] & (connected > 0)
        cc = real & off_diagonal & client[:, :, None] & client[:, None, :] & (connected > 0)
        groups = tf.stack([service, interference, unmet, aa, cc], axis=-1)
        # Existing normalized physical quantities, not new observations. Positive
        # deficit retains worst vulnerable client instead of averaging it away.
        raw = tf.stack([client_values[..., 7], client_values[..., 13], client_values[..., 14],
            client_values[..., 17], client_values[..., 18], client_values[..., 29],
            tf.maximum(-client_values[..., 30], 0.), client_values[..., 11],
            relations[..., 8], relations[..., 9]], axis=-1)
        raw *= tf.cast(known, raw.dtype)[..., None]
        return tf.cast(groups, core.dtype), raw


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class CountSumMax(layers.Layer):
    """Return [count, sum, max] per group, with exact zero for empty groups."""
    def call(self, inputs):
        values, groups = inputs
        expanded = values[..., None, :]  # B, own, neighbor, group, feature
        valid = groups[..., None] > 0
        counts = tf.reduce_sum(groups, axis=2)
        totals = tf.reduce_sum(tf.where(valid, expanded, tf.zeros_like(expanded)), axis=2)
        peaks = tf.reduce_max(tf.where(valid, expanded, tf.cast(-1e30, values.dtype)), axis=2)
        peaks = tf.where(counts[..., None] > 0, peaks, tf.zeros_like(peaks))
        result = tf.concat([counts[..., None], totals, peaks], axis=-1)
        shape = tf.shape(result)
        width = groups.shape[-1] * (1 + 2 * values.shape[-1])
        return tf.reshape(result, [shape[0], shape[1], width])


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class TypedRelationMessage(layers.Layer):
    def __init__(self, width=32, **kwargs):
        super().__init__(**kwargs)
        self.width = int(width)
        self.hidden = layers.Dense(self.width, activation='relu')
        self.message = layers.Dense(self.width, activation='tanh')
        self.pool = CountSumMax()
        self.update = layers.Dense(self.width, activation='relu')
        self.identity = layers.Dense(self.width, use_bias=False)
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, inputs):
        h, relations, groups, raw_summary, mask = inputs
        shape = tf.stack([tf.shape(h)[0], tf.shape(h)[1], tf.shape(h)[1], tf.shape(h)[-1]])
        own = tf.broadcast_to(h[:, :, None, :], shape)
        other = tf.broadcast_to(h[:, None, :, :], shape)
        valid = tf.reduce_any(groups > 0, axis=-1)
        pair = tf.concat([own, other, relations], axis=-1)
        pair = tf.where(valid[..., None], pair, tf.zeros_like(pair))
        messages = self.message(self.hidden(pair))
        summary = self.pool([messages, groups])
        update = self.update(tf.concat([h, raw_summary, summary], axis=-1))
        return self.norm(self.identity(h) + update) * mask[..., None]

    def get_config(self):
        return dict(super().get_config(), width=self.width)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class EntityReadout(layers.Layer):
    """Separate AP/client count/sum/max graph summaries; ignore padded rows."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pool = CountSumMax()

    def call(self, inputs):
        values, core, mask = inputs
        groups = core[..., :2] * mask[..., None]
        return self.pool([values[:, None], groups[:, None]])[:, 0]
