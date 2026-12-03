"""Pair-conditioned observed interference messages, independent of Mesh edges."""
import tensorflow as tf
from tensorflow.keras import layers
from networks.common.ap_geometry import APGeometryContext
from training_method.Interference_features import (INTERFERENCE_CORE_FEATURES,
    INTERFERENCE_PAIR_FEATURES)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class ObservedInterferenceContext(layers.Layer):
    """Encode each (own node, other node, measured link) BEFORE mean/max pooling.

    Failed/unassociated and non-Mesh AP-client pairs participate. Padded,
    AP-AP and client-client pairs do not. Graph reasoning never creates a
    physical connection. O(B*N^2*width), with no grid-by-node attention.
    """
    def __init__(self, slots, width=8, core_width=INTERFERENCE_CORE_FEATURES, **kwargs):
        super().__init__(**kwargs)
        self.slots, self.width = int(slots), int(width)
        self.core_width = int(core_width)
        self.geometry = APGeometryContext(width=self.width)
        self.pair_hidden = layers.Dense(self.width, activation='relu')
        self.pair_output = layers.Dense(self.width, activation='relu')

    def call(self, inputs):
        packed, mask = inputs
        shape = tf.shape(packed)
        batch, count = shape[0], shape[1]
        tf.debugging.assert_less_equal(count, self.slots)
        core = packed[..., :self.core_width] * mask[..., None]
        physical = tf.reshape(packed[..., self.core_width:],
                              [batch, count, self.slots, INTERFERENCE_PAIR_FEATURES])[:, :, :count]
        ap, client = core[..., 0] > .5, core[..., 1] > .5
        cross = (ap[:, :, None] & client[:, None, :]) | (client[:, :, None] & ap[:, None, :])
        valid = cross & (mask[:, :, None] > 0) & (mask[:, None, :] > 0) & (physical[..., 0] > .5)
        # Clear invalid values before the MLP as well as before aggregation.
        physical = tf.where(valid[..., None], physical, tf.zeros_like(physical))
        pair_shape = [batch, count, count, self.core_width]
        own = tf.broadcast_to(core[:, :, None], pair_shape)
        other = tf.broadcast_to(core[:, None, :], pair_shape)
        relative = other[..., 33:35] - own[..., 33:35]
        distance = tf.sqrt(tf.reduce_sum(tf.square(relative), axis=-1, keepdims=True) + 1e-12)
        messages = self.pair_output(self.pair_hidden(tf.concat([own, other, physical, relative, distance], -1)))
        messages *= tf.cast(valid, messages.dtype)[..., None]
        mean = tf.math.divide_no_nan(tf.reduce_sum(messages, axis=2),
                                    tf.reduce_sum(tf.cast(valid, messages.dtype), axis=2, keepdims=True))
        maximum = tf.reduce_max(messages, axis=2)
        geometry = self.geometry([core[..., :35], mask])[..., 35:]
        return tf.concat([core, geometry, mean, maximum], -1) * mask[..., None]

    def compute_output_shape(self, shapes):
        return tuple(shapes[0][:-1]) + (self.core_width + 4*self.width,)

    def get_config(self):
        return dict(super().get_config(), slots=self.slots, width=self.width, core_width=self.core_width)
