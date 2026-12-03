"""Small all-AP pair encoder for v4 states; independent of physical Mesh edges."""
import tensorflow as tf
from tensorflow.keras import layers
from training_method.AP_context_features import MARGIN_NODE_FEATURES


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class APGeometryContext(layers.Layer):
    """O(N^2) node pairs, never grid-by-node attention; permutation equivariant.

    Coordinates 33:35 are meters / a saved fixed scale, so rectangular maps
    retain correct physical distances. Pair pooling includes non-Mesh APs.
    """
    def __init__(self, width=8, **kwargs):
        super().__init__(**kwargs)
        self.width = int(width)
        self.pair_hidden = layers.Dense(self.width, activation='relu')
        self.pair_output = layers.Dense(self.width, activation='relu')

    def call(self, inputs):
        nodes, mask = inputs
        n = tf.shape(nodes)[1]
        shape = [tf.shape(nodes)[0], n, n, MARGIN_NODE_FEATURES]
        core = nodes[..., :MARGIN_NODE_FEATURES]
        own = tf.broadcast_to(core[:, :, None], shape)
        other = tf.broadcast_to(core[:, None, :], shape)
        relative = other[..., 33:35] - own[..., 33:35]
        distance = tf.sqrt(tf.reduce_sum(tf.square(relative), axis=-1, keepdims=True) + 1e-12)
        ap = (mask > 0) & (core[..., 0] > .5)
        valid = ap[:, :, None] & ap[:, None, :] & ~tf.eye(n, dtype=tf.bool)[None]
        pairs = self.pair_output(self.pair_hidden(tf.concat([own, other, relative, distance], -1)))
        pairs *= tf.cast(valid, pairs.dtype)[..., None]
        mean = tf.math.divide_no_nan(tf.reduce_sum(pairs, axis=2),
                                    tf.reduce_sum(tf.cast(valid, pairs.dtype), axis=2, keepdims=True))
        maximum = tf.reduce_max(pairs, axis=2)
        return tf.concat([nodes, mean, maximum], axis=-1) * mask[..., None]

    def compute_output_shape(self, shapes):
        return tuple(shapes[0][:-1]) + (shapes[0][-1] + 2*self.width,)

    def get_config(self):
        return dict(super().get_config(), width=self.width)


def with_ap_geometry(nodes, mask, pair_channels=8):
    from training_method.Interference_features import interference_slots, interference_core
    slots = interference_slots(nodes.shape[-1])
    if slots:
        from networks.common.interference import ObservedInterferenceContext
        return ObservedInterferenceContext(slots, width=pair_channels, core_width=interference_core(nodes.shape[-1]), name='observed_interference_pairs')([nodes, mask])
    # Keep all historic builders/weights exactly unchanged for v1/v2/v3.
    if nodes.shape[-1] == MARGIN_NODE_FEATURES:
        return APGeometryContext(width=pair_channels, name='ap_pair_geometry')([nodes, mask])
    return nodes
