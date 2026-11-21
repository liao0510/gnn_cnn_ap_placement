"""Dynamic patch/node token packing, masked Transformer and spatial decoding."""
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class PatchCoordinates(layers.Layer):
    def call(self, grid):
        shape = tf.shape(grid)
        x = tf.cast(tf.range(shape[2]), grid.dtype) / tf.cast(tf.maximum(shape[2]-1, 1), grid.dtype)
        y = tf.cast(tf.range(shape[1]), grid.dtype) / tf.cast(tf.maximum(shape[1]-1, 1), grid.dtype)
        xx, yy = tf.meshgrid(x, y)
        return tf.broadcast_to(tf.stack([xx, yy], axis=-1)[None], [shape[0], shape[1], shape[2], 2])


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class PackTokens(layers.Layer):
    def call(self, inputs):
        patch_grid, node_tokens, node_mask = inputs
        shape = tf.shape(patch_grid)
        patches = tf.reshape(patch_grid, [shape[0], shape[1]*shape[2], shape[3]])
        tokens = tf.concat([patches, node_tokens], axis=1)
        valid = tf.concat([tf.ones(tf.shape(patches)[:2], dtype=node_mask.dtype), node_mask], axis=1)
        return tokens, valid


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class TransformerBlock(layers.Layer):
    def __init__(self, width=64, heads=4, **kwargs):
        super().__init__(**kwargs)
        self.width, self.heads = int(width), int(heads)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attention = layers.MultiHeadAttention(num_heads=self.heads, key_dim=self.width//self.heads,
                                                   dropout=0.0)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ff1 = layers.Dense(self.width*2, activation=tf.nn.gelu)
        self.ff2 = layers.Dense(self.width)

    def call(self, inputs, training=None):
        tokens, valid = inputs
        normalized = self.norm1(tokens)
        # Always at least one valid patch token, even with zero real nodes.
        attended = self.attention(normalized, normalized,
                                  attention_mask=valid[:, None, :] > 0, training=training)
        tokens = tokens + attended
        tokens = tokens + self.ff2(self.ff1(self.norm2(tokens)))
        return tokens * valid[..., None]

    def get_config(self):
        return dict(super().get_config(), width=self.width, heads=self.heads)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class UnpackPatches(layers.Layer):
    def call(self, inputs):
        tokens, patch_grid = inputs
        shape = tf.shape(patch_grid)
        return tf.reshape(tokens[:, :shape[1]*shape[2]], shape)

    def compute_output_shape(self, shapes):
        return shapes[1]
