"""Shared map/node/graph adapters. No trial actions or grid-by-client attention."""
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class AdjacencyRows(layers.Layer):
    """Expose normalized observed graph rows, masked and padded to saved slots."""
    def __init__(self, slots, **kwargs):
        super().__init__(**kwargs)
        self.slots = int(slots)

    def call(self, inputs):
        adjacency, mask = inputs
        n = tf.shape(mask)[1]
        tf.debugging.assert_less_equal(n, self.slots)
        a = adjacency * mask[:, :, None] * mask[:, None, :]
        result = tf.pad(a, [[0, 0], [0, 0], [0, self.slots-n]])
        result.set_shape([None, None, self.slots])
        return result

    def compute_output_shape(self, shapes):
        return tuple(shapes[1])+(self.slots,)

    def get_config(self):
        return dict(super().get_config(), slots=self.slots)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class PatchAverages(layers.Layer):
    """Bottom/right padding only; boundary averages exclude padding."""
    def __init__(self, size=16, **kwargs):
        super().__init__(**kwargs)
        self.size = int(size)

    def call(self, raster):
        shape = tf.shape(raster)
        padding = [[0, 0], [0, (-shape[1]) % self.size],
                   [0, (-shape[2]) % self.size], [0, 0]]
        sums = tf.nn.avg_pool2d(tf.pad(raster, padding), self.size, self.size, 'VALID')
        counts = tf.nn.avg_pool2d(tf.pad(tf.ones_like(raster[..., :1]), padding),
                                  self.size, self.size, 'VALID')
        return tf.math.divide_no_nan(sums, counts)

    def compute_output_shape(self, shape):
        return (shape[0], None, None, shape[-1])

    def get_config(self):
        return dict(super().get_config(), size=self.size)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class PatchEntityGraph(layers.Layer):
    """Four-neighbor map graph, connected to each entity's containing patch."""
    def __init__(self, size=16, **kwargs):
        super().__init__(**kwargs)
        self.size = int(size)

    def call(self, inputs):
        entities, patches, nodes, adjacency, mask, raster = inputs
        b, h, w = tf.shape(patches)[0], tf.shape(patches)[1], tf.shape(patches)[2]
        n, p = tf.shape(nodes)[1], h*w
        x, y = tf.meshgrid(tf.range(w), tf.range(h))
        xy = tf.reshape(tf.stack([x, y], -1), [p, 2])
        distance = tf.reduce_sum(tf.abs(xy[:, None]-xy[None, :]), -1)
        patch_edges = tf.broadcast_to(tf.cast(distance <= 1, entities.dtype)[None], [b, p, p])
        realxy = tf.clip_by_value(nodes[..., 2:4], 0., 1.) * tf.cast(
            tf.stack([tf.shape(raster)[2]-1, tf.shape(raster)[1]-1]), nodes.dtype)
        cells = tf.cast(tf.round(realxy), tf.int32) // self.size
        ids = cells[..., 1]*w + cells[..., 0]
        links = tf.one_hot(ids, p, dtype=entities.dtype) * mask[..., None]
        entity_edges = tf.cast(adjacency > 0, entities.dtype)*mask[:, :, None]*mask[:, None, :]
        a = tf.concat([tf.concat([entity_edges, links], -1),
                       tf.concat([tf.transpose(links, [0, 2, 1]), patch_edges], -1)], 1)
        inverse = tf.math.rsqrt(tf.maximum(tf.reduce_sum(a, -1), 1.))
        a = a*inverse[:, :, None]*inverse[:, None, :]
        features = tf.concat([entities*mask[..., None], tf.reshape(patches, [b, p, patches.shape[-1]])], 1)
        valid = tf.concat([mask, tf.ones([b, p], mask.dtype)], 1)
        return features, a, valid

    def get_config(self):
        return dict(super().get_config(), size=self.size)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class SplitPatchEntities(layers.Layer):
    def call(self, inputs):
        features, nodes, patches = inputs
        n, s = tf.shape(nodes)[1], tf.shape(patches)
        return features[:, :n], tf.reshape(features[:, n:], [s[0], s[1], s[2], features.shape[-1]])
