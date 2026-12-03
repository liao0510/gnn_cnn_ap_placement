"""Small multiscale raster encoder and spatially aligned GNN features."""
import tensorflow as tf
from tensorflow.keras import layers
from networks.common.layers import MaskedMean, NeighborAggregation
from networks.common.spatial_cnn import ResizeLike, BroadcastGraph
from networks.common.ap_geometry import with_ap_geometry
from networks.settings import resolve_network_settings


def state_inputs(cnn_channels, node_features):
    return [layers.Input((None, None, cnn_channels), name='map_input'),
            layers.Input((None, node_features), name='node_input'),
            layers.Input((None, None), name='adjacency_input'),
            layers.Input((None,), name='node_mask_input')]


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class MaskNodes(layers.Layer):
    def call(self, inputs):
        return inputs[0] * inputs[1][..., None]


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class NodeRaster(layers.Layer):
    """Scatter node embeddings at exact cells, separating AP/client channels.

    Cost is O(B*N*C + B*H*W*C), not candidate-by-node attention. Coincident
    nodes add; padded nodes contribute zero. State coordinates are normalized.
    """
    def call(self, inputs):
        embeddings, nodes, mask, reference = inputs
        shape = tf.shape(reference)
        batch, height, width = shape[0], shape[1], shape[2]
        count = tf.shape(nodes)[1]
        xy = tf.clip_by_value(nodes[..., 2:4], 0., 1.)
        xs = tf.cast(tf.round(xy[..., 0] * tf.cast(width - 1, xy.dtype)), tf.int32)
        ys = tf.cast(tf.round(xy[..., 1] * tf.cast(height - 1, xy.dtype)), tf.int32)
        bids = tf.broadcast_to(tf.range(batch)[:, None], [batch, count])
        indices = tf.reshape(tf.stack([bids, ys, xs], axis=-1), [-1, 3])
        fields = []
        for kind in (0, 1):
            values = embeddings * (mask * nodes[..., kind])[..., None]
            fields.append(tf.scatter_nd(indices, tf.reshape(values, [-1, tf.shape(values)[-1]]),
                                        [batch, height, width, tf.shape(values)[-1]]))
        return tf.concat(fields, axis=-1)

    def compute_output_shape(self, shapes):
        return (shapes[3][0], shapes[3][1], shapes[3][2], shapes[0][-1] * 2)


def light_spatial_encoder(raster, network_settings=None):
    """Narrow full-resolution path, cheap coarse context, exact raw skip."""
    local_width, coarse_width, context_width, global_width, restore_width, output_width = resolve_network_settings(network_settings)['CNN_LITE_CHANNELS']
    local = layers.Conv2D(local_width, 3, padding='same', activation='relu', name='lite_local')(raster)
    coarse = layers.AveragePooling2D(4, padding='same', name='lite_pool4')(local)
    coarse = layers.SeparableConv2D(coarse_width, 3, padding='same', activation='relu', name='lite_coarse')(coarse)
    coarse = layers.AveragePooling2D(2, padding='same', name='lite_pool8')(coarse)
    for rate in (1, 2, 4):
        coarse = layers.SeparableConv2D(context_width, 3, padding='same', dilation_rate=rate,
                                      activation='relu', name='lite_context_d'+str(rate))(coarse)
    pooled = layers.GlobalAveragePooling2D(name='lite_global_pool')(coarse)
    pooled = layers.Dense(global_width, activation='relu', name='lite_global_project')(pooled)
    global_map = BroadcastGraph(name='lite_global_map')([local, pooled])
    coarse = layers.Conv2D(restore_width, 1, activation='relu', name='lite_coarse_project')(coarse)
    coarse = ResizeLike(name='lite_restore_grid')([coarse, raster])
    fused = layers.Concatenate(name='lite_exact_skip')([local, coarse, global_map, raster])
    return layers.Conv2D(output_width, 1, activation='relu', name='lite_features')(fused)


def small_graph_encoder(nodes, adjacency, mask, network_settings=None):
    settings = resolve_network_settings(network_settings)
    widths = settings['GNN_LITE_CHANNELS']
    g = layers.Dense(widths[0], activation='relu', name='lite_node_embed')(
        with_ap_geometry(nodes, mask, settings['GNN_PAIR_CHANNELS']))
    g = MaskNodes(name='lite_node_mask0')([g, mask])
    for step in (1, 2):
        g = NeighborAggregation(name='lite_message'+str(step))([adjacency, g])
        g = layers.Dense(widths[step], activation='relu', name='lite_graph_dense'+str(step))(g)
        g = MaskNodes(name='lite_node_mask'+str(step))([g, mask])
    graph = MaskedMean(name='lite_graph_pool')([g, mask])
    return g, graph
