"""CNN encoder; shared-input states project node/edge rows without a GNN."""
import tensorflow as tf
from tensorflow.keras import layers, models
from networks.common.layers import (
    MapOnly, NeighborAggregation, MaskedMean, CoordinateQueries, SpatialSoftmax)
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.settings import resolve_network_settings


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES, network_settings=None,
                  *, shared_inputs=None):
    s = resolve_network_settings(network_settings)
    shared_inputs = cnn_channels == 25 if shared_inputs is None else shared_inputs
    widths = s['CNN_ONLY_CHANNELS']
    map_input = layers.Input((None, None, cnn_channels), name='map_input')
    node_input = layers.Input((None, node_features), name='node_input')
    adjacency_input = layers.Input((None, None), name='adjacency_input')
    node_mask_input = layers.Input((None,), name='node_mask_input')
    inputs = [map_input, node_input, adjacency_input, node_mask_input]
    x = MapOnly(name='map_only')(inputs)
    if shared_inputs:
        from networks.common.resource_inputs import AdjacencyRows
        from networks.common.lightweight import NodeRaster, MaskNodes
        from training_method.Interference_features import interference_slots
        edges = AdjacencyRows(interference_slots(node_features))([adjacency_input, node_mask_input])
        values = layers.Concatenate()([node_input, edges])
        values = MaskNodes()([values, node_mask_input])
        values = layers.Dense(s['CNN_NODE_CHANNELS'], activation='tanh', name='pointwise_node_project')(values)
        fields = NodeRaster(name='cnn_exact_node_inputs')([values, node_input, node_mask_input, map_input])
        x = layers.Concatenate(name='cnn_shared_inputs')([x, fields])
    x = layers.Conv2D(widths[0], 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(widths[1], 3, padding='same', activation='relu', dilation_rate=2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(widths[2], 3, padding='same', activation='relu', dilation_rate=4)(x)
    x = layers.Conv2D(widths[3], 3, padding='same', activation='relu')(x)
    logits = layers.Conv2D(1, 1, padding='same')(x)
    actor = SpatialSoftmax(name='actor')(logits)
    v = layers.GlobalAveragePooling2D()(x)
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][0], activation='relu')(v)
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][1], activation='relu')(v)
    critic = layers.Dense(1, name='critic')(v)
    return models.Model(inputs, [actor, critic], name='CNN_only_actor_critic')


if __name__ == "__main__":
    build_network().summary()
