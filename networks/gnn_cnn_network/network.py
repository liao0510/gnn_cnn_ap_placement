"""Lightweight CNN + GNN baseline, without any learned attention."""
from tensorflow.keras import layers, models
from networks.common.layers import SpatialSoftmax
from networks.common.spatial_cnn import BroadcastGraph
from networks.common.lightweight import (state_inputs, light_spatial_encoder,
                                         small_graph_encoder, NodeRaster)
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.settings import resolve_network_settings


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES, network_settings=None):
    s = resolve_network_settings(network_settings)
    inputs = state_inputs(cnn_channels, node_features)
    raster, nodes, adjacency, mask = inputs
    spatial = light_spatial_encoder(raster, s)
    g, graph = small_graph_encoder(nodes, adjacency, mask, s)
    node_fields = layers.Dense(s['GNN_SPATIAL_CHANNELS'], activation='tanh', name='node_spatial_project')(g)
    node_fields = NodeRaster(name='exact_ap_client_features')([node_fields, nodes, mask, raster])
    graph_compact = layers.Dense(s['GNN_GLOBAL_CHANNELS'], activation='relu', name='lite_graph_project')(graph)
    graph_map = BroadcastGraph(name='lite_graph_map')([spatial, graph_compact])
    fused = layers.Concatenate(name='lite_fusion')([spatial, node_fields, graph_map, raster])
    fused = layers.Conv2D(s['FUSION_CHANNELS'], 1, activation='relu', name='lite_fusion_project')(fused)
    fused = layers.SeparableConv2D(s['FUSION_CHANNELS'], 3, padding='same', activation='relu', name='lite_fusion_local')(fused)
    logits = layers.Conv2D(1, 1, name='placement_logits')(fused)
    actor = SpatialSoftmax(name='actor')(logits)
    value = layers.Concatenate()([layers.GlobalAveragePooling2D()(fused), graph])
    value = layers.Dense(s['CRITIC_HIDDEN_UNITS'][0], activation='relu')(value)
    value = layers.Dense(s['CRITIC_HIDDEN_UNITS'][1], activation='relu')(value)
    critic = layers.Dense(1, name='critic')(value)
    return models.Model(inputs, [actor, critic], name='GNN_CNN_spatial_lite_actor_critic')
