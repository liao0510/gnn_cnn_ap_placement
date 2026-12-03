"""Lightweight early-fusion CNN/GNN: node fields share every CNN scale."""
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
    g, graph = small_graph_encoder(nodes, adjacency, mask, s)
    embedding = layers.Dense(s['GNN_SPATIAL_CHANNELS'], activation='tanh', name='node_spatial_project')(g)
    fields = NodeRaster(name='exact_ap_client_features')([embedding, nodes, mask, raster])
    # The old lite model feeds ONLY raster through this encoder; here node
    # fields participate in local, pooled/dilated and global paths as well.
    early = layers.Concatenate(name='early_spatial_fusion')([raster, fields])
    spatial = light_spatial_encoder(early, s)
    compact = layers.Dense(s['GNN_GLOBAL_CHANNELS'], activation='relu', name='lite_graph_project')(graph)
    graph_map = BroadcastGraph(name='lite_graph_map')([spatial, compact])
    fused = layers.Concatenate(name='lite_fusion')([spatial, fields, graph_map, raster])
    fused = layers.Conv2D(s['FUSION_CHANNELS'], 1, activation='relu', name='lite_fusion_project')(fused)
    fused = layers.SeparableConv2D(s['FUSION_CHANNELS'], 3, padding='same', activation='relu', name='lite_fusion_local')(fused)
    logits = layers.Conv2D(1, 1, name='placement_logits')(fused)
    actor = SpatialSoftmax(name='actor')(logits)
    value = layers.Concatenate()([layers.GlobalAveragePooling2D()(fused), graph])
    value = layers.Dense(s['CRITIC_HIDDEN_UNITS'][0], activation='relu')(value)
    value = layers.Dense(s['CRITIC_HIDDEN_UNITS'][1], activation='relu')(value)
    critic = layers.Dense(1, name='critic')(value)
    return models.Model(inputs, [actor, critic], name='GNN_CNN_early_multiscale_actor_critic')
