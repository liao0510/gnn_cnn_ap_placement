"""GNN encoder. Shared-input states use an entity/map graph and pointwise decoder."""
import tensorflow as tf
from tensorflow.keras import layers, models
from networks.common.layers import (
    MapOnly, NeighborAggregation, MaskedMean, CoordinateQueries, SpatialSoftmax)
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.common.ap_geometry import with_ap_geometry
from networks.settings import resolve_network_settings


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES, network_settings=None,
                  *, shared_inputs=None):
    s = resolve_network_settings(network_settings)
    shared_inputs = cnn_channels == 25 if shared_inputs is None else shared_inputs
    widths = s['GNN_ONLY_CHANNELS']
    map_input = layers.Input((None, None, cnn_channels), name='map_input')
    node_input = layers.Input((None, node_features), name='node_input')
    adjacency_input = layers.Input((None, None), name='adjacency_input')
    node_mask_input = layers.Input((None,), name='node_mask_input')
    inputs = [map_input, node_input, adjacency_input, node_mask_input]
    entity_features = with_ap_geometry(node_input, node_mask_input, s['GNN_PAIR_CHANNELS'])
    graph_adjacency, graph_mask = adjacency_input, node_mask_input
    if shared_inputs:
        from networks.common.resource_inputs import PatchAverages, PatchEntityGraph, SplitPatchEntities
        from networks.gnn_cnn_bidirectional.layers import ExactNodeSample
        from networks.transformer_network.layers import PatchCoordinates
        patches = PatchAverages(s['GNN_GRID_PATCH_SIZE'], name='map_patch_averages')(map_input)
        positions = PatchCoordinates()(patches)
        patch_features = layers.Dense(widths[0], activation='relu')(
            layers.Concatenate()([patches, positions]))
        local = ExactNodeSample()([map_input, node_input, node_mask_input])
        entity_features = layers.Concatenate()([entity_features, local])
    g = layers.Dense(widths[0], activation='relu')(entity_features)
    if shared_inputs:
        g, graph_adjacency, graph_mask = PatchEntityGraph(s['GNN_GRID_PATCH_SIZE'])(
            [g, patch_features, node_input, adjacency_input, node_mask_input, map_input])
    g = NeighborAggregation()([graph_adjacency, g])
    g = layers.Dense(widths[1], activation='relu')(g)
    g = NeighborAggregation()([graph_adjacency, g])
    g = layers.Dense(widths[2], activation='relu')(g)
    if shared_inputs:
        # Keep a few clients/APs from being diluted by hundreds of map patches.
        entities, patch_output = SplitPatchEntities()([g, node_input, patches])
        graph = layers.Concatenate(name='separate_entity_patch_pool')([
            MaskedMean()([entities, node_mask_input]), layers.GlobalAveragePooling2D()(patch_output)])
    else:
        graph = MaskedMean()([g, graph_mask])
    graph = layers.Dense(s['GNN_ONLY_GLOBAL_UNITS'], activation='relu')(graph)
    spatial = CoordinateQueries()([graph, map_input])
    if shared_inputs:
        from networks.common.lightweight import NodeRaster
        from networks.common.spatial_cnn import ResizeLike
        fields = NodeRaster()([layers.Dense(s['GNN_SPATIAL_CHANNELS'], activation='tanh')(entities),
                               node_input, node_mask_input, map_input])
        coarse = layers.Dense(s['GNN_SPATIAL_CHANNELS'], activation='relu')(patch_output)
        coarse = ResizeLike()([coarse, map_input])
        spatial = layers.Concatenate(name='graph_exact_state_decoder')([spatial, map_input, fields, coarse])
    spatial = layers.Dense(s['GNN_ONLY_SPATIAL_UNITS'], activation='relu')(spatial)
    logits = layers.Dense(1)(spatial)
    actor = SpatialSoftmax(name='actor')(logits)
    v = layers.GlobalAveragePooling2D()(spatial)
    v = layers.Concatenate()([v, graph])
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][0], activation='relu')(v)
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][1], activation='relu')(v)
    critic = layers.Dense(1, name='critic')(v)
    return models.Model(inputs, [actor, critic], name='GNN_only_actor_critic')


if __name__ == "__main__":
    build_network().summary()
