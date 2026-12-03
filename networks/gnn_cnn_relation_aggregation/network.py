"""CNN -> typed GNN statistics -> gated spatial decoder, independent of old models."""
from tensorflow.keras import layers, models
from networks.common.layers import SpatialSoftmax
from networks.common.lightweight import state_inputs, light_spatial_encoder, MaskNodes, NodeRaster
from networks.common.spatial_cnn import ResizeLike, BroadcastGraph
from networks.gnn_cnn_bidirectional.layers import NodeCore, ExactNodeSample, NodeRelations
from networks.gnn_cnn_relation_aggregation.layers import (
    RelationStatistics, CountSumMax, TypedRelationMessage, EntityReadout)
from training_method.Interference_features import interference_slots, interference_core, INTERFERENCE_PAIR_FEATURES
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.settings import resolve_network_settings


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES, network_settings=None):
    s = resolve_network_settings(network_settings)
    slots = interference_slots(node_features)
    if not slots:
        raise ValueError('Relation aggregation requires interference_pairs_v6 or resource_pressure_v7 inputs')
    core_width = interference_core(node_features)
    inputs = state_inputs(cnn_channels, node_features)
    raster, packed, adjacency, mask = inputs
    core = NodeCore(core_width, name='raw_node_core')(packed)
    cnn = light_spatial_encoder(raster, s)
    local = ExactNodeSample(name='cnn_at_exact_nodes')([cnn, core, mask])
    h = layers.Dense(s['GNN_LITE_CHANNELS'][0], activation='relu', name='node_embedding')(
        layers.Concatenate()([core, local]))
    h = MaskNodes()([h, mask])
    relations, connected = NodeRelations(slots, core_width=core_width, ap_geometry=True,
        relation_features=INTERFERENCE_PAIR_FEATURES, name='observed_link_relations')([core, packed, adjacency, mask])
    groups, raw = RelationStatistics(name='separate_relation_roles')([core, relations, connected, mask])
    raw_summary = CountSumMax(name='raw_relation_count_sum_max')([raw, groups])
    for step, width in enumerate(s['GNN_LITE_CHANNELS'][1:], 1):
        h = TypedRelationMessage(width, name='typed_relation_message'+str(step))(
            [h, relations, groups, raw_summary, mask])
    retained = layers.Concatenate(name='node_identity_statistics_skip')([core, local, h, raw_summary])
    embedding = layers.Dense(s['GNN_SPATIAL_CHANNELS'], activation='tanh', name='node_spatial_project')(retained)
    fields = NodeRaster(name='exact_ap_client_features')([embedding, core, mask, raster])
    graph = EntityReadout(name='entity_count_sum_max')([retained, core, mask])
    nearby_width, coarse_width, restore_width, global_width = s['BIDIRECTIONAL_CONTEXT_CHANNELS']
    global_map = BroadcastGraph()([cnn, layers.Dense(global_width, activation='relu')(graph)])
    nearby = layers.SeparableConv2D(nearby_width, 3, padding='same', activation='relu', name='relation_local')(fields)
    coarse = layers.AveragePooling2D(4, padding='same')(fields)
    coarse = layers.SeparableConv2D(coarse_width, 3, padding='same', activation='relu')(coarse)
    coarse = layers.AveragePooling2D(2, padding='same')(coarse)
    for rate in (2, 4):
        coarse = layers.SeparableConv2D(coarse_width, 3, padding='same', dilation_rate=rate, activation='relu')(coarse)
    coarse = layers.Conv2D(restore_width, 1, activation='relu')(coarse)
    coarse = ResizeLike(name='restore_relation_context')([coarse, raster])
    context = layers.Conv2D(s['CNN_LITE_CHANNELS'][-1], 1, activation='relu', name='relation_context')(
        layers.Concatenate()([fields, nearby, coarse, global_map]))
    gate = layers.Conv2D(s['CNN_LITE_CHANNELS'][-1], 1, activation='sigmoid', name='spatial_fusion_gate')(
        layers.Concatenate()([cnn, context, raster]))
    fused = layers.Add(name='gnn_to_cnn')([cnn, layers.Multiply()([gate, context])])
    fused = layers.Concatenate(name='exact_state_skip')([fused, fields, raster])
    fused = layers.Conv2D(s['FUSION_CHANNELS'], 1, activation='relu')(fused)
    fused = layers.SeparableConv2D(s['FUSION_CHANNELS'], 3, padding='same', activation='relu')(fused)
    actor = SpatialSoftmax(name='actor')(layers.Conv2D(1, 1, name='placement_logits')(fused))
    value = layers.Concatenate()([layers.GlobalAveragePooling2D()(fused), graph])
    for width in s['CRITIC_HIDDEN_UNITS']:
        value = layers.Dense(width, activation='relu')(value)
    return models.Model(inputs, [actor, layers.Dense(1, name='critic')(value)],
                        name='CNN_GNN_typed_count_sum_max_actor_critic')
