"""CNN -> exact-node sampling -> link GNN -> spatial gated CNN decoder."""
from tensorflow.keras import layers,models
from networks.common.layers import SpatialSoftmax,MaskedMean
from networks.common.lightweight import state_inputs,light_spatial_encoder,MaskNodes,NodeRaster
from networks.common.spatial_cnn import ResizeLike,BroadcastGraph
from networks.gnn_cnn_bidirectional.layers import NodeCore,ExactNodeSample,NodeRelations,ResidualLinkMessage
from training_method.Link_relation_features import CORE_NODE_FEATURES,RELATION_FEATURES
from training_method.AP_context_features import MARGIN_NODE_FEATURES
from training_method.Interference_features import (interference_slots, interference_core, INTERFERENCE_CORE_FEATURES,
                                                   INTERFERENCE_PAIR_FEATURES)
from networks.settings import resolve_network_settings, validate_model_widths


def build_network(cnn_channels=9,node_features=MARGIN_NODE_FEATURES,network_settings=None):
    s=resolve_network_settings(network_settings)
    validate_model_widths('networks.gnn_cnn_bidirectional.network',s)
    node_width=s['GNN_LITE_CHANNELS'][0]
    nearby_width,coarse_width,restore_width,global_width=s['BIDIRECTIONAL_CONTEXT_CHANNELS']
    relation_features = RELATION_FEATURES
    if interference_slots(node_features):
        core_width,slots = interference_core(node_features),interference_slots(node_features)
        relation_features = INTERFERENCE_PAIR_FEATURES
    elif node_features in (15,21,MARGIN_NODE_FEATURES):
        core_width,slots=node_features,0
    elif node_features>MARGIN_NODE_FEATURES and (node_features-MARGIN_NODE_FEATURES)%RELATION_FEATURES==0:
        core_width,slots=MARGIN_NODE_FEATURES,(node_features-MARGIN_NODE_FEATURES)//RELATION_FEATURES
    elif node_features>CORE_NODE_FEATURES and (node_features-CORE_NODE_FEATURES)%RELATION_FEATURES==0:
        core_width,slots=CORE_NODE_FEATURES,(node_features-CORE_NODE_FEATURES)//RELATION_FEATURES
    else:
        raise ValueError('Bidirectional model requires v1/v2/v4 core or v3/v5 packed relations')
    inputs=state_inputs(cnn_channels,node_features)
    raster,packed,adjacency,mask=inputs
    core=NodeCore(core_width,name='raw_node_core')(packed)
    cnn=light_spatial_encoder(raster,s)
    local=ExactNodeSample(name='cnn_at_exact_nodes')([cnn,core,mask])
    node_input=layers.Concatenate(name='cnn_to_gnn')([core,local])
    h=layers.Dense(node_width,activation='relu',name='node_embedding')(node_input)
    h=MaskNodes()([h,mask])
    relations,connected=NodeRelations(slots,core_width=core_width,ap_geometry=core_width>=MARGIN_NODE_FEATURES,
                                     relation_features=relation_features,
                                     name='observed_link_relations')([core,packed,adjacency,mask])
    for index in (1,2):
        h=ResidualLinkMessage(node_width,name='residual_link_message'+str(index))([h,relations,connected,mask])
    # Raw features survive the two aggregation rounds without being averaged.
    retained=layers.Concatenate(name='node_identity_skip')([core,local,h])
    embedding=layers.Dense(s['GNN_SPATIAL_CHANNELS'],activation='tanh',name='node_spatial_project')(retained)
    fields=NodeRaster(name='exact_ap_client_features')([embedding,core,mask,raster])
    graph=MaskedMean(name='link_graph_summary')([h,mask])
    global_map=BroadcastGraph()([cnn,layers.Dense(global_width,activation='relu')(graph)])
    nearby=layers.SeparableConv2D(nearby_width,3,padding='same',activation='relu',name='relation_local')(fields)
    coarse=layers.AveragePooling2D(4,padding='same')(fields)
    coarse=layers.SeparableConv2D(coarse_width,3,padding='same',activation='relu')(coarse)
    coarse=layers.AveragePooling2D(2,padding='same')(coarse)
    for rate in (2,4):
        coarse=layers.SeparableConv2D(coarse_width,3,padding='same',dilation_rate=rate,activation='relu')(coarse)
    coarse=layers.Conv2D(restore_width,1,activation='relu')(coarse)
    coarse=ResizeLike(name='restore_relation_context')([coarse,raster])
    context=layers.Concatenate()([fields,nearby,coarse,global_map])
    context=layers.Conv2D(s['CNN_LITE_CHANNELS'][-1],1,activation='relu',name='relation_context')(context)
    gate=layers.Conv2D(s['CNN_LITE_CHANNELS'][-1],1,activation='sigmoid',name='spatial_fusion_gate')(
        layers.Concatenate()([cnn,context,raster]))
    fused=layers.Add(name='gnn_to_cnn')([cnn,layers.Multiply()([gate,context])])
    fused=layers.Concatenate(name='exact_state_skip')([fused,fields,raster])
    fused=layers.Conv2D(s['FUSION_CHANNELS'],1,activation='relu')(fused)
    fused=layers.SeparableConv2D(s['FUSION_CHANNELS'],3,padding='same',activation='relu')(fused)
    logits=layers.Conv2D(1,1,name='placement_logits')(fused)
    actor=SpatialSoftmax(name='actor')(logits)
    value=layers.Concatenate()([layers.GlobalAveragePooling2D()(fused),graph])
    value=layers.Dense(s['CRITIC_HIDDEN_UNITS'][0],activation='relu')(value)
    value=layers.Dense(s['CRITIC_HIDDEN_UNITS'][1],activation='relu')(value)
    critic=layers.Dense(1,name='critic')(value)
    return models.Model(inputs,[actor,critic],name='CNN_GNN_bidirectional_link_actor_critic')
