import tensorflow as tf
from tensorflow.keras import layers, models
from networks.common.spatial_cnn import build_spatial_encoder, BroadcastGraph
from networks.gnn_cnn_attention.client_attention import SpatialClientAttention
from networks.gnn_cnn_attention.ap_attention import SpatialAPAttention
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.common.ap_geometry import with_ap_geometry
from networks.settings import resolve_network_settings


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES, network_settings=None):
    s = resolve_network_settings(network_settings)
    widths = s['ATTENTION_GNN_CHANNELS']
    map_input = layers.Input((None, None, cnn_channels), name='map_input')
    node_input = layers.Input((None, node_features), name='node_input')
    adjacency_input = layers.Input((None, None), name='adjacency_input')
    node_mask_input = layers.Input((None,), name='node_mask_input')

    cnn_feature = build_spatial_encoder(map_input, s)

    # Simple GCN-style message passing. A is normalized by Network_state.
    g = layers.Dense(widths[0], activation='relu')(with_ap_geometry(node_input, node_mask_input, s['GNN_PAIR_CHANNELS']))
    g = layers.Lambda(lambda z: tf.matmul(z[0], z[1]))([adjacency_input, g])
    g = layers.Dense(widths[1], activation='relu')(g)
    g = layers.Lambda(lambda z: tf.matmul(z[0], z[1]))([adjacency_input, g])
    g = layers.Dense(widths[2], activation='relu')(g)

    mask = layers.Lambda(lambda m: tf.expand_dims(m, -1))(node_mask_input)
    g = layers.Multiply()([g, mask])
    graph_sum = layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(g)
    node_count = layers.Lambda(lambda m: tf.maximum(tf.reduce_sum(m, axis=1, keepdims=True), 1.0))(node_mask_input)
    graph_feature = layers.Lambda(lambda z: z[0] / z[1])([graph_sum, node_count])
    graph_feature = layers.Dense(s['ATTENTION_GRAPH_UNITS'], activation='relu')(graph_feature)

    # Preserve global context, and add a spatially aligned per-client path.
    graph_compact = layers.Dense(s['ATTENTION_GLOBAL_CHANNELS'], activation='relu', name='graph_spatial_projection')(graph_feature)
    graph_spatial = BroadcastGraph(name='graph_spatial')([cnn_feature, graph_compact])
    client_spatial = SpatialClientAttention(units=s['ATTENTION_UNITS'], name='client_spatial_attention')(
        [cnn_feature, g, node_input, node_mask_input])
    ap_spatial = SpatialAPAttention(units=s['ATTENTION_UNITS'], name='ap_spatial_attention')(
        [cnn_feature, g, node_input, node_mask_input, adjacency_input])
    fused = layers.Concatenate(name='spatial_graph_fusion')(
        [cnn_feature, graph_spatial, client_spatial, ap_spatial])
    fused = layers.Conv2D(s['ATTENTION_FUSION_CHANNELS'], 3, padding='same', activation='relu', name='fused_features')(fused)

    logits = layers.Conv2D(1, 1, padding='same')(fused)
    def spatial_softmax(t):
        shape = tf.shape(t)
        flat = tf.reshape(t, [shape[0], -1])
        flat -= tf.reduce_max(flat, axis=-1, keepdims=True)
        p = tf.nn.softmax(flat)
        p = tf.clip_by_value(p, 1e-7, 1.0)
        p /= tf.reduce_sum(p, axis=-1, keepdims=True)
        return tf.reshape(p, shape)
    actor = layers.Lambda(spatial_softmax, name='actor')(logits)

    v = layers.GlobalAveragePooling2D()(fused)
    v = layers.Concatenate()([v, graph_feature])
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][0], activation='relu')(v)
    v = layers.Dense(s['BASELINE_CRITIC_UNITS'][1], activation='relu')(v)
    critic = layers.Dense(1, name='critic')(v)
    return models.Model([map_input, node_input, adjacency_input, node_mask_input], [actor, critic],
                        name='GNN_CNN_client_ap_attention_actor_critic')

if __name__ == "__main__":
    model = build_network()
    model.summary()
