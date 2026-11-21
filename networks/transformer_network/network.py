"""Two-block patch/node Transformer with exact-grid convolutional decoder.

This is a task-specific Transformer baseline, not a pure ViT classifier. Graph
edges are unused: nodes supply AP/client positions and their current service
features. All 9 raster channels remain available through the local/raw skip.
"""
from tensorflow.keras import layers, models
from networks.common.layers import MaskedMean, SpatialSoftmax
from networks.common.lightweight import state_inputs, MaskNodes
from networks.common.spatial_cnn import ResizeLike
from networks.transformer_network.layers import (PatchCoordinates, PackTokens,
                                                  TransformerBlock, UnpackPatches)
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from networks.common.ap_geometry import with_ap_geometry


def build_network(cnn_channels=CNN_CHANNELS, node_features=NODE_FEATURES):
    inputs = state_inputs(cnn_channels, node_features)
    raster, nodes, adjacency, node_mask = inputs
    # 200x200 -> 13x13 patches. Self-attention sees 169 + MAX_NODES tokens,
    # rather than 40,000 grid-cell tokens. SAME padding supports odd maps.
    patches = layers.Conv2D(64, 16, strides=16, padding='same', name='patch_embedding')(raster)
    positions = PatchCoordinates(name='patch_coordinates')(patches)
    positions = layers.Dense(64, name='patch_position_embedding')(positions)
    patches = layers.Add(name='positioned_patches')([patches, positions])
    node_tokens = layers.Dense(64, name='node_token_embedding')(with_ap_geometry(nodes, node_mask))
    node_tokens = MaskNodes(name='masked_node_tokens')([node_tokens, node_mask])
    tokens, valid = PackTokens(name='patch_node_tokens')([patches, node_tokens, node_mask])
    for index in (1, 2):
        tokens = TransformerBlock(name='transformer_block'+str(index))([tokens, valid])
    tokens = layers.LayerNormalization(epsilon=1e-6, name='transformer_output_norm')(tokens)
    coarse = UnpackPatches(name='unpack_patch_grid')([tokens, patches])
    coarse = layers.Conv2D(16, 1, activation='relu', name='patch_decoder_project')(coarse)
    coarse = ResizeLike(name='patch_restore_grid')([coarse, raster])
    local = layers.Conv2D(12, 3, padding='same', activation='relu', name='transformer_local_detail')(raster)
    fused = layers.Concatenate(name='transformer_exact_skip')([coarse, local, raster])
    fused = layers.Conv2D(16, 1, activation='relu', name='transformer_decoder')(fused)
    logits = layers.Conv2D(1, 1, name='placement_logits')(fused)
    actor = SpatialSoftmax(name='actor')(logits)
    value = MaskedMean(name='token_pool')([tokens, valid])
    value = layers.Dense(64, activation='relu')(value)
    value = layers.Dense(32, activation='relu')(value)
    critic = layers.Dense(1, name='critic')(value)
    return models.Model(inputs, [actor, critic], name='patch_node_transformer_actor_critic')
