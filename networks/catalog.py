"""Architecture identities without importing TensorFlow or project config."""

DEFAULT_MODULE = 'networks.gnn_cnn_attention.network'
MODELS = {
    'networks.cnn_network.network': ('cnn_only_v1', 'CNN'),
    'networks.gnn_network.network': ('gnn_only_v1', 'GNN'),
    DEFAULT_MODULE: ('gnn_cnn_client_ap_attention_v4', 'GNN + CNN + attention'),
    'networks.gnn_cnn_network.network': ('gnn_cnn_spatial_lite_v1', 'GNN + CNN (lightweight)'),
    'networks.gnn_cnn_multiscale.network': ('gnn_cnn_early_multiscale_v1', 'GNN + CNN (early multiscale fusion)'),
    'networks.gnn_cnn_bidirectional.network': ('gnn_cnn_bidirectional_links_v1', 'CNN + GNN (bidirectional link fusion)'),
    'networks.gnn_cnn_relation_aggregation.network': ('gnn_cnn_typed_count_sum_max_v1', 'CNN + GNN (typed relations, count/sum/max)'),
    'networks.transformer_network.network': ('patch_node_transformer_v1', 'Patch Transformer'),
}


RESOURCE_ARCHITECTURES = {path: version + '_resources_v7' for path, (version, _) in MODELS.items()}
# The compact v6 state is shared by all baselines too. Version only the three
# builders whose historic 9-channel path omitted node/graph/map adapters.
SHARED_INPUT_ARCHITECTURES = {
    path: MODELS[path][0] + '_shared_inputs_v6'
    for path in ('networks.cnn_network.network', 'networks.gnn_network.network',
                 'networks.transformer_network.network')}


def model_spec(module, state_version=None):
    if not isinstance(module, str) or module not in MODELS:
        raise ValueError('Unknown MODEL_MODULE {!r}; choose one of: {}'.format(
            module, ', '.join(MODELS)))
    architecture, label = MODELS[module]
    if state_version is None:
        import config
        state_version = config.STATE_FEATURE_VERSION
    if state_version == 'resource_pressure_v7':
        architecture = RESOURCE_ARCHITECTURES[module]
    elif state_version == 'interference_pairs_v6' and module in SHARED_INPUT_ARCHITECTURES:
        architecture = SHARED_INPUT_ARCHITECTURES[module]
    return {'module': module, 'architecture': architecture, 'label': label}


def snapshot_spec(snapshot):
    """Infer pre-refactor v4 snapshots; reject conflicting paths and versions."""
    architecture = snapshot.get('model_architecture')
    training = snapshot.get('training', {})
    module = snapshot.get('model_module') or training.get('MODEL_MODULE')
    if module is None:
        module = next((path for path, (version, _) in MODELS.items()
                       if architecture in (version, RESOURCE_ARCHITECTURES[path],
                                           SHARED_INPUT_ARCHITECTURES.get(path, ''))), None)
    if module is None:
        raise ValueError('Unknown model architecture {!r}; retrain with a supported model'.format(architecture))
    state_version = training.get('STATE_FEATURE_VERSION', 'residual_demand_v1')
    spec = model_spec(module, state_version)
    if (state_version == 'interference_pairs_v6' and module in SHARED_INPUT_ARCHITECTURES
            and architecture == MODELS[module][0]):
        # Real pre-adapter v6 checkpoints must retain their original topology.
        spec = dict(spec, architecture=architecture)
    if spec['architecture'] != architecture:
        raise ValueError('Model module and architecture disagree; use a matching checkpoint or retrain')
    if (snapshot.get('model_module') and training.get('MODEL_MODULE')
            and snapshot['model_module'] != training['MODEL_MODULE']):
        raise ValueError('Model module differs from its training snapshot')
    return spec
