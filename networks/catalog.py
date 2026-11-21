"""Architecture identities without importing TensorFlow or project config."""

DEFAULT_MODULE = 'networks.gnn_cnn_attention.network'
MODELS = {
    'networks.cnn_network.network': ('cnn_only_v1', 'CNN'),
    'networks.gnn_network.network': ('gnn_only_v1', 'GNN'),
    DEFAULT_MODULE: ('gnn_cnn_client_ap_attention_v4', 'GNN + CNN + attention'),
    'networks.gnn_cnn_network.network': ('gnn_cnn_spatial_lite_v1', 'GNN + CNN (lightweight)'),
    'networks.gnn_cnn_multiscale.network': ('gnn_cnn_early_multiscale_v1', 'GNN + CNN (early multiscale fusion)'),
    'networks.gnn_cnn_bidirectional.network': ('gnn_cnn_bidirectional_links_v1', 'CNN + GNN (bidirectional link fusion)'),
    'networks.transformer_network.network': ('patch_node_transformer_v1', 'Patch Transformer'),
}


def model_spec(module):
    if not isinstance(module, str) or module not in MODELS:
        raise ValueError('Unknown MODEL_MODULE {!r}; choose one of: {}'.format(
            module, ', '.join(MODELS)))
    architecture, label = MODELS[module]
    return {'module': module, 'architecture': architecture, 'label': label}


def snapshot_spec(snapshot):
    """Infer pre-refactor v4 snapshots; reject conflicting paths and versions."""
    architecture = snapshot.get('model_architecture')
    training = snapshot.get('training', {})
    module = snapshot.get('model_module') or training.get('MODEL_MODULE')
    if module is None:
        module = next((path for path, (version, _) in MODELS.items()
                       if version == architecture), None)
    if module is None:
        raise ValueError('Unknown model architecture {!r}; retrain with a supported model'.format(architecture))
    spec = model_spec(module)
    if spec['architecture'] != architecture:
        raise ValueError('Model module and architecture disagree; use a matching checkpoint or retrain')
    if (snapshot.get('model_module') and training.get('MODEL_MODULE')
            and snapshot['model_module'] != training['MODEL_MODULE']):
        raise ValueError('Model module differs from its training snapshot')
    return spec
