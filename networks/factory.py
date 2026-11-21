"""One four-input actor/critic entry point for training and prediction."""
from importlib import import_module
import config
from networks.catalog import model_spec, snapshot_spec


def build_network(cnn_channels=None, node_features=None, model_module=None, snapshot=None):
    from training_method.State_schema import state_spec
    state = state_spec(snapshot=snapshot) if snapshot is not None else state_spec()
    if ((cnn_channels is not None and cnn_channels != state['cnn_channels'])
            or (node_features is not None and node_features != state['node_features'])):
        source = 'checkpoint' if snapshot is not None else 'configured'
        raise ValueError('Explicit state dimensions conflict with {} state feature version'.format(source))
    cnn_channels = state['cnn_channels'] if cnn_channels is None else cnn_channels
    node_features = state['node_features'] if node_features is None else node_features
    if snapshot is not None:
        spec = snapshot_spec(snapshot)
        if model_module is not None and model_module != spec['module']:
            raise ValueError('Explicit module conflicts with checkpoint metadata')
    else:
        spec = model_spec(config.MODEL_MODULE if model_module is None else model_module)
    model = import_module(spec['module']).build_network(cnn_channels, node_features)
    if len(model.inputs) != 4 or len(model.outputs) != 2:
        raise ValueError('Network must expose four state inputs and [actor, critic]')
    model.get_layer('actor')  # PPO requires this layer's input to be grid logits.
    model.model_module = spec['module']
    model.model_architecture = spec['architecture']
    model.state_feature_version = state['version']
    return model
