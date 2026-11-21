# gnn_cnn_ap_placement

AP placement with PPO, AP–AP SNR Mesh links, AP–client SINR and OFDMA RU allocation.

Select the training architecture in `config.py`:

```python
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'
STATE_FEATURE_VERSION = 'sinr_margin_v4'
```

Seven architectures are available: CNN, GNN, CNN/GNN with AP/client attention,
lightweight CNN/GNN with late or early multiscale fusion, bidirectional CNN/GNN,
and a patch/node Transformer.
The default uses early fusion and 35 node features, including AP load, interference
harm, physical geometry and signed client SINR headroom. The new objective is
`0.20 coverage + 0.45 satisfaction + 0.10 mesh + 0.15 load + 0.10 SINR margin`.
New inputs require new training. Explicit old model paths rebuild their saved state versions.
Old snapshots without a state feature version still predict with their original 15 features.
See [NETWORK_MODELS.md](NETWORK_MODELS.md) for module paths, architecture details,
checkpoint compatibility and comparison limitations.

- [Training guide](TRAINING_GUIDE.md)
- [SINR assumptions](SINR_MODEL.md)
- [Batch evaluation](BATCH_PREDICTION.md)
- [Demand SINR margin and AP features](SINR_MARGIN.md)

The existing environment uses Python 3.8.10, TensorFlow 2.10 and CuPy for CUDA 11;
dependencies are listed in `requirements.txt`. CUDA/CuPy requires a compatible GPU environment.

Run a single training experiment using the selected config:

```powershell
python -c "from GNN_CNN_DRL_train import run_training; run_training()"
```

Directly running `GNN_CNN_DRL_train.py` runs the existing learning-rate sweep at the bottom of the file.
Prediction requires a compatible trained checkpoint and its run's `config.json`.

```powershell
python GNN_CNN_DRL_predict.py
python GNN_CNN_DRL_predict_batch.py
```
