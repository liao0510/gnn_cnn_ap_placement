# gnn_cnn_ap_placement

AP placement with PPO, independently weighted AP–AP/AP–client SINR and OFDMA RU allocation.

Set `ACCESS_INTERFERENCE_WEIGHT` and `MESH_INTERFERENCE_WEIGHT` in `config_radio.py`
(range [0,1], zero means SNR). Current Mesh weight is 0 (SNR), Access weight is
0.1667; both link thresholds remain 13 dB. Every Mesh edge must pass the original
threshold in both directions, even when disconnected AP deployment is allowed.
See [SINR_MODEL.md](SINR_MODEL.md) for equations and historical replay compatibility.

Select the training architecture in `config.py`:

```python
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'
STATE_FEATURE_VERSION = 'interference_pairs_v6'
```

Seven architectures are available: CNN, GNN, CNN/GNN with AP/client attention,
lightweight CNN/GNN with late or early multiscale fusion, bidirectional CNN/GNN,
and a patch/node Transformer.
The default uses early fusion, preserves the original 35 node fields, and adds
receiver-specific interference pairs for every deployed AP and client. Each pair
is encoded together with both nodes before pooling; no trial placement is used.
The packed state has 36 + 10 * MAX_NODES fields (676 with MAX_NODES=64).
Set `STATE_FEATURE_VERSION='sinr_margin_v4'` to rerun the original 35-field baseline.
New training uses `REQUIRE_MESH_CONNECTIVITY=False`: isolated APs are allowed.
Walls, forbidden cells, occupied AP/client positions and the AP budget remain enforced.
Training, validation, prediction and random baselines share the same action mask.
Objective weights follow `config.py` and any explicit training sweep overrides;
each run records the actual weights in its `config.json` snapshot.
The objective is 0.2 coverage + 0.5 satisfaction + 0.1 Mesh connectivity + 0.2 load
balance. Mesh connectivity is largest connected AP component size / deployed APs
(zero before any AP). Step rewards use its signed gain, just like the other benefits;
the undiscounted gains sum to the final ratio. The legacy join indicator stays diagnostic.
Each H_t protects previously associated positive-demand clients after actual
re-association: clip(SINR decline / 10 dB, 0, 1), disconnection=1, averaged over
all positive-demand clients. No trial placement or state-feature changes.
SINR loss and legacy SINR margin retain their current zero reward weights;
explicitly selected old checkpoints retain their saved objective and placement rules.
Automatic latest-model selection requires the current Mesh constraint and objective
version, so historical boolean join bonuses are not confused with the ratio objective.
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

Directly running `GNN_CNN_DRL_train.py` expands `TRAIN_MODEL_MODULES` and optional
`TRAIN_NETWORK_VARIANTS` from config. Set both to `None` for one selected model.
CNN/GNN hidden widths are grouped in config; see [width sweep examples](NETWORK_MODELS.md#通道維度與批次比較).
Each run saves its actual widths; prediction rebuilds from the checkpoint snapshot.
Prediction requires a compatible trained checkpoint and its run's `config.json`.

```powershell
python GNN_CNN_DRL_predict.py
python GNN_CNN_DRL_predict_batch.py
```
