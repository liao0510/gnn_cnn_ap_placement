# 分關係聚合 CNN＋GNN

獨立入口：`networks.gnn_cnn_relation_aggregation.network`。
架構識別：`gnn_cnn_typed_count_sum_max_v1`。支援既有
`interference_pairs_v6` 與 `resource_pressure_v7` 狀態；不新增觀測欄位。

## 選擇方式

只訓練此模型，在 config.py 手動設定：

```python
MODEL_MODULE = 'networks.gnn_cnn_relation_aggregation.network'
TRAIN_MODEL_MODULES = None
```

批次比較時將入口加入 `TRAIN_MODEL_MODULES`；非空批次清單會優先於
`MODEL_MODULE`。沿用既有 `run_configured_training()` 與寬度掃描流程。
本次新增不會自動切換現有模型或批次清單。

## 資料流

地圖 CNN → 在精確 AP／Client 格點取 CNN 特徵 → 分關係 GNN 兩輪 →
精確格點投影與粗尺度傳播 → 門控融合 → 格點 Actor 與 Critic。

關係分成五組：

- 服務：已觀測、目前服務中的正需求 AP–Client 關係。
- 干擾：對 Client 的參考期望 AP 以外、已知參考鏈路的 AP–Client 關係。
  未連線 Client 可使用既有最佳候選作參考；不把期望 AP 當作干擾。
- 未滿足需求：剩餘需求大於零或尚未連線的正需求 Client 關係。
  不以 eligible 或實際連線作篩選；可與服務／干擾組重疊。
- AP–AP：保留既有幾何與 Mesh 鄰接觀測。
- Client–Client：保留既有近鄰需求幾何。

每組保留 count、sum、max。除了學習的訊息，也另外保留原始正規化需求、
剩餘需求、SINR 缺口／需求／負餘裕、RU 比例與逐對干擾占比／損失的統計，
直接接到節點投影與 AP／Client 分開的圖摘要。空集合全部為零，padded
節點不計入；不直接加總 dBm。

## 寬度與比較範圍

沿用 `CNN_LITE_CHANNELS`、`GNN_LITE_CHANNELS`、`GNN_SPATIAL_CHANNELS`、
`BIDIRECTIONAL_CONTEXT_CHANNELS`、`FUSION_CHANNELS`、`CRITIC_HIDDEN_UNITS`。
GNN 三段寬度可不同，殘差使用投影對齊。與雙向模型一樣，不使用
`GNN_PAIR_CHANNELS`、`GNN_GLOBAL_CHANNELS`；全域寬度由
`BIDIRECTIONAL_CONTEXT_CHANNELS` 的最後一項控制。

不修改既有網路、狀態建構、通道數、連線、SINR、RU、Mesh 硬限制、
Objective 或 PPO。沒有候選位置試放、無線電前瞻或全格點 Attention。
新網路的參數量與時間需實測，不能當成和原模型等參數量的消融。
既有模型繼續使用原入口與儲存的架構識別重建。
