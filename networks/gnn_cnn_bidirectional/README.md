# CNN→GNN→CNN 雙向融合

獨立入口：`networks.gnn_cnn_bidirectional.network`，版本
`gnn_cnn_bidirectional_links_v1`。現有多尺度模型及其權重保留。

## 選擇與比較

```python
# config.py
MODEL_MODULE = 'networks.gnn_cnn_bidirectional.network'
BIDIRECTIONAL_LINK_FEATURES = True
TRAIN_MODEL_MODULES = None
```

只修改 MODEL_MODULE 即可使用完整新模型；開關預設 True，config.snapshot() 自動把
有效特徵版本由 sinr_gap_v2 升為 link_relation_v3；新預設 sinr_margin_v4 則升為 link_margin_v5。
v5新增負載／干擾／需求餘裕與實際公尺距離，完整說明見 [SINR_MARGIN.md](../../SINR_MARGIN.md)。
以下 v2/v3 表格與參數量保留作為舊實驗說明；v4/v5 的新輸入需重新訓練。
快照保存實際的特徵版本、MAX_NODES、模型入口與維度，預測按快照建立輸入。
不能將舊架構權重直接載入新架構，需要重新訓練。

| 比較 | 入口 | BIDIRECTIONAL_LINK_FEATURES | 有效輸入 |
| --- | --- | --- | --- |
| 原有基準 | gnn_cnn_multiscale | 不適用 | sinr_gap_v2，21 維 |
| 只換融合架構 | gnn_cnn_bidirectional | False | sinr_gap_v2，21 維 |
| 新架構＋逐對鏈路 | gnn_cnn_bidirectional | True | link_relation_v3 |

完整入口皆有 `networks.` 前綴及 `.network` 後綴。比較時將 STATE_FEATURE_VERSION
維持 sinr_gap_v2。後兩組可分辨逐對資料帶來的影響；前兩組仍同時改了 GNN
聚合器和融合方式，不能將差異只歸因於一個層。固定資料切分、情境、reward、LR、
gamma、更新次數，使用多個 seeds，比較最終指標、推論與訓練時間。

## 運算流程

1. 原始 9-channel 地圖進入現有輕量多尺度 CNN，保留 H×W×16 特徵。
2. 在每個 AP/client 的精確格點採樣 CNN 特徵，與其原有 21 維狀態融合成 32 維。
3. 兩輪 32 維 residual message passing，使用相對座標、距離、節點類型及鏈路數據。
4. 原始節點狀態及 CNN 採樣保留捷徑，與更新後 GNN 一起投影。按精確座標回填：
   AP 8-channel、client 8-channel。同格加總，padding 不貢獻。
5. 回填特徵經局部及 1/4、1/8 尺度卷積，結合圖摘要；sigmoid 空間門控融合回 CNN。
6. 保留原始 raster 與精確節點捷徑，輸出 H×W actor logits 及 scalar critic。

標準 9/21 維 core 設定共 **30,838 參數**，開關 True/False 的參數量相同。
所有格點仍可作為原有 policy mask 下的候選動作。不建立 H×W×節點數的 attention；
鏈路推理使用節點數平方的配對張量。新架構比原多尺度模型增加運算，並不保證更快，
更不保證未經訓練就能提高 throughput。

## 逐對輸入與推理邊

每節點資料的前 21 欄與 sinr_gap_v2 完全相同；後段 reshape 成
`[MAX_NODES, 8]`，逐欄目標對應同一 state 中的節點編號。不是把整個後段
直接當作 Dense 輸入，避免將 AP/client 序號誤當成位置特徵。
MAX_NODES=64 時輸入寬度為 533，尾段每個 state 約 128 KiB。

| 配對欄位 | 定義 |
| --- | --- |
| known | 當下有有限 RSSI/SINR 的 AP–client link 為 1；未知為 0 |
| RSSI | 與原節點相同的 RSSI normalizer |
| SINR | 與原節點相同的 SINR normalizer |
| access margin | `(SINR-access_threshold)/ACCESS_SINR_GAP_SCALE_DB`，clip [-2,2] |
| in_mesh | 此 AP 是否在目前服務 Mesh |
| eligible | 環境現有的 link_valid 旗標 |
| serving | 此 AP 是否為 client 當下的關聯 AP |
| full-band capacity | 依現有 channel/MCS/MAC 規則計算後正規化，未分 RU 的鏈路容量 |

資料來自環境已計算的所有 AP→client 候選，包含未達門檻、未關聯和 Mesh 外 AP。
雙方向儲存同一筆下行資料，僅供訊息交換，沒有假設上行 SINR 等於下行。
所有尚未放置的 AP、未知關係與 padding 均為零，不計算未來 AP 的通道。
full-band capacity 不能當作 client 已分配的 throughput；實際 RU、時間比例與已交付
throughput 仍保留在原 core 中，沒有捏造非服務 AP 的 RU 或 demand 達標 SINR。

推理圖使用原物理 adjacency、自迴圈、所有已知 AP/client 配對，再加入每個 client
最近三個 client 的幾何鄰居（對稱聯集，等距者保留）。後兩種邊是表徵用邊，
距離依原本正規化 x/y 座標計算，不是額外的通道模型。
不代表新增實際無線連線。原 adjacency、AP–AP SNR、AP–client SINR、Mesh 選擇、
RU 分配、throughput、reward 和 PPO 更新規則均不變。無 AP 的第一步仍可由
client 幾何關係與牆體 CNN 產生部署分布。
