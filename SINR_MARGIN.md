# SINR 餘裕 objective 與輸入特徵（2026-11-19）

2026-11-22：新訓練已用「AP放置造成的SINR損失」取代本文的第五項Q，
`SINR_MARGIN_REWARD_WEIGHT=0`；餘裕欄位、計算、輸入與診斷保留不變。
以下Q reward內容描述舊實驗；新第五項完整定義見 `TRAINING_GUIDE.md`。

2026-11-21：預設輸入已改為 `interference_pairs_v6`，保留本文全部35欄並增加逐對干擾。
五項objective及本文Q的公式／權重不變；新配對欄位、編碼器與v4/v6比較方式見 `NETWORK_MODELS.md`。

2026-11-19舊訓練預設 `J = 0.20 C + 0.45 S + 0.10 M + 0.15 L + 0.10 Q`。
這是額外的需求餘裕偏好，可能與 coverage/throughput 競爭，不保證改善。
AP-AP 仍用 SNR 建 Mesh；AP-client 仍逐步重算全同頻 AP 干擾、SINR、關聯、MCS、RU 與 throughput。
Channel、RU scheduler、PPO 演算法與既有 Mesh 連線規則沒有更改。

## 分數與 reward

`m_u = actual_SINR_u - required_SINR_u`（dB）。required SINR 透過既有 MCS/速率函式，
使用實際 RU、時間比例、bandwidth、NSS、GI、MAC efficiency 與完整原始 demand 反推，
不是固定 access threshold，也不是剩餘 demand。

正需求 client：未關聯或目前資源在最高 MCS 仍不足時 `q_u=0`；否則：

```
m < 0: q = a * max(0, 1 + m/G)
m >=0: q = a + (1-a) * min(m/B, 1)
Q = 所有正需求 client 的 q 平均（包含未關聯者的零）
```

`B=SINR_MARGIN_TARGET_DB=3`、`G=SINR_MARGIN_DEFICIT_SCALE_DB=40`、
`a=SINR_MARGIN_AT_TARGET_SCORE=0.8` 均在 config.py。零需求 client 不納入 Q，
沒有正需求時訓練 reward 的 Q=0，評估比例為 null。
餘裕使用原始 SINR，先計算再編碼，不套用既有 40 dB 的顯示上限。
當需求門檻為23 dB，SINR 23/24.5/26 dB 對應 q=0.8/0.9/1。

每步新增 `SINR_MARGIN_REWARD_WEIGHT * (Q_after - Q_before)`，包括負增量；
不重複獎勵相同餘裕。其餘仍為 Δcoverage、Δsatisfaction、原有 Mesh join bonus 與 Δload。
GAMMA 仍折扣後續 reward；逐步 reward 加總並非驗證 final J 的完全等價量。
固定驗證以五項最終分數挑 best_model。3 dB 是可調的起始緩衝，不預測下一顆 AP，
也不保證下一步 RU 或關聯改變後還能達標。到最後一步仍保留這項穩健性偏好。

## v4 的新增節點欄位（zero-based）

前21欄與 sinr_gap_v2 完全相同；raster仍為9通道，實際 adjacency 不變。

| 索引 | AP 值 | client 值 |
|---|---|---|
|21|服務 client 人數 / AP_CLIENT_COUNT_SCALE|0|
|22|正需求服務人數 / 同一尺度（對應 L）|0|
|23|對其他已服務正需求 client 造成的平均 SINR 損失 / INTERFERENCE_LOSS_SCALE_DB|0|
|24|上述最大損失 / 同一尺度|0|
|25|自己服務且資源可行 client 的最小 demand 餘裕 / SINR_MARGIN_FEATURE_SCALE_DB|0|
|26|是否有上述已知餘裕|0|
|27|最近其他 AP 距離（公尺）/ AP_DISTANCE_SCALE_METERS|0|
|28|是否存在其他 AP|0|
|29|0|所需 demand SINR / SINR_MARGIN_FEATURE_SCALE_DB|
|30|0|帶正負號 demand 餘裕 / 同一尺度|
|31|0|所需 demand SINR/餘裕是否已知且可行|
|32|正需求服務 client 中，目前 RU 無法達標的比例|0|
|33–34|實際 x/y 公尺座標 / AP_DISTANCE_SCALE_METERS|同左|

人數尺度預設10、距離尺度20m、干擾/餘裕尺度40dB。新欄位不截斷，保留高負載與
高 SINR 差異；padding全部為零。沒有鄰居不是距離零，需讀取欄位28；未知或資源
不可行不是餘裕零，需讀取旗標以及原有欄位19/20。

干擾損失：固定 client 的服務 AP，計算 `SINR_without_interferer - SINR_actual`。
只移除該 AP 的干擾功率，不移除服務 AP、不重新關聯、不改 RU；所有功率先轉線性單位加總。
平均包含其他 AP 已服務正需求 client 的零影響，不包含自己服務者或未關聯者。
這是目前受害者的摘要，不能單獨反映尚未關聯 client 的潛在干擾，也不是 AP 接收位置的 RSSI。
空載及不在 Mesh 的 AP 仍可造成損失。平均/最大損失只作輸入，不另外設干擾懲罰。

## 模型與相容性

多尺度／輕量／GNN／attention／Transformer 在 v4 增加小型 AP 配對編碼器，
將所有已放置 AP（含無 Mesh 邊者）的實際相對座標、距離與節點狀態，經共享8維 MLP、
mean/max pooling 加回節點，與 AP 編號無關。成本為節點對 O(N²)，不新增格點 attention。
多尺度 CNN/GNN 仍有原本兩輪 GNN，CNN 通道數與動作格點解析度不變。
CNN-only 作為消融仍忽略 graph inputs，因此不會使用新 AP/client 節點特徵；會使用新 reward。

雙向模型在 BIDIRECTIONAL_LINK_FEATURES=True 時自動採 link_margin_v5：35 core＋
8×MAX_NODES 的原有 AP-client 鏈路；關係層使用實際公尺尺度座標，推理邊涵蓋所有 AP 配對。
這些推理邊不改實際 Mesh adjacency。MAX_NODES=64 時為547維；關閉該 flag 可只用35維。

既有 v1/v2/v3 快照仍按舊 shape、舊模型分支與舊權重重建；缺少新 reward 權重時默認為0。
自動挑最新模型會要求相同 state version，因此新預設必須重新訓練。
明確指定舊模型路徑仍可預測，不會覆寫舊模型、舊 JSON 或重新評選舊 best。

## 紀錄與消融

training_history.npz 包含每步 sinr_margin（Q）和 sinr_margin_gain（ΔQ）；
update_history、ppo_minibatch_history 保存每個 rollout 最終 Q 的 episode 平均。
validation_history CSV/JSON、best_validation、最佳部署 trials、單次與 batch 報表亦記錄 Q。
batch 的 client CSV 額外記錄 required_sinr_db、sinr_margin_db、資源旗標與個人分數。
單次圖右欄顯示 AP 干擾損失、最近距離，以及 client 所需 SINR/餘裕。

建議固定模型、地圖、client、種子和評估集，比較原 v2＋原四項、v4＋原四項、v4＋五項。
只做特徵消融：v4，SINR_MARGIN_REWARD_WEIGHT=0、THROUGHPUT_REWARD_WEIGHT=0.55；
五項組：v4，權重為0.20/0.45/0.10/0.15/0.10。B/G可另外比較，不預設3 dB最優。
