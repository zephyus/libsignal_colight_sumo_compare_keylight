# **LibSignal MoST 公平比較實驗 README**

本文件旨在提供一個清晰、可執行的指南，說明如何在 `LibSignal` 框架下，使用 `CoLight` 演算法在 **MoST (Monaco)** 路網上進行訓練與評估，並確保其設定與外部 `MA2C_NC` 實驗**嚴格對齊**，以達成科學上的**公平比較**。

#現在最需要的 不是能不能在一樣的Monaco地圖上跑起來訓練 照下面步驟就已經可以training了 現在重要的是 要仔細研究訓練的step數 要確保colight跟我們的keylight訓練完全一樣的時間 然後evaluation現在不知道要怎麼做。
請主要研究這部分。
希望週四能畫出兩者模型的比較圖表

## 🎯 核心任務

我們的目標是，完整複製 `/home/russell512/my_deeprl_network_ori_test_0817_v0_dp_decay_arch_improved_py3.11_torch2.7` 專案中，使用 `config_ma2c_nc_net_ten_times.ini` 設定的 SUMO 實驗環境，並在 `LibSignal` 中進行訓練與評估，以產生可供論文使用的比較數據。

-----

## **一、五分鐘快速上手 (TL;DR)**

這是在全新環境下，從零到跑完一個基準實驗的最短路徑。

#### **1. 環境準備**

```bash
# 啟用已建立的 libs-39 conda 環境 (Python 3.9)
conda activate libs-39

# (可選) 確保 SUMO 環境變數已設定
export SUMO_HOME=/usr/share/sumo

# (首次執行) 確認/安裝 gym
python -c "import gym" || pip install gym==0.21.0
```

#### **2. 生成交通流量檔案 (只需執行一次)**

```bash
# 進入專案根目錄
cd /home/russell512/DaRL/LibSignal

# 生成用於實驗的流量版本 (可自訂 variants 清單)
python scripts/gen_most_routes.py \
  --out-dir data/raw_data/most/in \
  --variants 200,240,280 \
  --flow-rate 325 \
  --seed 12
```

#### **3. 執行冒煙測試 (約 5 分鐘)**

在進行長訓練前，先跑一個短測試，確保所有設定正確無誤，且指標非零。

```bash
python run.py -t tsc -a colight -w sumo -n sumo_most \
    --interface libsumo \
    --prefix smoke_test \
    --seed 12 \
    --ngpu -1 \
    --route_tag 200 \
    --episodes_override 1 
```

#### **4. 啟動正式的批次訓練 (耗時較長)**

此指令會自動對 `--variants` 指定的多個流量版本進行完整訓練。

```bash
# 執行批次訓練腳本，依序訓練 200, 240, 280 三個版本
# 參數: "<流量版本清單>" <每個版本的episodes> <每個episode的steps>
bash scripts/run_most_batch.sh "200,240,280" 280 3600
```

#### **5. 解析日誌產出 CSV (訓練完成後)**

```bash
# 找到最新的日誌檔案
LOG_FILE=$(ls -t data/output_data/tsc/sumo_colight/sumo_most/batch_most_fairness_tag200/logger/*_BRF.log | head -1)

# 執行解析
python scripts/parse_logger.py "${LOG_FILE}" \
    --out "${LOG_FILE%.log}.csv"
```

**注意**：需為每個 `route_tag` 的訓練結果分別執行一次解析。

-----

## **二、具體操作指南**

#### **2.1 執行長週期訓練**

使用批次腳本 `run_most_batch.sh` 是最推薦的方式，它會自動管理目錄和參數。

```bash
# 對 200, 240, 280 三個版本，各跑 280 episodes
bash scripts/run_most_batch.sh "200,240,280" 280 3600
```

如果您只想單獨跑一個版本：

```bash
python run.py -t tsc -a colight -w sumo -n sumo_most \
    --interface libsumo \
    --prefix colight_most_1m_tag200 \
    --seed 12 \
    --ngpu 0 \
    --route_tag 200 
    # 注意: colight_most.yml 中的 episodes: 280 需先生效
```

#### **2.2 評估已儲存的模型**

訓練完成後，模型會儲存在 `.../<prefix>/model/` 目錄下。使用 `evaluate.py` 腳本來測試指定 checkpoint 的表現。

```bash
# 評估 "colight_most_1m_tag200" 這次訓練的第 280 個 episode 模型
python scripts/evaluate.py \
  --prefix "colight_most_1m_tag200" \
  --checkpoint_episode 280 \
  --seed 999 \
  --route_tag 200
```

**註**：評估時使用一個**新的種子** (`999`) 是為了檢驗模型的泛化能力，這是更嚴謹的學術做法。

#### **2.3 解析日誌**

`parse_logger.py` 會將訓練日誌轉換為兩個 `CSV` 檔案，便於分析：

  - `..._BRF.csv`: 包含每個 episode 的彙總指標。
  - `..._BRF_test_steps.csv`: 包含訓練過程中穿插的測試階段指標。

<!-- end list -->

```bash
# 找到日誌檔
LOG_FILE="data/output_data/tsc/sumo_colight/sumo_most/colight_most_1m_tag200/logger/YYYY_MM_DD-HH_MM_SS_BRF.log"

# 解析
python scripts/parse_logger.py \
  --log_file "${LOG_FILE}" \
  --output_path "${LOG_FILE%.log}.csv"
```

建議分析時，取 `..._BRF.csv` 中**最後 20% episodes 的指標平均值**，以消除初期學習波動的影響。

-----

## **三、公平性對齊清單 (Fairness Checklist)**

在與 `MA2C_NC` 的結果進行最終比較前，請務必核對以下所有參數均已對齊。

| 項目 | 目標值 / 來源 | CoLight 當前設定 | 狀態 |
| :--- | :--- | :--- | :--- |
| **路網** | `most.net.xml` | `sumo_most.cfg` 指向的路網 | `[ ]` |
| **流量** | `flow_rate = 325` | 使用 `gen_most_routes.py` 生成的檔案 | `[ ]` |
| **決策間隔** | `control_interval_sec = 5` | `colight_most.yml` -\> `action_interval: 5` | `[X]` |
| **單局時長** | `episode_length_sec = 3600`| `base.yml` -\> `steps: 3600` | `[X]` |
| **黃燈時長** | `yellow_interval_sec = 2` | `colight_most.yml` -\> `yellow_length: 2` | `[X]` |
| **隨機種子** | `seed = 12` | 啟動指令 `--seed 12` | `[X]` |
| **總訓練步數**| `≈ 1,000,000` | `episodes: 280` (280\*3600 = 1,008,000) | `[X]` |
| **優化目標** | `objective = queue` | `colight_most.yml` -\> `objective: "queue"` | `[X]` |
| **探索策略** | 記錄 MA2C\_NC 策略 | `epsilon: 0.8`, `decay: 0.9995`, `min: 0.05` | `[ ]` |
| **指標對齊** | queue / delay / travel\_time | `parse_logger.py` 可提取 | `[ ]` |

-----

## **四、數位指紋 / 來源追溯 (Provenance)**

為確保實驗的絕對可重現性，`run.py` 和 `evaluate.py` 在每次執行時，都會自動計算所有關鍵檔案的 **SHA256 指紋**，並將其寫入到輸出目錄的 `meta/` 資料夾下。

  * `run_meta.json`: 包含本次執行的完整設定、種子、以及檔案指紋。
  * `file_hashes.json`: 僅包含檔案角色與其對應的 SHA256 指紋。

**快速檢查最近一次執行的檔案指紋：**

```bash
# 使用 jq 工具格式化輸出
jq '.fingerprints[] | {role,sha256}' \
    $(ls -t data/output_data/tsc/sumo_colight/sumo_most/*/meta/run_meta.json | head -1)
```

此功能確保未來的每一次實驗，其軟體版本、設定檔、路網、流量等來源都有清晰、不可變的紀錄。

-----

## **五、核心檔案與參數**

| 類別 | 檔案/參數 | 功能 |
| :--- | :--- | :--- |
| **SUMO 場景** | `configs/sim/sumo_most.cfg` | 指向 net/rou/yellow/seed 等模擬參數 |
| **CoLight 設定** | `configs/tsc/colight_most.yml`| **(主要修改處)** 覆蓋訓練參數以對齊實驗 |
| **批次腳本** | `scripts/run_most_batch.sh` | 自動化執行多版本流量的訓練 |
| **評估腳本** | `scripts/evaluate.py` | 載入已儲存的模型進行純測試 |
| **解析工具** | `scripts/parse_logger.py` | 將訓練日誌 `_BRF.log` 轉為 `CSV` |
| **流量生成** | `scripts/gen_most_routes.py`| 根據種子和參數生成可重現的 `.rou.xml` |
| **再現性** | `preflight.py`, `seed_manager.py` | 在執行前進行環境檢查與種子設定 |

-----

## **六、常見問題與排錯 (Troubleshooting)**

| 現象 | 可能原因 | 處理方式 |
| :--- | :--- | :--- |
| **全部指標為 0** | SUMO 未能成功產生車輛。 | 1. 確認 `most_200.rou.xml` 等檔案已生成在正確目錄。\<br\>2. 獨立執行 `sumo -c data/raw_data/most/most.sumocfg` 看是否有錯誤。 |
| **無法 `import sumolib`** | `SUMO_HOME` 環境變數未設定或不正確。 | 1. 執行 `export SUMO_HOME=/usr/share/sumo` (或您的SUMO安裝路徑)。\<br\>2. 考慮安裝 `pip install eclipse-sumo`。 |
| **`gym` 安裝或版本錯誤** | Python 版本過新 (\>=3.12)。 | 請務必使用 Python 3.9 或 3.10 的 Conda 環境 (`libs-39` 已是 3.9)。 |
| **GPU 未被使用** | 指令使用 `--ngpu -1` 或 PyTorch CUDA 版本不符。 | 1. 確認指令為 `--ngpu 0` (或其他GPU編號)。\<br\>2. 執行 `nvidia-smi` 和 `python -c "import torch; print(torch.cuda.is_available())"` 進行檢查。|
| **`KeyError: colight_most`** | 使用了舊的、已被棄用的演算法別名。 | 請將指令中的 `-a colight_most` 全面更換為 `-a colight`。 |

-----

## **附錄：一般性 LibSignal 使用指南**

#### **A.1 如何加入自訂的 SUMO 地圖**

1.  **準備檔案**: 將您的 `<map_name>.net.xml`, `<map_name>.rou.xml`, `<map_name>.sumocfg` 檔案放置於 `data/raw_data/<map_name>/` 目錄下。
2.  **建立 sim config**: 在 `configs/sim/` 下建立一個 `<map_name>.cfg` (JSON 格式)，內容參考 `sumo_most.cfg`，主要修改 `network`, `dir`, `roadnetFile`, `flowFile` 等路徑。
3.  **執行**: 使用 `-n <map_name>` 即可啟動您的自訂地圖，例如：
    ```bash
    python run.py -t tsc -a colight -w sumo -n <map_name> --interface libsumo
    ```

#### **A.2 如何調整模型超參數**

若要調整學習率、GNN 層數等，且不想修改 `colight.yml`，可以建立一個新的 YAML 檔案，例如 `configs/tsc/colight_custom.yml`：

```yaml
includes:
    - configs/tsc/colight.yml # 繼承基礎設定

model:
    learning_rate: 0.0005
    N_LAYERS: 3

trainer:
    episodes: 50
```

執行時，使用對應的檔名作為 agent 名稱：`-a colight_custom`。

-----

祝實驗順利。