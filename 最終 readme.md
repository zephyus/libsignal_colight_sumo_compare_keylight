# 論文實驗對齊 README：CoLight (`LibSignal`) vs. MA2C-NC (`my_deeprl_network`)

**文件版本**: 1.0
**更新日期**: 2025-09-22

## 1\. 專案目標

本文件的核心目標是詳細記錄將 `LibSignal` 框架下的 `CoLight` 演算法，與原始專案 `my_deeprl_network...` 中的 `MA2C-NC` 演算法進行論文級比較時，所採取的**實驗對齊 (Experiment Alignment)** 完整流程與最終設定。

所有在此定義的參數與流程，皆旨在確保兩個實驗之間具有**強可比性 (Strong Comparability)**，使得最終的性能數據能公正地反映演算法本身的差異。

## 2\. 系統概覽

#### **源系統 (Source System)**

  * **專案路徑**: `/home/russell512/my_deeprl_network_ori_test_0817_v0_dp_decay_arch_improved_py3.11_torch2.7`
  * **核心演算法**: `MA2C-NC` (Multi-Agent Actor-Critic variant)
  * **參考設定檔**: `config_ma2c_nc_net_ten_times.ini`

#### **目標系統 (Target System)**

  * **專案路徑**: `/home/russell512/DaRL/LibSignal`
  * **核心演算法**: `CoLight`
  * **對齊設定檔**: `configs/tsc/colight_most.yml`

## 3\. 對齊驗證流程

為確保對齊的嚴謹性，我們並未直接翻譯參數，而是採用了三階段的「**驗證式審核 (Verification Audit)**」流程，由專案管理員 (PM) 設計 Prompt，交由能夠深度分析原始碼的 LLM 進行交叉驗證。

1.  **訓練總長度驗證**: 確認了 `LibSignal` 中通過 `episodes` x `steps` 控制總時長的機制是唯一且最佳的實踐。
2.  **模型存檔機制驗證**: 發現並修正了 `LibSignal` 預設存檔邏輯中的「早鳥存檔」與「0-based 命名」問題，確保 checkpoint 能準確在每 10 萬步左右生成。
3.  **獨立評估流程驗證**: 確認了 `LibSignal` 中使用 `--test_only` 參數可以實現一個與訓練完全隔離的、純淨的評估環境。

## 4\. 最終對齊參數彙總

下表詳細列出了所有經過驗證的、兩個系統之間對齊的關鍵參數。

| 參數類別 | 參數項 | 源系統 (`MA2C-NC`) 設定 | 目標系統 (`LibSignal`) 對齊方案 | 狀態 |
| :--- | :--- | :--- | :--- | :--- |
| **環境 (SUMO)** | 路網檔案 (`.net.xml`) | `most.net.xml` | `most.net.xml` | ✅ **一致** |
| | 交通流 (`.rou.xml`) | 每集動態生成 (類 `ten_times`) | **固定** `most_200.rou.xml` | ⚠️ **已決策差異**¹ |
| | 模擬步長 (`step-length`) | 1.0 秒 | 1.0 秒 | ✅ **一致** |
| | 單集時長 (`episode length`)| 3600 秒 | `steps: 3600` | ✅ **一致** |
| **互動 (Agent)** | 決策間隔 (`action_interval`)| 5 秒 | `action_interval: 5` | ✅ **一致** |
| | 黃燈時長 (`yellow_length`)| 2 秒 | `yellow_length: 2` | ✅ **一致** |
| **訓練流程** | 總訓練長度 | **1,000,000** simulation steps | `episodes: 278` (278\*3600=1,000,800)| ✅ **對齊** |
| | 評估方式 | 訓練後獨立評估 | `test_when_train: false` + `--test_only` | ✅ **對齊** |
| | 模型存檔頻率 | 每 100,000 步 (監控) | `logger.save_rate: 28` | ✅ **對齊**² |

¹**已決策差異**: 為簡化實驗，我們決定在 `LibSignal` 中使用固定的交通流進行訓練，並將在最終論文中明確註明此項差異。
²**程式碼修正**: `LibSignal` 的存檔邏輯經過修改以準確匹配此頻率。

## 5\. 必要的程式碼修改

為了實現精準的 checkpoint 存檔，我們對 `LibSignal` 進行了以下最小化修改：

  * **檔案**: `trainer/tsc_trainer.py`
  * **修改內容**:
    ```diff
    --- a/trainer/tsc_trainer.py
    +++ b/trainer/tsc_trainer.py
    @@ -183,8 +183,8 @@
                 for i in self.world.intersections:
                     self.metric[i.id] = self.get_metric(i)
     
    -            if e % self.save_rate == 0:
    -                [ag.save_model(e=e) for ag in self.agents]
    +            if (e + 1) % self.save_rate == 0:
    +                [ag.save_model(e=e + 1) for ag in self.agents]
     
             if self.test_when_train and e % self.test_per_episode == 0:
                 self.test(e, متوسط_travel_time)

    ```

## 6\. 最終執行協議 (Final Execution Protocol)

#### **Step 1: 訓練**

此指令用於執行一次完整的、長達一百萬步的訓練。建議為多個不同的種子 (seed) 各執行一次。

```bash
# 設定 SUMO 環境變數
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"

# 執行訓練 (將 <SEED> 替換為 12, 42, 100 等)
python run.py \
    -t tsc \
    -a colight_most \
    -w sumo \
    -n sumo_most \
    --interface libsumo \
    --prefix final_exp_seed<SEED> \
    --seed <SEED> \
    --ngpu -1 \
    --route_tag 200
```

#### **Step 2: 評估**

訓練完成後，使用以下指令範本對儲存下來的 checkpoint 進行獨立評估。

```bash
# 評估指令 (將 <SEED> 和 <EPISODE_NUM> 替換為實際數值)
python run.py \
    -t tsc \
    -a colight_most \
    -w sumo \
    -n sumo_most \
    --interface libsumo \
    --prefix eval_s<SEED>_ep<EPISODE_NUM> \
    --seed 999 \
    --route_tag 200 \
    --test_only \
    --load_episode <EPISODE_NUM> \
    --load_model_path "data/output_data/tsc/sumo_colight_most/sumo_most/final_exp_seed<SEED>/model" \
    --episodes_override 1
```

## 7\. 預期產出與數據分析

  * **訓練產出**: 位於 `data/output_data/.../final_exp_seed<SEED>/` 路徑下。
      * `model/`: 包含 `28_*.pt`, `56_*.pt`, ... , `278_*.pt` 等模型檔案。
      * `logger/`: 包含訓練過程的指標紀錄。
  * **評估產出**: 位於 `data/output_data/.../eval_s<SEED>_ep<EPISODE_NUM>/` 路徑下。
      * `logger/`: 包含該 checkpoint 的最終評估指標 (Travel Time, Delay, Queue 等)。

通過對不同 episode checkpoint 的評估結果進行繪圖，即可得到 `CoLight` 的學習曲線，並與 `MA2C-NC` 的歷史數據進行比較。

-----