**最終、最完整的正式訓練流程**。

### **論文實驗最終執行流程 (SOP)**

#### **第 0 步：前置準備 (每次實驗前快速檢查)**

1.  **程式碼確認**：確保 `trainer/tsc_trainer.py` 內的存檔邏輯是修正後的版本 (`if (e + 1) % ...`)。
2.  **設定檔確認**：確保 `configs/tsc/colight_most.yml` 內的參數已設定為：
      * `episodes: 278`
      * `steps: 3600`
      * `test_when_train: false`
      * `logger:`
          * `save_rate: 28`
3.  **系統工具確認**：`tmux` 已經安裝完成。

-----

#### **第 1 步：啟動訓練 (以 `seed=12` 為例)**

這是在一個**全新的終端機視窗**中從頭開始的完整步驟。

1.  **開啟新的終端機 (Open a New Terminal)**

      * 登入您的伺服器。

2.  **啟用 Conda 環境 (Activate Conda Environment)**

    ```bash
    conda activate libs-39
    ```

      * **檢查點**：您的命令提示字元應變為 `(libs-39)` 開頭。

3.  **設定 SUMO 環境變數 (Set SUMO Environment Variables)**

    ```bash
    export SUMO_HOME=/usr/share/sumo
    export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
    ```

4.  **進入專案目錄 (Enter Project Directory)**

    ```bash
    cd /home/russell512/DaRL/LibSignal
    ```

5.  **啟動並進入 `tmux` Session (Start and Enter `tmux` Session)**

      * 為了方便管理，我們為每個種子的訓練使用不同的 session 名稱。

    <!-- end list -->

    ```bash
    tmux new -s final_training_seed12
    ```

      * 執行後，您會進入一個全新的、乾淨的終端機畫面。

6.  **在 `tmux` 內準備環境 (Prepare Environment *inside* `tmux`)**

      * **關鍵步驟**：`tmux` 是一個獨立的環境，需要再次啟用 Conda 並設定變數。

    <!-- end list -->

    ```bash
    # 1. 再次啟用 Conda 環境
    conda activate libs-39
    # 檢查點：確保 tmux 內的提示字元也是 (libs-39) 開頭

    # 2. 再次設定 SUMO 環境變數
    export SUMO_HOME=/usr/share/sumo
    export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
    ```

7.  **在 `tmux` 內執行訓練 (Execute Training *inside* `tmux`)**

      * 現在，執行我們最終的訓練指令。

    <!-- end list -->

    ```bash
    python run.py \
        -t tsc \
        -a colight_most \
        -w sumo \
        -n sumo_most \
        -i libsumo \
        --prefix final_exp_seed12 \
        --seed 12 \
        --ngpu -1 \
        --route_tag 200
    ```

8.  **安全分離 (Detach Safely)**

      * 看到訓練開始運行後，按下鍵盤 `Ctrl+b`，然後再按 `d`。
      * 您將返回原始終端機，訓練已在背景安全運行。您可以關閉 SSH 連線。

-----

#### **第 2 步：監控與後續管理**

1.  **監控日誌**：

      * 隨時重新登入伺服器，使用以下指令查看即時進度：

    <!-- end list -->

    ```bash
    tail -f data/output_data/tsc/sumo_colight_most/sumo_most/final_exp_seed12/logger/*.log
    ```

2.  **重新連接 Session**：

      * 想回到正在運行的畫面，使用：

    <!-- end list -->

    ```bash
    tmux attach -t final_training_seed12
    ```

3.  **啟動下一個種子的訓練**：

      * 當 `seed=12` 的訓練全部完成後，您可以**從頭重複第 1 步**，只需在相應位置更改種子號碼即可，例如：
          * `tmux new -s final_training_seed42`
          * `... --prefix final_exp_seed42 --seed 42 ...`

這就是經過我們所有討論和驗證後得出的最終、最穩健的執行流程。預祝實驗成功！