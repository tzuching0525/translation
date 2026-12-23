# 蒸餾實驗（distill/）

目標：用大型語言模型（老師，例如 Qwen4-35B-A3B）產生翻譯資料，訓練一個小型翻譯模型（學生），讓學生用同一個模型做日翻中和英翻中，品質比現在的 NLLB 好，速度一樣快或更快，而且一樣能用 CTranslate2 在 CPU 上執行。老師只在 Kaggle 的免費 GPU 上跑，**不會**放進 App 裡。

這些腳本不是 App 的一部分，使用者不需要它們。

## Phase 0：老師夠不夠好、夠不夠快

| 檔案 | 做什麼 |
| --- | --- |
| `build_eval.py WORK` | 從 App 的測試文字、漫畫文字和 Tatoeba 例句組出評估集（213 句）和速度測試集（2000 句） |
| `baseline_nllb.py WORK` | 用 App 現在的 NLLB（1.3B、600M）翻評估集，當作比較基準 |
| `push_kaggle.py WORK SLUG [來源筆記本]` | 把評估資料塞進 `kaggle_teacher.py`，產生私人 Kaggle 筆記本 |
| `kaggle_teacher.py` | 在 Kaggle（T4×2）上：取得 llama-server（編譯或沿用上次編好的）、下載老師模型、試幾種伺服器設定找最快的、翻評估集、測速度 |
| `compare_phase0.py WORK 結果.json ...` | 用 chrF 對人工參考譯文評分、統計常見錯誤、輸出速度數據和並排比較頁 `compare.html` |

`WORK` 是本機的工作資料夾（例如 `%LOCALAPPDATA%\screen-translator\distill`），裡面放下載的語料和結果，不放進版本控制。

推到 Kaggle：

```
python -I push_kaggle.py WORK screen-translator-teacher-phase0b screen-translator-teacher-phase0
kaggle kernels push -p WORK/kaggle/screen-translator-teacher-phase0b --accelerator NvidiaTeslaT4 -t 14400
```

結果：Qwen4-35B-A3B 品質最好（尤其是日文漫畫），但在 T4 上很慢；一次送多句後約每 GPU 小時 2 萬句。Qwen3-30B-A3B 快 3 倍，但日文錯誤較多。老師選 Qwen4。

## Phase 1：產生訓練資料

| 檔案 | 做什麼 |
| --- | --- |
| `build_sources.py WORK` | 從 Tatoeba 挑原文（全部日文、抽樣英文，排除 Phase 0 的評估句），寫成 `tatoeba.jsonl` 並準備私人 Kaggle 資料集 |
| `kaggle_common.py` | Kaggle 工作共用的部分：llama-server、下載模型、呼叫模型 |
| `kaggle_data.py` | Kaggle 工作：`generate` 用 Qwen3 生成漫畫、遊戲、介面風格的日文和英文原文；`translate` 用 Qwen4 一次翻多句（JSON 進、JSON 出），時間到自動停下並記下下次從哪裡接續 |
| `push_data_job.py WORK SLUG MODE ...` | 組出工作腳本和設定，印出要執行的 `kaggle kernels push` 指令 |
| `collect_pairs.py WORK 輸出資料夾 ...` | 合併各次翻譯結果、濾掉壞譯文（漏翻、夾英文或假名、長度異常、多說明）、只把簡體字轉成台灣繁體（原本就是繁體的字不動，避免「只是」被改成「隻是」），寫出 `train.jsonl` |

原文只用授權清楚的來源：Tatoeba（CC BY 2.0 FR）和 Qwen3 生成的句子（Apache-2.0）。

Kaggle 的 API 金鑰放在 `~/.kaggle/access_token`，不要放進這個資料夾，也不要貼到任何地方。
