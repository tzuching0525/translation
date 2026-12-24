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
| `build_short.py WORK` | 給 student-2 的短文字：從現有原文挑出片假名詞、英文專有名詞、常用單字，加上隨機拼出的假名字和英文名字、數值標籤（Lv.12、HP、第 3 話），有些加上「！」「さん」「Captain」或改成全大寫。用來檢查的詞（タナカ、アリア、Back、Lv.12 等）和評估句裡的詞不會放進來 |

原文只用授權清楚的來源：Tatoeba（CC BY 2.0 FR）和 Qwen3 生成的句子（Apache-2.0）。

結果（2026-12-24）：45.9 萬組翻譯對（日文 30.2 萬、英文 15.7 萬；其中漫畫、遊戲、介面風格的生成句 10.1 萬），過濾掉 0.4%。加上短文字後共 49.4 萬組（短文字 2.66 萬）。

## Phase 2：訓練學生模型

學生從 NLLB-600M 開始：編碼器（讀原文）全部保留，解碼器（寫譯文）從 12 層只留第 0、6、11 層，詞彙表從 25.6 萬縮到 3.5 萬。每寫一個字的計算量大約剩五分之一，模型約 250 MB（int8）。

NLLB 的詞彙表缺很多常見的繁體字和符號（喔、嗯、哇、鑰、廚、蘋、’、—），它讀寫這些字都只能用 `<unk>`。學生的詞彙表補上了資料裡出現的 2,095 個字；有對應簡體字的（鑰←钥）從那個字的向量開始，其他的從平均向量開始，靠訓練學會。

| 檔案 | 做什麼 |
| --- | --- |
| `prepare_student.py WORK` | 留出測試集（1,000 句有人工中文翻譯的 Tatoeba 句子）和驗證集（2,000 組，其中 400 組短文字），算出學生的詞彙表，做出對應的 SentencePiece 模型（不用的詞片標成 unused，切詞時會改用小片段），寫成私人 Kaggle 資料集 |
| `kaggle_student.py` | Kaggle 工作：建學生 → 先把未訓練的學生轉成 CTranslate2 並和 PyTorch 比分數（轉換有問題幾分鐘內就會發現）→ 兩張 T4 一起訓練（fp16、生成句和短文字加倍、部分英文原文改成全大寫或加上 OCR 常見錯誤）→ 每半個 epoch 用驗證集算一次和老師的 chrF，留最好的 → 轉成 CTranslate2 int8 |
| `push_student_job.py WORK SLUG` | 組出工作腳本；加 `--local` 則用很小的隨機模型在本機 CPU 上把整個流程跑一遍（需要另一個裝了 torch、transformers、ctranslate2 的 Python） |
| `eval_student.py REPO WORK 學生資料夾` | 用 App 本身的翻譯流程（切句、詞彙表、防呆）在這台電腦的 CPU 上比較學生、NLLB-1.3B、NLLB-600M 和老師：chrF、問題數、時間，並輸出對照網頁 |

結果。student-1：6 個 epoch，兩張 T4 訓練 71 分鐘。student-2：加上短文字，10 個 epoch，2 小時。chrF 用 1,000 句測試集的人工翻譯計算；速度和記憶體是在 Ryzen 5 5600G 上、低優先權，用 App 的流程翻 phase 0 的 213 段文字量的（兩個 NLLB 在同一段時間內量，兩個學生在另一段時間內量）：

| | 日→中 | 英→中 | 213 段 | 一句 | 記憶體 |
| --- | --- | --- | --- | --- | --- |
| NLLB-1.3B | 29.6 | 33.8 | 25.8 秒 | 0.6–0.8 秒 | 約 1.5 GB |
| NLLB-600M | 27.1 | 31.5 | 13.5 秒 | 0.3–0.4 秒 | 約 0.8 GB |
| 學生 student-1 | 35.5 | 33.5 | **3.5 秒** | **0.08–0.12 秒** | **約 0.33 GB** |
| 學生 student-2 | **36.4** | **34.2** | 4.0 秒 | 0.10–0.13 秒 | **約 0.33 GB** |
| 老師 Qwen4 | 35.8 | 35.9 | | | |

student-1 日翻中幾乎追上老師，英翻中和 NLLB-1.3B 差不多。和 NLLB 不同，長段落不會被截斷，漫畫的對話也自然得多。但單獨出現的片假名人名常被當成外來語猜意思（タナカ→章魚、アリア→邊緣、コモナ→逗號），短的 UI 字和數值標籤偶爾會錯（Back→回購、Lv.12→第12月）。

student-2 多學了 `build_short.py` 的短文字。沒放進訓練資料的檢查詞大多改對了：タナカ→田中、アリア→亞莉亞、Zelkor→澤爾科、Lv.12 保持原樣、第3話→第3集，條列項目的「•」也會保留。日翻中超過老師，英翻中略高於 NLLB-1.3B；速度比 student-1 慢約一成。還會錯的：コモナ！→逗號！（和コンマ太像）、ユウキ！→優惠！，很長的日文句子偶爾會重複一段。

App 原本的短句防呆（分數低於 -1.2 就保留原文）是照 NLLB 的分數定的，學生的分數普遍高得多，這個防呆對學生幾乎不會觸發。老師寫的「……」經過詞片會變成六個點，App 會把它換回「……」。

在 App 裡試用：把下載的 `student-ct2` 資料夾複製成 `%LOCALAPPDATA%\ScreenTranslator\models\<名字>`（裡面要有 `screen_translator_model.json`，Kaggle 工作會寫好），重開 App，在設定的「翻譯模型」選它。這種手動放的模型不會被下載，只用在英文／日文→中文；選了其他語言組合時 App 會改用 NLLB-1.3B。

學生的權重來自 NLLB（CC-BY-NC 4.0），所以一樣只能做非商業使用。要公開發布學生模型之前，還要確認 Qwen4 的授權允許用它的輸出訓練其他模型。

Kaggle 的 API 金鑰放在 `~/.kaggle/access_token`，不要放進這個資料夾，也不要貼到任何地方。
