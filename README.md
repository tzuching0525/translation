# 螢幕翻譯（Screen Translator）

即時翻譯螢幕上的文字，並且**直接替換在原本的位置**：先把原文擦掉、還原成原本的背景，再用接近原本樣式（顏色、大小、粗細、描邊、陰影、直排）的字把譯文畫上去，看起來就像程式本來就是那個語言。

適用於遊戲、漫畫／圖片，以及一般 App 介面、網頁、文件。

左：原始畫面　右：翻譯後（測試畫面在 `samples/`）

![遊戲](docs/demo_game_en.png)

![App 介面](docs/demo_ui_light.png)

![漫畫直排](docs/demo_manga_ja.png)

## 功能

- **持續自動翻譯**：開啟程式後就會持續偵測畫面變化並翻譯（可在設定中關閉「開啟後立即翻譯」）。
- **快捷鍵開關**：預設 `Ctrl+Alt+T`，可在設定中修改。
- **語言設定**：原文可選自動偵測（英文／日文）、英文、日文、中文；譯文可選繁體中文、簡體中文、英文、日文。
- **翻譯範圍**：整個螢幕、選取的一塊區域，或**單一視窗**（Windows）。範圍越小越快。
  - 單一視窗：譯文會跟著視窗移動（移動不需要重新辨識）；被其他視窗蓋住的部分不會畫上譯文，移開後馬上恢復；視窗縮到最小時隱藏，關閉後自動改回原本的範圍。
- **多螢幕**：可選擇要翻譯哪一個螢幕。
- **自然呈現**：偵測文字顏色、字級、粗體、描邊、陰影、對齊方式、直排（漫畫），並用該語言的系統 UI 字型排版（含避頭尾規則）。
  - 譯文留在原文的位置：太長時縮小字級，不會超出原本的範圍；漫畫對話框裡置中的文字會保持置中、維持原本的行數與形狀。
- **邊翻邊顯示**：一個畫面裡先翻好的對話框會先出現，不用等整個畫面翻完。
- **離線翻譯**：翻譯在這台電腦上完成，完全免費、沒有次數限制，文字不會傳出電腦。
- **快取**：翻譯過的句子存在本機，同樣的字不會重複翻譯。

## 安裝（Windows）

第一次安裝大約需要 10～20 分鐘（看網路速度），大部分時間在下載套件和翻譯模型（約 1.4 GB）；裝好之後翻譯就不需要網路。

### 1. 下載程式

1. 打開 <https://github.com/tzuching0525/translation>（不需要 GitHub 帳號）。
2. 按綠色的 **Code** 按鈕，再按 **Download ZIP**，會下載 `translation-main.zip`。
3. 在 ZIP 檔上按右鍵 →「**解壓縮全部**」，選一個自己的資料夾，例如「文件」或桌面，得到 `translation-main` 資料夾。
   - 不要放在 `C:\Program Files` 這類需要系統管理員權限的地方。
   - 不要直接在 ZIP 裡面雙擊執行，一定要先解壓縮。

會用 git 的話也可以：

```bat
git clone https://github.com/tzuching0525/translation.git
```

### 2. 安裝 Python

需要 64 位元的 Python 3.10～3.14，建議到 [python.org](https://www.python.org/downloads/) 安裝 **3.14**（開發時使用的版本），安裝時保持預設選項即可。

- 更新的 Python（例如 3.15）目前還不行：OCR 用的 onnxruntime 還沒有提供那些版本的套件。
- 電腦裡同時裝了好幾個版本也沒關係，下一步的 `setup.bat` 會自動挑支援的版本。

### 3. 執行 setup.bat

雙擊資料夾裡的 **`setup.bat`**。

- Windows 如果跳出安全性警告（「Windows 已保護您的電腦」或「無法驗證發行者」），按「**其他資訊**」→「**仍要執行**」（或直接按「**執行**」）。這是因為檔案是從網路下載的，不是程式有問題。
- 黑色視窗會安裝需要的套件，再下載翻譯模型，請等它跑完。
- 看到 `Done. Start the app with run.bat` 就完成了，按任意鍵關閉視窗。
- 模型下載中斷時，再雙擊一次 `setup.bat` 會從中斷處繼續；沒有先下載的話，程式第一次開啟時也會自動下載，畫面上方會顯示進度。
- 如果出現 `Python 3.10 - 3.14 was not found`，代表還沒裝 Python，或裝的版本不支援，請回到第 2 步。

`setup.bat` 會在 `%LOCALAPPDATA%\screen-translator\venv` 建立虛擬環境，並把翻譯模型存在 `%LOCALAPPDATA%\ScreenTranslator\models`。兩者都刻意放在 OneDrive 之外，避免同步大量檔案。如果之前用不支援的 Python 版本建過環境，它會自動重建。

### 更新到新版本

1. 照第 1 步重新下載 ZIP、解壓縮，取代舊的資料夾（會用 git 的話改用 `git pull`）。
2. 再雙擊一次 `setup.bat`，它會補裝新版需要的套件，已下載的模型不會重新下載。

設定、翻譯快取和模型都存在程式資料夾以外的地方，所以換掉資料夾不會遺失。

### 移除

刪掉程式資料夾，以及以下三個資料夾（可以貼到檔案總管的網址列開啟）：

- `%LOCALAPPDATA%\screen-translator`（Python 環境）
- `%LOCALAPPDATA%\ScreenTranslator`（翻譯模型）
- `%APPDATA%\ScreenTranslator`（設定、翻譯快取與記錄檔）

## 使用

雙擊 **`run.bat`** 開啟程式，之後每次使用都是雙擊它。想放到桌面的話，在 `run.bat` 上按右鍵 →「顯示其他選項」→「建立捷徑」（Windows 10 沒有「顯示其他選項」這一層），再把捷徑拖到桌面。

開發時也可以用 `python -m screen_translator` 開啟，會顯示主控台記錄。

啟動後右下角系統匣會出現藍色「譯」圖示（暫停時為灰色）：

- `Ctrl+Alt+T`：開始／停止翻譯
- 系統匣選單：
  - 翻譯整個螢幕／翻譯選取的範圍…（拖曳框選）／翻譯單一視窗…（點一下要翻譯的視窗）
  - 設定、開啟資料夾、結束
- 雙擊圖示：開啟設定

設定、翻譯快取與記錄檔在 `%APPDATA%\ScreenTranslator\`。

### 測試模式

```bat
run_test.bat
```

不使用翻譯模型，而是把辨識到的原文加上〔〕畫回原位，用來單獨檢查擦除、位置與樣式是否自然。

## 翻譯引擎

使用 Meta 的 **NLLB-200** 翻譯模型（CTranslate2 int8，在 CPU 上執行）：

- **完全離線**：不需要帳號或網路（只有第一次下載模型時需要），沒有費用、沒有次數限制，文字不會傳出這台電腦。
- **兩種模型**（在設定中切換）：

  | 模型 | 大小 | 整頁網頁（約 1400 字） | 一句遊戲台詞 |
  | --- | --- | --- | --- |
  | NLLB-200 1.3B（預設，品質較好） | 1.4 GB | 約 5.6 秒 | 約 1.3 秒 |
  | NLLB-200 600M（速度較快） | 0.6 GB | 約 3 秒 | 約 0.6 秒 |

  （Ryzen 5 5600G 實測；翻譯過的文字會快取，之後再出現不需要重新翻譯。）
- 繁體中文：先翻成簡體中文再用 OpenCC 轉成台灣用語（軟件→軟體），比直接翻成繁體準確。
- 常見的介面用字（Settings、Apply、Community…）與常見的感嘆詞、短句（えっ、待って、しまった、Wait!、No way!…）使用內建詞彙表，避免單字缺少上下文而翻錯，也會保留原本的標點（「ええっ？!!」→「咦咦？！！」）。
- 很短的文字（名字、感嘆詞）如果模型沒有把握（分數過低），會**保留原文**，而不是顯示一句亂編的翻譯（NLLB 單獨翻「KOMONA!」或「待って！」時常會編出「現在我們要做些什麼？」）。
- 品質比線上翻譯服務差一些，尤其是日文口語與很長的句子（偶爾會漏掉子句）。
- **授權**：NLLB-200 模型為 CC-BY-NC 4.0，**僅限非商業使用**。

## 運作方式

1. **擷取**：用 `mss` 擷取螢幕。疊加視窗設定為「不被擷取」（`WDA_EXCLUDEFROMCAPTURE`），所以擷取到的永遠是原始畫面，不需要閃爍隱藏。
2. **變化偵測**：比對縮小的灰階畫面，只處理有變化、且已經停止變動的區域；畫面變了的譯文會立即撤下，不會殘留過時的翻譯。
3. **OCR**：RapidOCR（PaddleOCR PP-OCRv6 多語模型，onnxruntime CPU），可讀英文、日文（含直排）、中文。每一行的辨識結果依像素快取，捲動或切換後只需辨識新出現的行。
4. **版面分析**：把行合併成段落，判斷對齊、文字顏色、字級、粗細、描邊與陰影（`layout.py`、`restore.py`）。
5. **翻譯**：離線模型逐句批次翻譯、結果快取（`offline.py`、`translate.py`）；先翻好的區塊先畫出來。
6. **還原背景**：依背景類型使用純色填補、平滑漸層擬合或影像修補（inpainting）擦掉原文。
7. **繪製**：用 Qt 依原本的樣式畫上譯文，放在點擊穿透、永遠在最上層的透明視窗中。

## 限制

- **獨佔全螢幕**的遊戲無法顯示疊加視窗，請把遊戲改成「無邊框視窗」或「視窗化」。
- 需要 Windows 10 2004 以上（疊加視窗排除擷取的功能）。
- 背景持續動態（影片、動畫背景）上的文字：譯文區塊會在背景改變時撤下並重新翻譯。
- 「單一視窗」的選擇不會保存，重新開啟程式後要再選一次（視窗每次開啟都是新的）。
- 很短、不在詞彙表裡的介面用字缺少上下文，翻譯可能不夠精準；模型沒把握的短句會保留原文。
- 漫畫對話框外的「…」等符號如果沒被 OCR 讀到，會留在原處。
- OCR 模型不支援韓文。
- **macOS**：程式碼有對應的處理（擷取排除、`pynput` 快捷鍵），但尚未實際測試；需要在系統設定中允許「螢幕錄製」與「輔助使用」權限。

## 開發

```bat
%LOCALAPPDATA%\screen-translator\venv\Scripts\python -m pip install pytest
%LOCALAPPDATA%\screen-translator\venv\Scripts\python -m pytest
```

- `tools/translate_image.py samples/*.png --out out/ [--debug] [--model ...]`：對圖片跑完整流程，輸出翻譯後的畫面與偵測結果（`--engine echo` 不使用翻譯模型）。
- `tools/make_samples.py`：重新產生 `samples/` 裡的測試畫面。
- `tools/bench.py [圖片] [--engine offline]`：測量各階段耗時（首次、重複、模擬捲動後）。
- `python -m screen_translator.models [模型名稱]`：預先下載翻譯模型。
- 設定環境變數 `SCREEN_TRANSLATOR_DEBUG=1` 可在記錄檔看到每次處理的耗時。

### 程式結構

| 檔案 | 內容 |
| --- | --- |
| `screen_translator/app.py` | 系統匣、快捷鍵、設定與各元件的串接 |
| `screen_translator/worker.py` | 背景執行緒：擷取、變化偵測、處理與更新疊加內容 |
| `screen_translator/pipeline.py` | 單次處理：OCR → 版面 → 翻譯 → 擦除 → 繪製 |
| `screen_translator/ocr.py` | RapidOCR 包裝 |
| `screen_translator/layout.py` | 行 → 段落、字級、對齊 |
| `screen_translator/restore.py` | 文字樣式分析與背景還原 |
| `screen_translator/render.py` | 譯文排版與繪製（橫排／直排、描邊、陰影） |
| `screen_translator/offline.py` | 離線翻譯（NLLB-200 + CTranslate2）、斷句與標點處理 |
| `screen_translator/models.py` | 翻譯模型的下載（固定版本、續傳、SHA-256 驗證）與存放位置 |
| `screen_translator/glossary.py` | 常見介面用字的固定譯名 |
| `screen_translator/translate.py` | 翻譯介面與快取 |
| `screen_translator/overlay.py` | 點擊穿透的疊加視窗 |
| `screen_translator/capture.py` | 螢幕列舉、擷取與座標換算 |
| `screen_translator/osutil.py` | Windows／macOS 系統相關功能（擷取排除、全域快捷鍵） |
| `screen_translator/wintrack.py` | 單一視窗模式：找出、跟隨視窗，計算被遮住的部分（Windows） |
| `screen_translator/ui.py` | 設定視窗、範圍選取 |
